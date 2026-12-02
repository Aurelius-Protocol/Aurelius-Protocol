"""Local Qwen2.5 artifact and submission tools for signed managed lane instances."""

from pathlib import Path

from subnet.shared.artifact_ingress_ref import parse_aurelius_artifact_ref
from subnet.shared.canonicalization import canonical_bytes, parse_canonical_json
from subnet.shared.lane_instances import QWEN_PROFILE_ID, QWEN_TEMPLATE_ID, intake_open
from subnet.shared.managed_sae_pricing import COST_CLASS, COST_MODEL_VERSION, WORK_TOKENS

from .bundle_digest import WEIGHTS_FILENAME
from .referee.gate0 import DEFAULT_ARTIFACT_MAX_BYTES, _read_two_file_bundle
from .referee.runtime import TensorField, TensorSchema, inspect_safetensors

MODEL = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
LAYER = 19
D_IN = 3584
D_SAE = 131072
ARTIFACT_CONFIG = {
    "schema_version": 1,
    "profile_id": QWEN_PROFILE_ID,
    "model": MODEL,
    "layer": LAYER,
    "architecture": "batchtopk_threshold",
    "d_in": D_IN,
    "d_sae": D_SAE,
}


def verify_config(config, _pins=None):
    if canonical_bytes(config) != canonical_bytes(ARTIFACT_CONFIG):
        raise ValueError("cfg.json does not match the Qwen artifact profile; run artifact-config")


_F32 = frozenset({"F32"})
QWEN_TENSORS = TensorSchema(
    "batchtopk_threshold",
    {
        "encoder.weight": TensorField(("d_sae", "d_in"), _F32),
        "encoder.bias": TensorField(("d_sae",), _F32),
        "decoder.weight": TensorField(("d_in", "d_sae"), _F32),
        "b_dec": TensorField(("d_in",), _F32),
        "threshold": TensorField((), _F32),
        "k": TensorField((), frozenset({"I32"})),
    },
    "qwen25-layer19-fp32-threshold-v1",
    verify_config,
)


def require_qwen(policy):
    if policy["template_id"] != QWEN_TEMPLATE_ID:
        raise ValueError("local bundle tooling has no exporter for this lane template")
    if policy["status"] != "active":
        raise ValueError("managed lane is not active")
    return policy


def inspect_qwen(cfg, weights_path):
    verify_config(parse_canonical_json(cfg))
    tensors = inspect_safetensors(weights_path, schema=QWEN_TENSORS, d_in=D_IN, d_sae=D_SAE)
    if tensors["threshold"].scalar < 0 or not 1 <= tensors["k"].scalar <= D_SAE:
        raise ValueError("expected a nonnegative threshold and 1 <= k <= d_sae")


def check_managed_bundle(bundle, policy):
    report = {
        "scope": "local_bundle",
        "lane_id": policy["lane_id"],
        "task_type": policy["task_type"],
        "profile_id": policy["scoring_profile_id"],
        "model_revision": MODEL_REVISION,
        "compatible": False,
    }
    try:
        root = Path(bundle)
        payload = _read_two_file_bundle(root, max_bytes=DEFAULT_ARTIFACT_MAX_BYTES)
        inspect_qwen(payload.cfg, root / WEIGHTS_FILENAME)
    except (OSError, ValueError, RuntimeError) as exc:
        return {
            **report,
            "error": {
                "code": str(getattr(exc, "code", "bundle_invalid")),
                "message": str(exc)[:500],
            },
        }
    return {
        **report,
        "compatible": True,
        "artifact_sha256": payload.sha256,
        "artifact_size_bytes": payload.size_bytes,
    }


def managed_window(policy, *, head, window_blocks, fanout_window=None):
    if type(head) is not int or not 0 <= head < 2**63:
        raise ValueError("finalized head must be a nonnegative block number")
    if type(window_blocks) is not int or window_blocks <= 0:
        raise ValueError("invalid signed fanout window width")
    if not intake_open(policy, head):
        raise ValueError("managed lane intake is not open at the supplied finalized head")

    window = head // window_blocks + 1 if fanout_window is None else fanout_window
    if type(window) is not int or not 0 <= window < (2**63 - 1) // window_blocks:
        raise ValueError("fanout window is outside the supported chain range")
    start = window * window_blocks
    end = start + window_blocks
    if end <= policy["effective_from_block"]:
        raise ValueError("fanout window precedes lane activation")
    return {
        "lane_id": policy["lane_id"],
        "task_type": policy["task_type"],
        "fanout_window": window,
        "window_start": start,
        "window_end_exclusive": end,
        "head": head,
        "head_source": "caller_supplied_finalized_observation",
        "status": "expired" if head >= end else "open" if head >= start else "upcoming",
        "work_tokens": WORK_TOKENS,
        "cost_class": COST_CLASS,
        "cost_model_version": COST_MODEL_VERSION,
    }


def managed_candidate(checks, window, *, artifact_ref, hotkey):
    parsed = parse_aurelius_artifact_ref(artifact_ref)
    if (parsed.hotkey, parsed.digest) != (hotkey, checks["artifact_sha256"]):
        raise ValueError("artifact reference must bind the miner hotkey and checked bundle digest")
    return {
        "task_type": window["task_type"],
        "schema_version": 1,
        "config": {
            "artifact_ref": artifact_ref,
            "artifact_sha256": parsed.digest,
            "artifact_size_bytes": checks["artifact_size_bytes"],
        },
        "eligible_fanout_window": window["fanout_window"],
    }
