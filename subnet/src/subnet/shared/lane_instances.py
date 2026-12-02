"""Installed instance policy data; config selects templates and never registers code.

Mirrors Central's closed lane documents. Readiness is separate local release
evidence; a valid document alone grants no admission or earning authority.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping
from copy import deepcopy
from fractions import Fraction

from subnet.shared.lane_rewards import unit_decimal, validate_lifecycle

METRICS = (
    "sparse_probing",
    "feature_absorption",
    "autointerp",
    "core_reconstruction",
    "ravel",
    "unlearning",
    "scr",
    "tpp",
)
_FIELDS = frozenset(
    "schema_version instance_id predecessor_instance_id lane_id task_type name generation revision template_id scoring_profile_id scoring_weights improvement_margin lifecycle status effective_from_block retire_at_block".split()
)
_RESERVED = frozenset(
    "interp_sae interp_sae_stake interp_sae_conviction synthetic synthetic_deferred tool_observation".split()
)
QWEN_TEMPLATE_ID = "sae_qwen25_l19_v1"
QWEN_PROFILE_ID = "saebench_qwen25_l19_full_v1"
_TEMPLATE_IDS = ("sae_olmo2_v1", QWEN_TEMPLATE_ID)


class LaneInstanceRefused(ValueError):
    pass


def template(template_id):
    """Local metadata only. Factory/profile/image registration stays at composition seams."""
    if template_id not in _TEMPLATE_IDS:
        raise LaneInstanceRefused("template_not_installed")
    profiles = {"saebench_olmo2_full_v1": {"metrics": METRICS, "margin": "0.01"}}
    if template_id == QWEN_TEMPLATE_ID:
        profiles = {QWEN_PROFILE_ID: {"metrics": METRICS, "margin": "0", "fixed_weight": "0.125"}}
    return {
        "task_namespace": "managed_sae_",
        "schema_version": 1,
        "pipeline_template": "admitted_deferred_v1",
        "deadline_blocks": 50_400,
        "freshness_blocks": 50_500,
        "profiles": profiles,
        "submission_schema": {
            "schema_version": 1,
            "required": ["artifact_ref", "artifact_sha256", "artifact_size_bytes"],
            "additional_fields": False,
            "fields": {
                "artifact_ref": {"type": "string"},
                "artifact_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "artifact_size_bytes": {"type": "integer", "minimum": 1, "maximum": 4 * 1024**3},
            },
        },
    }


def _require(condition, reason="instance_policy_shape"):
    if not condition:
        raise LaneInstanceRefused(reason)


def _uuid(value):
    _require(type(value) is str and str(uuid.UUID(value)) == value)


def validate_instance(policy: dict) -> dict:
    try:
        _require(type(policy) is dict and set(policy) == _FIELDS)
        _require(type(policy["schema_version"]) is int and policy["schema_version"] == 1)
        _uuid(policy["instance_id"])
        local = template(policy["template_id"])
        profile = local["profiles"].get(policy["scoring_profile_id"])
        _require(profile is not None, "profile_not_installed")
        _require(
            policy["task_type"] == local["task_namespace"] + policy["instance_id"].replace("-", "")
        )
        _require(
            type(policy["lane_id"]) is str
            and re.fullmatch(r"[a-z0-9_]{1,64}", policy["lane_id"]) is not None
        )
        _require(policy["lane_id"] not in _RESERVED, "reserved_lane_identity")
        _require(type(policy["name"]) is str and 1 <= len(policy["name"].encode()) <= 128)
        _require(
            all(
                type(policy[key]) is int and 1 <= policy[key] < 2**63
                for key in ("generation", "revision")
            )
        )
        _require(
            all(
                type(policy[key]) is int and 0 <= policy[key] < 2**63
                for key in ("effective_from_block", "retire_at_block")
            )
        )
        _require(policy["status"] in {"draft", "active", "retiring", "retired", "superseded"})
        if policy["predecessor_instance_id"] == "":
            _require(policy["generation"] == 1)
        else:
            _uuid(policy["predecessor_instance_id"])
            _require(
                policy["generation"] > 1
                and policy["predecessor_instance_id"] != policy["instance_id"]
            )
        validate_lifecycle(policy["lifecycle"])
        weights = policy["scoring_weights"]
        _require(type(weights) is dict and set(weights) == set(profile["metrics"]))
        parsed = [unit_decimal(value) for value in weights.values()]
        _require(sum(parsed, Fraction(0)) == 1)
        if fixed_weight := profile.get("fixed_weight"):
            _require(
                all(value == Fraction(fixed_weight) for value in parsed), "fixed_scoring_weights"
            )
        _require(unit_decimal(policy["improvement_margin"]) == Fraction(profile["margin"]))
        return deepcopy(policy)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, LaneInstanceRefused):
            raise
        raise LaneInstanceRefused("instance_policy_shape") from None


def instances(entries: Mapping) -> dict[str, dict]:
    _require(isinstance(entries, Mapping))
    result, names = {}, set()
    for key, value in entries.items():
        if type(key) is not str or not key.startswith("lane."):
            continue
        policy = validate_instance(value)
        _require(key == "lane." + policy["lane_id"])
        _require(
            policy["task_type"] not in result and policy["lane_id"] not in names,
            "duplicate_instance",
        )
        schema = entries.get("config_schema." + policy["task_type"])
        _require(
            schema is None
            or (
                type(schema) is dict
                and set(schema) == {"schema_version"}
                and type(schema["schema_version"]) is int
                and schema["schema_version"] == template(policy["template_id"])["schema_version"]
            ),
            "instance_schema_mismatch",
        )
        result[policy["task_type"]] = policy
        names.add(policy["lane_id"])
    _require(len(result) <= 16, "too_many_instances")
    return result


def intake_open(policy: dict, block: int) -> bool:
    return policy["status"] == "active" and block >= policy["effective_from_block"]


def instance_for_lane(entries: Mapping, lane_id: str) -> dict:
    for policy in instances(entries).values():
        if policy["lane_id"] == lane_id:
            return policy
    raise LaneInstanceRefused(f"unknown managed lane {lane_id!r}; run aurelius-sae lanes")


def registered_submission_schema(entries: Mapping, task_type: str) -> dict | None:
    """Resolve signed instance selection to installed data, never uploaded schema/code.

    Legacy tasks return None and retain their existing published-schema path.
    An installed namespace without a valid active/retiring selection is closed.
    """
    _require(type(task_type) is str)
    if not any(task_type.startswith(template(name)["task_namespace"]) for name in _TEMPLATE_IDS):
        return None
    selected = instances(entries).get(task_type)
    _require(selected is not None and selected["status"] in {"active", "retiring"})
    return deepcopy(template(selected["template_id"])["submission_schema"])
