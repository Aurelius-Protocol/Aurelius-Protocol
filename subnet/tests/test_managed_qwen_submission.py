"""Signed configuration to staged Qwen work-ID through the public miner."""

import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from subnet.axon_protocol import CANDIDATE_SOURCE_STAGING, PROTOCOL_VERSION
from subnet.miner.candidates import NoCandidateAvailable, candidate_for_request
from subnet.miner.config_schema import ServingConfig
from subnet.miner.staging import ELIGIBLE_FANOUT_WINDOW, StagingPool
from subnet.shared.config_snapshot import SNAPSHOT_SIGNATURE_DOMAIN, canonical_hash
from subnet.shared.lane_instances import METRICS, QWEN_PROFILE_ID, QWEN_TEMPLATE_ID
from subnet.shared.lane_rewards import default_lifecycle
from subnet.shared.signing import verify_work_id_v2

from .miner_fixtures import fixed_keypair, fixed_minter

pytestmark = pytest.mark.miner


def test_signed_qwen_lane_can_stage_and_authorize_a_large_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("AURELIUS_MINER_DATA", str(tmp_path))
    instance_id = "11111111-1111-4111-8111-111111111111"
    task_type = "managed_sae_" + instance_id.replace("-", "")
    lane = {
        "schema_version": 1,
        "instance_id": instance_id,
        "predecessor_instance_id": "",
        "lane_id": "qwen_fixture",
        "task_type": task_type,
        "name": "Test Qwen lane",
        "generation": 1,
        "revision": 2,
        "template_id": QWEN_TEMPLATE_ID,
        "scoring_profile_id": QWEN_PROFILE_ID,
        "scoring_weights": dict.fromkeys(METRICS, "0.125"),
        "improvement_margin": "0",
        "lifecycle": default_lifecycle(),
        "status": "active",
        "effective_from_block": 100,
        "retire_at_block": 0,
    }
    body = {"entries": {"lane.qwen_fixture": lane}}
    digest = canonical_hash(body)
    signer = Ed25519PrivateKey.generate()
    signature = signer.sign(SNAPSHOT_SIGNATURE_DOMAIN + f"{digest}|1".encode())
    snapshot = tmp_path / "config.json"
    snapshot.write_text(
        json.dumps(
            {
                "body": body,
                "canonical_hash": digest,
                "version": 1,
                "signature_hex": signature.hex(),
            }
        )
    )
    serving = ServingConfig(
        source=("file", str(snapshot), signer.public_key().public_bytes_raw().hex())
    )
    assert serving.refresh()

    miner = fixed_minter("qwen-miner")
    validator = fixed_minter("qwen-validator").hotkey_ss58
    artifact_digest = "a" * 64
    candidate = {
        "task_type": task_type,
        "schema_version": 1,
        "config": {
            "artifact_ref": f"aurelius-artifact://{miner.hotkey_ss58}/{artifact_digest}",
            "artifact_sha256": artifact_digest,
            "artifact_size_bytes": 3_758_635_717,
        },
    }
    pool = StagingPool(tmp_path / "staged.jsonl")
    assert pool.add_once({**candidate, ELIGIBLE_FANOUT_WINDOW: 53})
    request = {
        "protocol_version": PROTOCOL_VERSION,
        "validator_version": "5.0.0",
        "validator_hotkey_ss58": validator,
        "request_id": "b" * 64,
        "fanout_window": 53,
        "candidate_source": CANDIDATE_SOURCE_STAGING,
        "task_type": task_type,
        "schema_version": 1,
    }
    selected = candidate_for_request(request, pool=pool, schema_loader=serving.schema)
    assert selected == candidate
    with pytest.raises(NoCandidateAvailable):
        candidate_for_request(
            {**request, "fanout_window": 54}, pool=pool, schema_loader=serving.schema
        )

    envelope = miner.envelope(
        selected,
        validator_hotkey_ss58=validator,
        request_id=request["request_id"],
        fanout_window=53,
    )
    assert (envelope["cost_model_version"], envelope["cost_class"]) == (3, "gpu_sae_fullbench")
    work_id = dict(envelope["work_id"])
    assert work_id.pop("version") == 2
    signed = bytes.fromhex(work_id.pop("signature_hex"))
    pair, _ = fixed_keypair("qwen-miner")
    assert verify_work_id_v2(pair[0], signed, content_hash=envelope["content_hash"], **work_id)
