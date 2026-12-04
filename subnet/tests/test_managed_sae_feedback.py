"""Exercise the public status command on sanitized Central controller responses."""

from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from subnet.lanes.interp_sae import miner_cli
from subnet.miner import observation_client
from subnet.miner.journal import AttemptJournal
from subnet.shared.config_snapshot import SNAPSHOT_SIGNATURE_DOMAIN, canonical_hash
from subnet.shared.miner_observation import signed_bytes

FIXTURES = Path(
    os.environ.get(
        "AURELIUS_FEEDBACK_WIRE_FIXTURES",
        Path(__file__).parent / "fixtures" / "managed_sae_feedback",
    )
)


@pytest.mark.parametrize(
    ("example", "state", "benchmark"),
    [
        ("failed-gate", "finalized", "partial"),
        ("completed", "finalized", "complete"),
        ("running", "running", "unavailable"),
        ("awaiting-verdict", "awaiting_verdict", "unavailable"),
        ("infrastructure-failure", "infrastructure_failure", "unavailable"),
        ("legacy", None, None),
    ],
)
def test_status_accounting_uses_central_wire(
    tmp_path, capsys, monkeypatch, example, state, benchmark
):
    wire = json.loads((FIXTURES / f"{example}.json").read_text())
    identity = dict(wire["identity"])
    identity.pop("netuid")
    identity["task_type"] = wire["managed_attempts"][0]["task_type"] if state else "interp_sae"

    config_key = Ed25519PrivateKey.from_private_bytes(bytes([53]) * 32)
    body = {"config_version": 1, "entries": {}}
    digest = canonical_hash(body)
    snapshot = {
        "body": body,
        "version": 1,
        "canonical_hash": digest,
        "signature_hex": config_key.sign(SNAPSHOT_SIGNATURE_DOMAIN + f"{digest}|1".encode()).hex(),
    }

    signer = Ed25519PrivateKey.from_private_bytes(bytes([54]) * 32)
    minter = SimpleNamespace(hotkey_ss58=identity["hotkey"], sign_observation=signer.sign)
    monkeypatch.setenv("CONFIG_SIGNING_PUBKEY", config_key.public_key().public_bytes_raw().hex())
    monkeypatch.setattr("subnet.miner.serve.minter_from_env", lambda: minter)

    def fetch(url, *, body=None):
        if url.endswith("/api/config"):
            assert body is None
            return snapshot
        assert url.endswith("/api/miner/observation")
        proof = {key: item for key, item in body.items() if key != "signature_hex"}
        signer.public_key().verify(bytes.fromhex(body["signature_hex"]), signed_bytes(proof))
        assert body["config_hash"] == digest
        assert {key: body[key] for key in wire["identity"]} == wire["identity"]
        return wire

    monkeypatch.setattr(
        observation_client, "observe", partial(observation_client.observe, fetch=fetch)
    )

    journal = AttemptJournal(tmp_path / "attempts.sqlite3")
    attempt = journal.record(identity, "prepared", "local")
    args = [
        "status",
        "--accounting",
        "--journal",
        str(journal.path),
        "--attempt-id",
        attempt,
        "--central",
        "https://central.example",
        "--netuid",
        str(wire["identity"]["netuid"]),
    ]
    assert miner_cli.main(args) == 0
    output = json.loads(capsys.readouterr().out)
    accounting = output["refresh"][0]["accounting"]
    assert accounting["charge"] == wire["observation"]["charge"]
    assert accounting["refund"] == wire["observation"]["refund"]
    assert accounting["validators"] == wire["validators"]
    if state is None:
        assert "managed_attempts" not in accounting
        return

    [feedback] = accounting["managed_attempts"]
    assert feedback["status"]["state"] == state
    assert feedback["saebench"]["status"] == benchmark
    assert len(feedback["saebench"]["components"]) == 8
    if example == "failed-gate":
        assert identity["fanout_window"] == 96483
        assert feedback["validator_result"]["score"] == "0.0"
        assert feedback["eligibility"]["sparsity"]["value"] == "1066.322495726496"
        assert feedback["eligibility"]["sparsity"]["threshold"] == {
            "minimum": "40",
            "maximum": "958.6038876678876",
        }
        assert "composite" not in feedback["saebench"]

        # A malformed optional block cannot manufacture a complete benchmark or hide WT.
        changed = deepcopy(wire)
        changed["managed_attempts"][0]["saebench"].update(
            status="complete", composite="0", comparison="incumbent_retained"
        )
        wire = changed
        assert miner_cli.main(args) == 0
        accounting = json.loads(capsys.readouterr().out)["refresh"][0]["accounting"]
        assert accounting["managed_attempts"] == []
        assert accounting["charge"] == "recorded"
