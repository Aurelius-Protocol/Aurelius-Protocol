"""Signed configuration to staged Qwen work-ID through the public miner."""

import json
import struct

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from subnet.axon_protocol import CANDIDATE_SOURCE_STAGING, PROTOCOL_VERSION
from subnet.lanes.interp_sae import managed, miner_cli, stage, upload
from subnet.miner import cli
from subnet.miner.candidates import NoCandidateAvailable, candidate_for_request
from subnet.miner.config_schema import ServingConfig
from subnet.miner.staging import ELIGIBLE_FANOUT_WINDOW, StagingPool, item_id
from subnet.shared.config_snapshot import SNAPSHOT_SIGNATURE_DOMAIN, canonical_hash
from subnet.shared.lane_instances import METRICS, QWEN_PROFILE_ID, QWEN_TEMPLATE_ID
from subnet.shared.lane_rewards import default_lifecycle
from subnet.shared.signing import verify_work_id_v2

from .miner_fixtures import fixed_keypair, fixed_minter, mount_wallet

pytestmark = pytest.mark.miner


@pytest.fixture
def signed_qwen(tmp_path, monkeypatch):
    monkeypatch.setenv("AURELIUS_MINER_DATA", str(tmp_path))
    monkeypatch.setattr("subnet.miner.commands.mainnet_finalized_head", lambda: 5300)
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
    body = {"entries": {"lane.qwen_fixture": lane, "window_blocks": 100}}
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
    monkeypatch.setenv("AURELIUS_CONFIG_SNAPSHOT", str(snapshot))
    monkeypatch.setenv("CONFIG_SIGNING_PUBKEY", signer.public_key().public_bytes_raw().hex())
    serving = ServingConfig(
        source=("file", str(snapshot), signer.public_key().public_bytes_raw().hex())
    )
    assert serving.refresh()
    return serving, task_type


def test_crown_read_and_same_lane_comparison(signed_qwen, tmp_path, monkeypatch, capsys):
    from pathlib import Path

    from subnet.lanes.interp_sae import crowns
    from subnet.miner.journal import AttemptJournal
    from subnet.shared.canonicalization import canonical_bytes
    from subnet.shared.signing import verify

    _, task = signed_qwen
    snapshot = json.loads((tmp_path / "config.json").read_text())
    policy = snapshot["body"]["entries"]["lane.qwen_fixture"]
    wallet = fixed_minter("reader")
    public = fixed_keypair("reader")[0][0]
    winner = fixed_minter("winner").hotkey_ss58
    example = Path(__file__).parent / "fixtures" / "managed_sae_feedback" / "completed.json"
    attempt = json.loads(example.read_text())["managed_attempts"][0]
    attempt.update(instance_id=policy["instance_id"], lane_id="qwen_fixture", task_type=task)
    card = {
        "profile_id": policy["scoring_profile_id"],
        "policy_revision": policy["revision"],
        "weights": policy["scoring_weights"],
        "eligibility": attempt["eligibility"],
        "saebench": {
            "status": "complete",
            "components": [
                {"name": name, "status": "complete", "value": "0.5"} for name in METRICS
            ],
            "comparison": "improved_crown",
            "composite": "0.5",
        },
    }
    wire = {
        "schema_version": 1,
        "target": "lane.qwen_fixture",
        "config_hash": snapshot["canonical_hash"],
        "netuid": 37,
        "finalized_block": 100,
        "crown": {
            "status": "held",
            "hotkey": winner,
            "confirmed_at_ms": 1234567890000,
            "scorecard": card,
        },
    }

    def fetch(url, *, body=None):
        if url.endswith("/api/config"):
            return snapshot
        assert url.endswith("/api/miner/crown")
        signature = bytes.fromhex(body.pop("signature_hex"))
        assert verify(signature, b"aurelius/miner-crown/v1\x00" + canonical_bytes(body), public)
        assert body["target"] == wire["target"]
        return wire

    monkeypatch.setattr(crowns, "request_json", fetch)
    monkeypatch.setattr(crowns, "minter_from_env", lambda: wallet)
    monkeypatch.setattr(crowns, "_uid", lambda *args: 243)
    args = ["crowns", "--central", "https://central.example", "--lane", "qwen_fixture"]
    assert miner_cli.main(args) == 0
    output = capsys.readouterr().out
    assert "UID 243" in output and "feature_absorption" in output and "Composite" in output

    identity = {"task_type": task, "hotkey": wallet.hotkey_ss58}
    attempt_id = AttemptJournal().ensure(identity)
    monkeypatch.setattr(crowns, "observe", lambda *a, **kw: {"managed_attempts": [attempt]})
    assert miner_cli.main([*args, "--attempt-id", attempt_id, "--json"]) == 0
    comparison = json.loads(capsys.readouterr().out)["crowns"][0]["comparison"]
    assert len(comparison["components"]) == 8
    assert all(float(row["weighted_delta"]) == 0.015 for row in comparison["components"])
    assert float(comparison["delta"]) == 0.12

    winner_metrics = {row["name"]: row for row in card["saebench"]["components"]}
    winner_metrics["scr"]["value"] = "0.9"
    winner_metrics["sparse_probing"]["value"] = "0.8"
    card["saebench"]["composite"] = "0.5875"
    assert miner_cli.main([*args, "--attempt-id", attempt_id]) == 0
    table = capsys.readouterr().out
    assert table.index("scr ") < table.index("sparse_probing") < table.index("feature_absorption")
    assert "-0.035000" in table and "+0.032500" in table

    attempt["generation"] += 1
    assert miner_cli.main([*args, "--attempt-id", attempt_id]) == 2
    assert "same lane generation" in capsys.readouterr().out

    wire["config_hash"] = "a" * 64
    assert miner_cli.main(args) == 2
    assert winner not in capsys.readouterr().out
    wire["config_hash"] = snapshot["canonical_hash"]
    card["saebench"]["components"].pop()
    assert miner_cli.main(args) == 2
    assert "invalid_crown" in capsys.readouterr().out
    wire["crown"] = {"status": "vacant"}
    assert miner_cli.main(args) == 0
    assert "vacant" in capsys.readouterr().out


def test_legacy_crown_keeps_holder_without_chain_or_measurements(monkeypatch):
    from subnet.lanes.interp_sae import crowns

    monkeypatch.delenv("SUBSTRATE_URL", raising=False)
    target = "pertask.interp_sae.slot.olmo.status"
    hotkey = fixed_minter("winner").hotkey_ss58
    holder = {
        "status": "held",
        "hotkey": hotkey,
        "epoch": 6030,
        "scorecard": {"ce_recovery": "0.91", "top1": "0.63", "absorption": "0.07"},
    }
    wire = {
        "schema_version": 1,
        "target": target,
        "config_hash": "f" * 64,
        "netuid": 37,
        "finalized_block": 100,
        "crown": holder,
    }
    monkeypatch.setattr(crowns, "request_json", lambda url, body: wire)

    def render_holder():
        item = crowns._read(
            "https://central.example", fixed_minter("reader"), 37, "f" * 64, target, None
        )
        assert item["uid"] is None and item["hotkey"] == hotkey
        return crowns.render({"crowns": [{"slot": "olmo", **item}]})

    output = render_holder()
    assert "epoch 6030" in output and "ce_recovery" in output and "0.91" in output
    assert "Composite" not in output
    holder["scorecard"] = None
    assert "Measurements unavailable" in render_holder()


def test_signed_qwen_lane_can_stage_and_authorize_a_large_artifact(tmp_path, signed_qwen):
    serving, task_type = signed_qwen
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


@pytest.fixture
def qwen_staged_item(signed_qwen, monkeypatch):
    _, task_type = signed_qwen
    hotkey = mount_wallet(monkeypatch, "serving-miner").hotkey.ss58_address
    digest = "a" * 64
    return {
        "task_type": task_type,
        "schema_version": 1,
        "config": {
            "artifact_ref": f"aurelius-artifact://{hotkey}/{digest}",
            "artifact_sha256": digest,
            "artifact_size_bytes": 3_758_635_717,
        },
        ELIGIBLE_FANOUT_WINDOW: 53,
    }


def test_ready_rejects_an_artifact_owned_by_another_hotkey(qwen_staged_item, capsys):
    pool = StagingPool()
    other = fixed_minter("other-miner").hotkey_ss58
    foreign_item = {
        **qwen_staged_item,
        "config": {
            **qwen_staged_item["config"],
            "artifact_ref": f"aurelius-artifact://{other}/{'a' * 64}",
        },
    }
    pool.add(foreign_item)
    ready = ["ready", "--lane", "qwen_fixture", "--fanout-window", "53"]
    assert cli.main(ready) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "no_eligible_candidate"
    assert result["serving_hotkey_ss58"] == fixed_minter("serving-miner").hotkey_ss58
    example = result["diagnostics"]["invalid_config"]["example"]
    assert example["item_id"] == item_id(foreign_item)
    assert example["errors"] == ["artifact_ref: locator does not belong to the serving hotkey"]

    pool.add(qwen_staged_item)
    assert cli.main(ready) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["item_id"] == item_id(qwen_staged_item)
    assert not pool.path.with_suffix(".jsonl.selections").exists()


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"task_type": "interp_sae"}, "task_type_mismatch"),
        ({"schema_version": 2}, "schema_version_mismatch"),
        ({ELIGIBLE_FANOUT_WINDOW: 52}, "fanout_window_mismatch"),
        ({ELIGIBLE_FANOUT_WINDOW: 54}, "fanout_window_mismatch"),
    ],
)
def test_ready_reports_skipped_candidate_metadata(qwen_staged_item, changes, expected, capsys):
    item = {**qwen_staged_item, **changes}
    pool = StagingPool()
    pool.add(item)
    assert cli.main(["ready", "--lane", "qwen_fixture", "--fanout-window", "53"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["pool_path"] == str(pool.path)
    assert result["diagnostics"][expected] == {
        "count": 1,
        "example": {
            "item_id": item_id(item),
            "task_type": item["task_type"],
            "schema_version": item["schema_version"],
            ELIGIBLE_FANOUT_WINDOW: item[ELIGIBLE_FANOUT_WINDOW],
        },
    }


def test_ready_distinguishes_expired_current_and_local_windows(
    qwen_staged_item, monkeypatch, capsys
):
    from subnet.miner import commands

    StagingPool().add(qwen_staged_item)
    ready = ["ready", "--lane", "qwen_fixture", "--fanout-window", "53"]
    monkeypatch.setattr(commands, "mainnet_finalized_head", lambda: 5299)
    assert cli.main(ready) == 0
    assert json.loads(capsys.readouterr().out)["window_status"] == "upcoming"

    monkeypatch.setattr(commands, "mainnet_finalized_head", lambda: 5400)
    assert cli.main(ready) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "fanout_window_expired"
    assert result["current_fanout_window"] == 54
    assert cli.main([*ready, "--local-only"]) == 0
    assert json.loads(capsys.readouterr().out)["window_status"] == "unchecked"

    def unavailable():
        raise OSError

    monkeypatch.setattr(commands, "mainnet_finalized_head", unavailable)
    assert cli.main(ready) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "finalized_window_unavailable"


def test_ready_reports_disabled_candidate(qwen_staged_item, capsys):
    pool = StagingPool()
    pool.add(qwen_staged_item)
    pool.set_enabled(item_id(qwen_staged_item), False)
    assert cli.main(["ready", "--lane", "qwen_fixture", "--fanout-window", "53"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "empty_or_disabled_pool"
    assert result["diagnostics"]["candidate_disabled"]["example"]["item_id"] == item_id(
        qwen_staged_item
    )


def test_ready_requires_the_serving_wallet_for_managed_candidates(
    qwen_staged_item, monkeypatch, capsys
):
    def unavailable():
        raise FileNotFoundError("wallet error from the SDK")

    monkeypatch.setattr("subnet.miner.serve.load_bittensor_wallet", unavailable)
    StagingPool().add(qwen_staged_item)
    task = qwen_staged_item["task_type"]
    assert cli.main(["ready", "--task-type", task, "--fanout-window", "53"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "serving_hotkey_unavailable"
    assert "AURELIUS_BT_WALLET_PATH" in result["detail"]
    assert "wallet error from the SDK" not in result["detail"]


@pytest.fixture
def qwen_bundle(tmp_path, monkeypatch):
    # Keep the production config and tensor names; use small tensors to run on every CI job.
    monkeypatch.setattr(managed, "D_IN", 2)
    monkeypatch.setattr(managed, "D_SAE", 3)
    root = tmp_path / "bundle"
    root.mkdir()

    def write_weights(*, threshold=0.25, k=2):
        tensors = {
            "encoder.weight": ("F32", [3, 2], struct.pack("<6f", *([0.1] * 6))),
            "encoder.bias": ("F32", [3], struct.pack("<3f", 0.1, 0.2, 0.3)),
            "decoder.weight": ("F32", [2, 3], struct.pack("<6f", *([0.2] * 6))),
            "b_dec": ("F32", [2], struct.pack("<2f", 0.3, 0.4)),
            "threshold": ("F32", [], struct.pack("<f", threshold)),
            "k": ("I32", [], struct.pack("<i", k)),
        }
        header, payload = {}, b""
        for name, (dtype, shape, data) in tensors.items():
            header[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [len(payload), len(payload) + len(data)],
            }
            payload += data
        encoded = json.dumps(header).encode()
        (root / "sae_weights.safetensors").write_bytes(
            struct.pack("<Q", len(encoded)) + encoded + payload
        )

    write_weights()
    return root, write_weights


def test_qwen_cli_checks_uploads_stages_and_observes(
    tmp_path, signed_qwen, qwen_bundle, monkeypatch, capsys
):
    serving, task_type = signed_qwen
    bundle, _ = qwen_bundle
    selection = ["--lane", "qwen_fixture"]
    bundle_args = [*selection, "--bundle", str(bundle)]
    journal = str(tmp_path / "attempts.sqlite3")
    monkeypatch.setenv("CENTRAL_API_URL", "https://example.invalid")
    monkeypatch.setenv("AURELIUS_MINER_JOURNAL", journal)
    monkeypatch.setattr(miner_cli, "mainnet_finalized_head", lambda: 5299)

    def output():
        return json.loads(capsys.readouterr().out)

    assert miner_cli.main(["lanes"]) == 0
    assert output()["managed_lanes"][0]["task_type"] == task_type
    assert miner_cli.main(["artifact-config", *selection]) == 0
    (bundle / "cfg.json").write_text(capsys.readouterr().out)
    assert miner_cli.main(["check", *bundle_args]) == 0
    check = output()
    assert check["compatible"]
    assert check["artifact_size_bytes"] == sum(path.stat().st_size for path in bundle.iterdir())
    assert miner_cli.main(["preview", *selection]) == 0
    window = output()
    assert window["fanout_window"] == 53
    assert window["head_source"] == "chain_finalized"
    assert (window["cost_model_version"], window["work_tokens"]) == (3, 10)

    wallet = mount_wallet(monkeypatch, "qwen-miner")
    hotkey = wallet.hotkey.ss58_address
    digest = check["artifact_sha256"]
    ref = f"aurelius-artifact://{hotkey}/{digest}"

    def uploaded(**kwargs):
        assert kwargs["slot_id"] == QWEN_PROFILE_ID
        assert kwargs["prepared"].digest == check["artifact_sha256"]
        assert kwargs["prepared"].size == check["artifact_size_bytes"] + 16
        assert kwargs["hotkey_ss58"] == hotkey
        return {"ref": ref, "digest": digest, "status": "stored"}

    monkeypatch.setattr(upload, "upload", uploaded)
    assert (
        upload.main(
            [
                *bundle_args,
                "--url",
                "https://example.invalid",
                "--wallet",
                "miner",
                "--journal",
                journal,
            ]
        )
        == 0
    )
    assert output()["ref"] == ref

    args = [*bundle_args, "--artifact-ref", ref, "--hotkey", hotkey]
    assert miner_cli.main(["prepare", *args, "--stage"]) == 0
    staged = output()
    assert staged["identity"]["task_type"] == task_type
    assert staged["candidate"]["config"] == {
        "artifact_ref": ref,
        "artifact_sha256": digest,
        "artifact_size_bytes": check["artifact_size_bytes"],
    }
    assert stage.main(args) == 0  # standalone entry point is an idempotent replay
    assert output()["attempt_id"] == staged["attempt_id"]
    assert cli.main(["validate"]) == 0
    assert "1/1 valid" in capsys.readouterr().out
    assert cli.main(["ready", *selection, "--fanout-window", "53"]) == 0
    assert output()["ready"] is True

    def affordable(path):
        if path == "/api/deposit_address":
            return {"address": hotkey}
        assert f"task_type={task_type}" in path
        return {"can_afford": True}

    monkeypatch.setattr("subnet.miner.commands._get", affordable)
    assert cli.main(["balance", *selection]) == 0
    assert "can_afford" in capsys.readouterr().out

    validator = fixed_minter("qwen-validator").hotkey_ss58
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
    selected = candidate_for_request(request, schema_loader=serving.schema, hotkey=hotkey)
    with pytest.raises(NoCandidateAvailable):
        candidate_for_request(request, schema_loader=serving.schema, hotkey=validator)
    envelope = fixed_minter("qwen-miner").envelope(
        selected,
        validator_hotkey_ss58=validator,
        request_id=request["request_id"],
        fanout_window=53,
    )
    assert envelope["content_hash"] == staged["identity"]["content_hash"]

    def charge(central, identity, **kwargs):
        assert identity == staged["identity"]
        assert kwargs["netuid"] == 37
        return {"charge": "recorded", "refund": "not_observed", "validators": []}

    monkeypatch.setattr("subnet.miner.observation_client.observe", charge)
    assert miner_cli.main(["status", "--accounting", "--refresh", "--netuid", "37"]) == 0
    status = output()
    assert status["attempts"][0]["upload"]["data"]["ref"] == ref
    assert status["refresh"][0]["accounting"]["charge"] == "recorded"
    assert status["refresh"][0]["public"]["status"] == "managed_lane_public_verdict_unavailable"


@pytest.mark.parametrize("invalid", [{"threshold": -1}, {"threshold": float("nan")}, {"k": 0}])
def test_qwen_check_rejects_invalid_scalars(signed_qwen, qwen_bundle, capsys, invalid):
    bundle, write_weights = qwen_bundle
    write_weights(**invalid)
    assert miner_cli.main(["artifact-config", "--lane", "qwen_fixture"]) == 0
    (bundle / "cfg.json").write_text(capsys.readouterr().out)
    assert miner_cli.main(["check", "--lane", "qwen_fixture", "--bundle", str(bundle)]) == 2
    assert json.loads(capsys.readouterr().out)["compatible"] is False


def test_qwen_preview_refuses_pre_activation(signed_qwen, capsys):
    assert miner_cli.main(["preview", "--lane", "qwen_fixture", "--head", "99"]) == 2
    assert "intake is not open" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("weight_status", [None, "reported", "stale", "unavailable", "foreign"])
def test_economics_reports_active_managed_tariff(signed_qwen, weight_status):
    from pathlib import Path
    import os

    from subnet.miner.economics_client import read_economics
    from subnet.miner.read_client import ReadUnavailable

    _, task_type = signed_qwen
    snapshot = json.loads(Path(os.environ["AURELIUS_CONFIG_SNAPSHOT"]).read_text())
    _, hotkey = fixed_keypair("qwen-miner")
    _, coldkey = fixed_keypair("qwen-owner")
    reply = {
        "schema_version": 1,
        "identity": {"hotkey": hotkey, "coldkey": coldkey, "netuid": 37},
        "config_hash": snapshot["canonical_hash"],
        "finalized_block": 105,
        "observed_at": 1,
        "pricing": {"status": "unpriced", "announced": None, "active": None},
        "account": {
            "balance": dict.fromkeys(
                (
                    "available_real",
                    "available_synthetic",
                    "deposited_lifetime",
                    "consumed_lifetime",
                    "synthetic_granted_lifetime",
                    "synthetic_consumed_lifetime",
                ),
                0,
            ),
            "receipts": {
                "real": [],
                "synthetic": [],
                "more_real": False,
                "more_synthetic": False,
                "limit_per_ledger": 25,
            },
        },
        **{
            field: {"status": "unavailable", "reason": "unsupported"}
            for field in ("capital", "purchase_conversion", "weights")
        },
        "emissions": {"status": "not_observed", "reason": "unsupported"},
    }
    if weight_status is not None:
        _, validator = fixed_keypair("qwen-validator")
        status = "reported" if weight_status == "foreign" else weight_status
        reply["weights"] = {
            "status": status,
            "model": "owner_conviction",
            "reports": [
                {
                    "status": status,
                    "stale": status == "stale",
                    "as_of_block": 100,
                    "valid_until_block": 100 if status == "stale" else 110,
                    "lanes": [task_type],
                    "owner_hotkey": hotkey,
                    "period_digest": "a" * 64,
                    "refusal": None,
                    "standing": {"coldkey": validator if weight_status == "foreign" else coldkey},
                    "validator": validator,
                }
            ],
        }

    def read():
        return read_economics(
            "https://example.invalid",
            hotkey=hotkey,
            netuid=37,
            signer=lambda _: bytes(64),
            config_pubkey=os.environ["CONFIG_SIGNING_PUBKEY"],
            fetch=lambda url, **_: snapshot if url.endswith("/config") else reply,
        )

    if weight_status == "foreign":
        with pytest.raises(ReadUnavailable, match="invalid_economics"):
            read()
        return
    report = read()
    assert report["weights"] == reply["weights"]
    assert report["managed_lane_tariffs"] == [
        {
            "lane_id": "qwen_fixture",
            "task_type": task_type,
            "tariff_version": "managed-sae-full-10wt-v1",
            "cost_model_version": 3,
            "cost_class": "gpu_sae_fullbench",
            "work_tokens": 10,
        }
    ]


@pytest.mark.parametrize("l0, exit_code", [(40, 0), (958.6038876678876, 0), (959, 1)])
def test_qwen_check_eligibility_is_opt_in(
    qwen_bundle, signed_qwen, monkeypatch, capsys, l0, exit_code
):
    from subnet.lanes.interp_sae import eligibility

    bundle, _ = qwen_bundle
    selection = ["--lane", "qwen_fixture"]
    assert miner_cli.main(["artifact-config", *selection]) == 0
    (bundle / "cfg.json").write_text(capsys.readouterr().out)

    preflight = eligibility._PREFLIGHTS[QWEN_TEMPLATE_ID, QWEN_PROFILE_ID]
    calls = []

    def measure(path, profile, *, assets_dir, download):
        calls.append((path, assets_dir, download))
        return {
            "reconstruction": 0.36,
            "mean_l0": l0,
            "dead_feature_fraction": 0.5,
            "token_count": 131072,
            "intervened_token_count": 131000,
        }

    monkeypatch.setitem(
        eligibility._PREFLIGHTS,
        (QWEN_TEMPLATE_ID, QWEN_PROFILE_ID),
        eligibility.Preflight(preflight.profile_path, preflight.check_bundle, measure),
    )
    args = ["check", *selection, "--bundle", str(bundle)]
    assert miner_cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "local_bundle"
    assert not calls

    assert miner_cli.main([*args, "--eligibility"]) == exit_code
    report = json.loads(capsys.readouterr().out)
    assert calls == [(bundle, None, False)]
    assert report["scope"] == "public_sample_estimate"
    assert report["lane_policy_revision"] == 2
    assert report["sample"] == {
        "version": "gutenberg-mixed-v1",
        "token_count": 131072,
        "intervened_token_count": 131000,
    }
    assert report["calibration_status"] == "uncalibrated"
    assert report["paid_eligibility_authority"] == "sealed_evaluator"
    assert report["all_public_cutoffs_met"] is (exit_code == 0)
    assert report["metrics"]["reconstruction"]["margin"] == {"above_minimum": 0.0}
    assert report["metrics"]["dead_feature_fraction"]["margin"] == {"below_maximum": 0.0}
    assert report["metrics"]["mean_l0"]["margin"] == {
        "above_minimum": l0 - 40,
        "below_maximum": 958.6038876678876 - l0,
    }


def test_qwen_check_rejects_lane_policy_without_matching_preflight(
    signed_qwen, monkeypatch, capsys
):
    from subnet.lanes.interp_sae import eligibility

    policy = miner_cli.instance_for_lane(miner_cli.load_published_entries(), "qwen_fixture")
    monkeypatch.setattr(miner_cli, "instance_for_lane", lambda *_: {**policy, "revision": 3})
    args = ["check", "--lane", "qwen_fixture", "--bundle", "unused", "--eligibility"]
    assert miner_cli.main(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert report == eligibility.no_profile(
        lane_id="qwen_fixture", lane_policy_revision=3, scoring_profile_id=QWEN_PROFILE_ID
    )
