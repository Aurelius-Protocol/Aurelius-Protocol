"""Miner-readable, historical winning measurements for current SAE title holders."""

from datetime import datetime, timezone
from decimal import Decimal
import os
import re
import secrets
import time

from subnet.miner.journal import AttemptJournal
from subnet.miner.managed_feedback import valid_crown_card
from subnet.miner.observation_client import observe
from subnet.miner.read_client import ReadUnavailable, request_json
from subnet.miner.serve import minter_from_env
from subnet.miner.trust import config_signing_pubkey
from subnet.shared.config_snapshot import SnapshotInvalid, verify_snapshot
from subnet.shared.lane_instances import instances
from subnet.shared.sn37_economics import NETUID
from subnet.shared.ss58 import ss58_decode

from .stage import _slot_policies


def _uid(hotkey, netuid, block):
    """UIDs are replaceable. Resolve the hotkey at Central's finalized height when possible."""
    if netuid != NETUID or not os.environ.get("SUBSTRATE_URL"):
        return None
    try:
        import bittensor as bt
        from subnet.bittensor_v11 import open_subtensor
        from subnet.miner.read_client import mainnet_finalized_head

        if mainnet_finalized_head() < block:
            return None
        with open_subtensor(bt, os.environ["SUBSTRATE_URL"]) as chain:
            uid = chain.query(("SubtensorModule", "Uids"), [netuid, hotkey], block=block)
            if type(uid) is int and 0 <= uid <= 65535:
                return uid
    except Exception:
        # Chain transport failures must not discard an authenticated holder hotkey.
        return None
    return None


def _valid_holder(holder, policy):
    if holder["status"] in {"ended", "vacant", "unavailable"}:
        return set(holder) == {"status"}
    key = "confirmed_at_ms" if policy else "epoch"
    if (
        set(holder) != {"status", "hotkey", "scorecard", key}
        or holder["status"] != "held"
        or not isinstance(holder["hotkey"], str)
        or not 1 <= len(holder["hotkey"]) <= 64
        or type(holder[key]) is not int
        or not 0 <= holder[key] <= (253402300799999 if policy else 2**63 - 1)
    ):
        return False
    ss58_decode(holder["hotkey"])
    card = holder["scorecard"]
    if card is None:
        return True
    if policy:
        return valid_crown_card(card, policy)
    return set(card) == {"ce_recovery", "top1", "absorption"} and all(
        isinstance(value, str) and re.fullmatch(r"[0-9]{1,20}(\.[0-9]{1,40})?", value)
        for value in card.values()
    )


def _read(base, minter, netuid, digest, target, policy):
    body = {
        "hotkey": minter.hotkey_ss58,
        "netuid": netuid,
        "target": target,
        "timestamp": int(time.time()),
        "nonce": secrets.token_hex(32),
        "config_hash": digest,
    }
    signature = minter.sign_crown_read(body)
    if not isinstance(signature, bytes) or len(signature) != 64:
        raise ReadUnavailable("invalid_hotkey_signature")
    wire = request_json(base + "/api/miner/crown", body={**body, "signature_hex": signature.hex()})
    try:
        block = wire["finalized_block"]
        holder = wire["crown"]
        if (
            type(wire["schema_version"]) is not int
            or wire["schema_version"] != 1
            or wire["config_hash"] != digest
            or wire["target"] != target
            or type(wire["netuid"]) is not int
            or wire["netuid"] != netuid
            or type(block) is not int
            or not 0 <= block < 2**63
            or not _valid_holder(holder, policy)
        ):
            raise ReadUnavailable("invalid_crown")
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ReadUnavailable("invalid_crown") from None
    result = {"finalized_block": block, **holder}
    if holder["status"] == "held":
        result["uid"] = _uid(holder["hotkey"], netuid, block)
    return result


def _comparison(card, attempt):
    """Attribute the difference between reported scores. Absorption is lower-is-better."""
    mine = attempt["saebench"]
    winner = card["saebench"]
    values = {row["name"]: row["value"] for row in mine["components"]}
    if mine["status"] != "complete" or set(values) != set(card["weights"]):
        raise ReadUnavailable("incomplete_attempt")
    rows = []
    for row in winner["components"]:
        name = row["name"]
        weight = Decimal(card["weights"][name])
        own, best = Decimal(values[name]), Decimal(row["value"])
        if name == "feature_absorption":
            own, best = 1 - own, 1 - best
        impact = (min(1, max(0, own)) - min(1, max(0, best))) * weight
        rows.append(
            {
                "name": name,
                "mine": values[name],
                "winner": row["value"],
                "weighted_delta": str(impact),
            }
        )
    return {
        "mine": mine["composite"],
        "winner": winner["composite"],
        "delta": str(Decimal(mine["composite"]) - Decimal(winner["composite"])),
        "components": sorted(rows, key=lambda row: Decimal(row["weighted_delta"])),
    }


def crown_report(args):
    if not args.central:
        raise ValueError("set CENTRAL_API_URL or supply --central")
    base = args.central.rstrip("/")
    key = config_signing_pubkey()
    snapshot = request_json(base + "/api/config")
    try:
        entries = verify_snapshot(snapshot, key)["entries"]
    except SnapshotInvalid:
        raise ReadUnavailable("invalid_config_snapshot") from None

    minter = minter_from_env()
    policies = instances(entries)
    lane = args.lane
    attempt = None
    if args.attempt_id is not None:
        identity = AttemptJournal(args.journal).identity(args.attempt_id)
        policy = policies.get(identity["task_type"])
        if not policy or args.slot_id is not None or lane not in (None, policy["lane_id"]):
            raise ValueError("choose an attempt for the selected managed lane")
        if identity["hotkey"] != minter.hotkey_ss58:
            raise ValueError("attempt belongs to a different hotkey")
        lane = policy["lane_id"]
        facts = observe(
            base, identity, netuid=args.netuid, signer=minter.sign_observation, config_pubkey=key
        )
        matches = [
            row
            for row in facts.get("managed_attempts", [])
            if row["instance_id"] == policy["instance_id"]
            and row["generation"] == policy["generation"]
            and row["profile_id"] == policy["scoring_profile_id"]
            and row["status"]["state"] == "finalized"
            and row["saebench"]["status"] == "complete"
        ]
        if len(matches) != 1:
            raise ValueError(
                "a completed score on the same lane generation and profile is required"
            )
        attempt = matches[0]

    targets = []
    if args.slot_id is None:
        for policy in policies.values():
            name = policy["lane_id"]
            if policy["status"] in {"active", "retiring"} and lane in (None, name):
                targets.append(("lane." + name, name, policy))
    if lane is None:
        for slot, policy in _slot_policies(entries).items():
            if policy["status"] == "enabled" and args.slot_id in (None, slot):
                targets.append((f"pertask.interp_sae.slot.{slot}.status", slot, None))
    if not targets:
        raise ValueError("no matching enabled lane or slot in the signed configuration")

    results = []
    complete = True
    for target, name, policy in targets:
        try:
            holder = _read(base, minter, args.netuid, snapshot["canonical_hash"], target, policy)
        except ReadUnavailable as exc:
            holder = {"status": "unavailable", "error": exc.code}
        if holder["status"] == "unavailable" or (
            holder["status"] == "held" and holder["scorecard"] is None
        ):
            complete = False
        if attempt and holder.get("scorecard"):
            holder["comparison"] = _comparison(holder["scorecard"], attempt)
        results.append({"lane" if policy else "slot": name, **holder})
    return {"status": "complete" if complete else "unavailable", "crowns": results}


def render(report):
    lines = []
    for item in report["crowns"]:
        name = item.get("lane") or item["slot"]
        if item["status"] != "held":
            lines.append(f"{name}  {item.get('error', item['status'])}")
            continue
        uid = item["uid"] if item["uid"] is not None else "unavailable"
        when = (
            datetime.fromtimestamp(item["confirmed_at_ms"] / 1000, timezone.utc).isoformat()
            if "lane" in item
            else f"epoch {item['epoch']}"
        )
        lines.append(f"{name}  UID {uid}  {item['hotkey']}  {when}")
        card = item["scorecard"]
        if not card:
            lines.append("  Measurements unavailable")
        elif "slot" in item:
            for metric, value in card.items():
                lines.append(f"  {metric:<24} {value}")
        else:
            for gate in card["eligibility"].values():
                lines.append(f"  {gate['metric']}  {gate.get('value', '—')}  {gate['status']}")
            comparison = item.get("comparison")
            if comparison:
                lines.append(f"  {'Metric':<22} {'Yours':>12} {'Winner':>12} {'Impact':>12}")
                for row in comparison["components"] + [{"name": "Composite", **comparison}]:
                    impact = Decimal(row.get("weighted_delta", comparison["delta"]))
                    lines.append(
                        f"  {row['name']:<22} {Decimal(row['mine']):>12.6f}"
                        f" {Decimal(row['winner']):>12.6f} {impact:>+12.6f}"
                    )
            else:
                for row in card["saebench"]["components"]:
                    lines.append(f"  {row['name']:<22} {row['value']}")
                lines.append(f"  Composite               {card['saebench']['composite']}")
            lines.append(
                "  Lower feature absorption is better. Each impact is your weighted gain or loss."
                if comparison
                else "  Lower feature absorption is better."
            )
        lines.append("")
    return "\n".join(lines).rstrip()
