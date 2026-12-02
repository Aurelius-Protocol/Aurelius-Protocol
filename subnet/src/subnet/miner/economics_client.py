"""Read own economics with hotkey authority and independently checked signed prices."""

import secrets
import time
from .read_client import ReadUnavailable, request_json
from subnet.shared.config_snapshot import verify_snapshot
from subnet.shared.lane_instances import instances, intake_open
from subnet.shared import managed_sae_pricing
from subnet.shared.miner_economics import signed_bytes
from subnet.shared.price_policy import validate_entries, resolve, shipped_catalog
from subnet.shared.ss58 import ss58_decode


def _owner_conviction_reports(weights: dict, coldkey: str) -> bool:
    """Accept Central's advisory projection for this beneficiary."""
    if (
        type(weights) is not dict
        or set(weights) != {"status", "model", "reports"}
        or weights["model"] != "owner_conviction"
        or type(weights["reports"]) is not list
        or not weights["reports"]
    ):
        return False
    statuses = set()
    for row in weights["reports"]:
        if (
            type(row) is not dict
            or set(row)
            != {
                "validator",
                "status",
                "stale",
                "refusal",
                "as_of_block",
                "valid_until_block",
                "period_digest",
                "owner_hotkey",
                "lanes",
                "standing",
            }
            or row["status"] not in ("reported", "stale", "unavailable")
            or row["stale"] is not (row["status"] == "stale")
            or type(row["as_of_block"]) is not int
            or type(row["valid_until_block"]) is not int
            or not 0 <= row["as_of_block"] <= row["valid_until_block"]
            or type(row["lanes"]) is not list
            or any(type(lane) is not str for lane in row["lanes"])
            or (
                row["standing"] is not None
                and (type(row["standing"]) is not dict or row["standing"].get("coldkey") != coldkey)
            )
        ):
            return False
        ss58_decode(row["validator"])
        statuses.add(row["status"])
    return weights["status"] == next(
        status for status in ("reported", "stale", "unavailable") if status in statuses
    )


def read_economics(base_url, *, hotkey, netuid, signer, config_pubkey, fetch=request_json):
    snapshot = fetch(base_url.rstrip("/") + "/api/config")
    verified = verify_snapshot(snapshot, config_pubkey)
    entries = validate_entries(verified["entries"])
    body = dict(
        hotkey=hotkey,
        netuid=netuid,
        config_hash=snapshot["canonical_hash"],
        timestamp=int(time.time()),
        nonce=secrets.token_hex(32),
    )
    signature = signer(signed_bytes(body))
    if type(signature) is not bytes or len(signature) != 64:
        raise ReadUnavailable("invalid_hotkey_signature")
    response = fetch(
        base_url.rstrip("/") + "/api/miner/economics",
        body={**body, "signature_hex": signature.hex()},
    )
    try:
        if (
            type(response) is not dict
            or set(response)
            != {
                "schema_version",
                "identity",
                "config_hash",
                "finalized_block",
                "observed_at",
                "pricing",
                "account",
                "capital",
                "purchase_conversion",
                "weights",
                "emissions",
            }
            or type(response["schema_version"]) is not int
            or response["schema_version"] != 1
            or response["config_hash"] != body["config_hash"]
            or set(response["identity"]) != {"coldkey", "hotkey", "netuid"}
            or response["identity"]["hotkey"] != hotkey
            or response["identity"]["netuid"] != netuid
        ):
            raise ValueError("scope")
        ss58_decode(response["identity"]["coldkey"])
        for field in ("finalized_block", "observed_at"):
            if type(response[field]) is not int or response[field] < 0:
                raise ValueError("coordinate")
        account = response["account"]
        balance = account["balance"]
        receipts = account["receipts"]
        if (
            set(account) != {"balance", "receipts"}
            or set(balance)
            != {
                "available_real",
                "available_synthetic",
                "deposited_lifetime",
                "consumed_lifetime",
                "synthetic_granted_lifetime",
                "synthetic_consumed_lifetime",
            }
            or any(type(value) is not int or value < 0 for value in balance.values())
            or set(receipts)
            != {"real", "synthetic", "more_real", "more_synthetic", "limit_per_ledger"}
            or receipts["limit_per_ledger"] != 25
        ):
            raise ValueError("account")
        for ledger in ("real", "synthetic"):
            if (
                type(receipts["more_" + ledger]) is not bool
                or type(receipts[ledger]) is not list
                or len(receipts[ledger]) > 25
            ):
                raise ValueError("receipts")
            for row in receipts[ledger]:
                if (
                    type(row) is not dict
                    or set(row)
                    != {"id", "kind", "amount", "receipt", "signature_hex", "key_id", "inserted_at"}
                    or type(row["receipt"]) is not dict
                    or type(row["amount"]) is not int
                ):
                    raise ValueError("receipt")
        pricing = response["pricing"]
        document = entries.get("price_policy")
        if pricing["announced"] != document:
            raise ValueError("announced policy")
        if document is None:
            if pricing != {"status": "unpriced", "announced": None, "active": None}:
                raise ValueError("unpriced")
        elif response["finalized_block"] < document["current"]["effective_from_block"]:
            if pricing != {"status": "pending", "announced": document, "active": None}:
                raise ValueError("pending")
        else:
            expected = resolve(document, response["finalized_block"], shipped_catalog())
            if pricing != {
                "status": "available",
                "announced": document,
                "active": expected,
                "purpose": "published_policy_preview",
            }:
                raise ValueError("active policy")
        for field in ("capital", "purchase_conversion", "weights", "emissions"):
            if field == "weights" and _owner_conviction_reports(
                response[field], response["identity"]["coldkey"]
            ):
                continue
            if (
                type(response[field]) is not dict
                or set(response[field]) != {"status", "reason"}
                or response[field]["status"]
                != ("not_observed" if field == "emissions" else "unavailable")
                or type(response[field]["reason"]) is not str
            ):
                raise ValueError("unsupported economic claim")
        lanes = instances(entries)
    except (TypeError, ValueError, KeyError) as exc:
        raise ReadUnavailable("invalid_economics") from exc
    if not lanes:
        return response
    return {
        **response,
        "managed_lane_tariffs": [
            {
                "lane_id": lane["lane_id"],
                "task_type": task,
                "tariff_version": managed_sae_pricing.TARIFF_VERSION,
                "cost_model_version": managed_sae_pricing.COST_MODEL_VERSION,
                "cost_class": managed_sae_pricing.COST_CLASS,
                "work_tokens": managed_sae_pricing.WORK_TOKENS,
            }
            for task, lane in sorted(lanes.items())
            if intake_open(lane, response["finalized_block"])
        ],
    }
