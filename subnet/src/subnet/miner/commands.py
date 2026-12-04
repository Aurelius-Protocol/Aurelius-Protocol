"""Miner CLI command bodies (plan §1.8): `validate`, `balance`, `observe`, `ready`.

CONTRACT (capsule header)
- `validate`: check every staged item against the PUBLISHED config_schema (never a lane import);
  invalid configs are surfaced and the command exits non-zero (a pre-submission hygiene gate).
- `balance`: a PUBLIC affordability read (`/api/can_afford`) + the deposit address — the miner
  never authenticates (only validators hold sessions) and never charges (invariant 1).
- `observe`: refresh charge/refund and validator-progress facts into the local journal. It signs
  only read-only observation requests with the hotkey, and it never charges.
- `ready`: check whether a staged candidate is eligible for a fanout window.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlencode

from subnet.miner import config_schema
from subnet.miner.read_client import mainnet_finalized_head
from subnet.miner.staging import ELIGIBLE_FANOUT_WINDOW, StagingPool, item_id
from subnet.shared.managed_sae_pricing import managed_task


class ServingHotkeyUnavailable(ValueError):
    """The configured serving wallet could not supply a hotkey for readiness."""


def _central() -> str:
    return os.environ.get("CENTRAL_API_URL", "https://central.aureliusaligned.ai").rstrip("/")


def _get(path: str) -> dict:
    with urllib.request.urlopen(f"{_central()}{path}", timeout=10) as resp:
        return json.loads(resp.read().decode())


def run_validate(task_type_default: str = "synthetic") -> int:
    """Validate every staged item against the published schema for its task type. Exit 1 if any
    item is invalid (or a schema is unavailable), 0 if all pass (or the pool is empty)."""
    pool = StagingPool()
    items = pool.items()
    if not items:
        print(f"[aurelius-miner] validate: no staged items in {pool.path}", flush=True)
        return 0

    schemas: dict[str, dict] = {}
    invalid = 0
    for i, item in enumerate(items):
        task_type = item.get("task_type", task_type_default)
        try:
            schema = schemas.get(task_type) or schemas.setdefault(
                task_type, config_schema.load_published_schema(task_type)
            )
        except config_schema.SchemaUnavailable as e:
            print(f"[aurelius-miner] validate: item {i}: schema unavailable: {e}", flush=True)
            invalid += 1
            continue
        published_version = schema.get("schema_version")
        if (
            type(published_version) is not int
            or type(item.get("schema_version")) is not int
            or item["schema_version"] != published_version
        ):
            print(
                f"[aurelius-miner] validate: item {i} INVALID: schema_version "
                f"{item.get('schema_version')!r} != published {published_version!r}",
                flush=True,
            )
            invalid += 1
            continue
        errors = config_schema.validate_submission_config(task_type, item.get("config", {}), schema)
        if errors:
            invalid += 1
            print(f"[aurelius-miner] validate: item {i} INVALID: {'; '.join(errors)}", flush=True)
        else:
            print(f"[aurelius-miner] validate: item {i} ok ({task_type})", flush=True)

    print(f"[aurelius-miner] validate: {len(items) - invalid}/{len(items)} valid", flush=True)
    return 1 if invalid else 0


def run_balance(hotkey_ss58: str, task_type: str = "synthetic") -> int:
    """Report affordability (public read) + the deposit address. No session, no coldkey."""
    try:
        query = urlencode({"hotkey_ss58": hotkey_ss58, "task_type": task_type})
        afford = _get(f"/api/can_afford?{query}")
        can = afford.get("can_afford")
        if type(can) is not bool:
            raise ValueError("invalid affordability response")
    except (urllib.error.URLError, OSError, ValueError):
        can = None  # unknown is distinct from insufficient; neither authorizes work
    try:
        address = _get("/api/deposit_address").get("address", "<unavailable>")
    except (urllib.error.URLError, OSError, ValueError):
        address = "<unavailable>"

    print(
        f"[aurelius-miner] balance: hotkey={hotkey_ss58} can_afford({task_type})={can if can is not None else 'unavailable'}; "
        f"deposit work-tokens to {address}",
        flush=True,
    )
    return 2 if can is None else 0


class WindowNotReady(ValueError):
    """A candidate readiness check lacks a usable finalized fanout window."""


def _check_readiness_window(doc: dict, fanout_window: int, entries: dict) -> None:
    width = entries.get("window_blocks")
    if type(width) is not int or width <= 0:
        raise WindowNotReady("signed_window_width_unavailable")
    try:
        head = mainnet_finalized_head()
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        doc["detail"] = f"Could not verify the finalized mainnet window ({type(exc).__name__})."
        raise WindowNotReady("finalized_window_unavailable") from None
    current = head // width
    doc["finalized_block"] = head
    doc["current_fanout_window"] = current
    if fanout_window < current:
        doc["window_status"] = "expired"
        raise WindowNotReady("fanout_window_expired")
    doc["window_status"] = "open" if fanout_window == current else "upcoming"


def run_readiness(
    task_type: str, fanout_window: int, *, entries: dict | None = None, local_only: bool = False
) -> int:
    """Check the local pool using the same candidate and hotkey rules as serving."""
    pool = StagingPool()
    doc = {
        "ready": False,
        "scope": "local_candidate",
        "task_type": task_type,
        "fanout_window": fanout_window,
        "item_id": None,
        "pool_path": str(pool.path),
        "window_status": "unchecked",
    }
    diagnostics = {}

    def reject(item: dict, reason: str, errors: list[str]) -> None:
        entry = diagnostics.setdefault(reason, {"count": 0})
        entry["count"] += 1
        entry["example"] = {
            "item_id": item_id(item),
            "task_type": item.get("task_type"),
            "schema_version": item.get("schema_version"),
            ELIGIBLE_FANOUT_WINDOW: item.get(ELIGIBLE_FANOUT_WINDOW),
        }
        if errors:
            entry["example"]["errors"] = errors

    def disabled(item: dict) -> None:
        if isinstance(item, dict) and item.get("task_type") == task_type:
            reject(item, "candidate_disabled", [])

    try:
        if not pool.active_items(on_disabled=disabled):
            doc["reason"] = "empty_or_disabled_pool"
        else:
            if entries is None:
                entries = config_schema.load_published_entries()
            schema = config_schema.load_published_schema(task_type, entries=entries)
            doc["schema_version"] = schema["schema_version"]
            if not local_only:
                _check_readiness_window(doc, fanout_window, entries)

            def validate(config: dict) -> list[str]:
                if managed_task(task_type) and "serving_hotkey_ss58" not in doc:
                    from subnet.miner.serve import minter_from_env

                    try:
                        doc["serving_hotkey_ss58"] = minter_from_env().hotkey_ss58
                    except Exception as exc:
                        raise ServingHotkeyUnavailable(type(exc).__name__) from None
                return config_schema.validate_submission_config(
                    task_type, config, schema, hotkey=doc.get("serving_hotkey_ss58")
                )

            item = pool.first_valid(
                task_type=task_type,
                schema_version=schema["schema_version"],
                fanout_window=fanout_window,
                validate=validate,
                require_window_scoped=True,
                on_rejection=reject,
            )
            if item is not None:
                pool.pin_selection(item, fanout_window, persist=False)
            doc.update(
                ready=item is not None,
                item_id=item_id(item) if item else None,
                reason="eligible" if item else "no_eligible_candidate",
            )
    except WindowNotReady as exc:
        doc["reason"] = str(exc)
    except ServingHotkeyUnavailable as exc:
        doc["reason"] = "serving_hotkey_unavailable"
        doc["detail"] = (
            f"Could not read the serving wallet hotkey ({exc}). "
            "Use the same AURELIUS_BT_WALLET_PATH, AURELIUS_BT_WALLET and "
            "AURELIUS_BT_HOTKEY as aurelius-miner serve."
        )
    except (OSError, ValueError, KeyError, config_schema.SchemaUnavailable) as exc:
        doc["reason"] = str(exc)
    if not doc["ready"] and diagnostics:
        doc["diagnostics"] = diagnostics
    print(json.dumps(doc, sort_keys=True))
    return 0 if doc["ready"] else 1


def run_observe(
    central: str,
    *,
    netuid: int,
    journal=None,
    limit: int = 20,
    validators: list[str] | None = None,
) -> int:
    """Lane-agnostic refresh of remote submission observations into the local journal.

    Signs only with the serving hotkey (fresh proof per read, never a session); records
    ``charge_observation`` from central and ``validator_progress`` per validator endpoint.
    Unavailable evidence is journaled as ``status_unavailable`` — absence stays unknown,
    never an inferred verdict. No candidate, payment, or coldkey interaction.
    """
    import sys

    from subnet.miner.journal import AttemptJournal
    from subnet.miner.observation_client import observe, progress
    from subnet.miner.serve import minter_from_env
    from subnet.miner.trust import config_signing_pubkey

    try:
        public_key = config_signing_pubkey()
    except ValueError as exc:
        print(
            f"[aurelius-miner] observe: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if validators and any("=" not in endpoint for endpoint in validators):
        print(
            "[aurelius-miner] observe: --validator endpoints must be HOTKEY=URL",
            file=sys.stderr,
            flush=True,
        )
        return 2
    minter = minter_from_env()
    book = AttemptJournal(journal)
    results = []
    for attempt in book.attempts(limit=limit):
        identity = attempt["identity"]
        row = {"attempt_id": attempt["attempt_id"]}
        if identity["hotkey"] != minter.hotkey_ss58:
            row["accounting"] = {"status": "different_hotkey"}
            results.append(row)
            continue
        try:
            facts = observe(
                central,
                identity,
                netuid=netuid,
                signer=minter.sign_observation,
                config_pubkey=public_key,
            )
            book.record(identity, "charge_observation", "central", facts)
            row["accounting"] = {key: facts[key] for key in ("charge", "refund", "observed_at")}
            row["validators"] = facts["validators"]
        except (ValueError, RuntimeError, OSError) as exc:
            book.record(identity, "status_unavailable", "central", {"code": str(exc)[:100]})
            row["accounting"] = {"status": "unavailable"}
        for endpoint in validators or []:
            validator, _, url = endpoint.partition("=")
            try:
                facts = progress(
                    url,
                    identity,
                    netuid=netuid,
                    validator_hotkey=validator,
                    signer=minter.sign_observation,
                    config_pubkey=public_key,
                )
                book.record(identity, "validator_progress", "validator", facts)
                row.setdefault("progress", []).append(
                    {"validator_hotkey": validator, "observed_at": facts["observed_at"]}
                )
            except (ValueError, RuntimeError, OSError, TypeError) as exc:
                book.record(
                    identity,
                    "status_unavailable",
                    "validator",
                    {"validator_hotkey": validator, "code": str(exc)[:100]},
                )
                row.setdefault("progress", []).append(
                    {"validator_hotkey": validator, "status": "unavailable"}
                )
        results.append(row)
    print(
        json.dumps(
            {"schema_version": 1, "authority": "observations_only", "refresh": results},
            sort_keys=True,
        )
    )
    return 0
