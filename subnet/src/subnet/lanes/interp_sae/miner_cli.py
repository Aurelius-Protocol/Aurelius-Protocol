"""SAE miner tools. Local preparation and measurements never submit or charge."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from subnet.miner.config_schema import SchemaUnavailable, load_published_entries, validate_config
from subnet.miner.journal import AttemptJournal, identity_for
from subnet.miner.read_client import mainnet_finalized_head
from subnet.miner.staging import StagingPool, item_id
from subnet.miner.trust import config_signing_pubkey
from subnet.shared.canonicalization import canonical_bytes
from subnet.shared.lane_instances import instance_for_lane, instances, template
from subnet.shared.managed_sae_pricing import managed_task
from .managed import (
    ARTIFACT_CONFIG,
    check_managed_bundle,
    managed_candidate,
    managed_window,
    require_qwen,
)
from .miner_checks import check_bundle, window_preview
from .stage import build_candidate, selectable_slot_policy


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "renew":
        from .renewal import main as renew

        return renew(argv[1:])
    parser = argparse.ArgumentParser(prog="aurelius-sae")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lanes", help="list signed managed lanes and legacy SAE slots")
    crowns = sub.add_parser("crowns", help="show current holders and their measured scores")
    target = crowns.add_mutually_exclusive_group()
    target.add_argument("--lane", help="managed lane ID")
    target.add_argument("--slot-id", help="legacy SAE slot ID")
    crowns.add_argument("--central", default=os.environ.get("CENTRAL_API_URL"))
    crowns.add_argument("--netuid", type=int, default=37)
    crowns.add_argument("--attempt-id", help="compare a managed attempt from your journal")
    crowns.add_argument("--journal")
    crowns.add_argument("--json", action="store_true", help="return structured scorecards")
    for name in ("check", "preview", "prepare", "artifact-config"):
        command = sub.add_parser(name)
        selection = command.add_mutually_exclusive_group(required=True)
        selection.add_argument("--lane", help="managed lane ID from aurelius-sae lanes")
        if name != "artifact-config":
            selection.add_argument("--slot-id", help="legacy SAE slot ID")
        if name in {"check", "prepare"}:
            command.add_argument("--bundle", required=True, type=Path)
        if name == "check":
            command.add_argument(
                "--eligibility", action="store_true", help="measure local public-sample gates"
            )
            command.add_argument(
                "--download-assets", action="store_true", help="fetch pinned public model and data"
            )
            command.add_argument("--assets-dir", type=Path, help="public preflight asset cache")
        if name in {"preview", "prepare"}:
            command.add_argument(
                "--head",
                type=int,
                help="observed finalized block height (required for legacy slots)",
            )
            command.add_argument("--slot-epoch", type=int)
            command.add_argument("--fanout-window", type=int)
        if name == "prepare":
            command.add_argument("--artifact-ref", required=True)
            command.add_argument("--hotkey", required=True)
            command.add_argument("--sparsity-target", help="required for legacy slots")
            command.add_argument("--stage", action="store_true")
            command.add_argument("--pool")
            command.add_argument("--journal")
    sub.add_parser("renew", help="opt-in automatic renewal with a persistent WT cap")
    status = sub.add_parser("status")
    status.add_argument("--journal")
    status.add_argument("--refresh", action="store_true")
    status.add_argument(
        "--accounting",
        action="store_true",
        help="read exact charge, refund, and managed SAE results with hotkey proof",
    )
    status.add_argument("--netuid", type=int)
    status.add_argument("--central", default=os.environ.get("CENTRAL_API_URL"))
    status.add_argument(
        "--validator",
        action="append",
        default=[],
        metavar="HOTKEY=HTTPS_URL",
        help="explicit validator progress endpoint; repeat for multiple validators",
    )
    status.add_argument("--attempt-id")
    status.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)
    if (
        args.command == "check"
        and not args.eligibility
        and (args.download_assets or args.assets_dir)
    ):
        parser.error("--download-assets and --assets-dir require --eligibility")
    try:
        if args.command == "crowns":
            from .crowns import crown_report, render

            report = crown_report(args)
            print(json.dumps(report, indent=2) if args.json else render(report))
            return 0 if report["status"] == "complete" else 2
        if args.command == "status":
            report = status_report(args)
        else:
            entries = load_published_entries()
            if args.command == "lanes":
                report = lane_report(entries)
            elif args.command == "check" and args.eligibility:
                from .eligibility import check_eligibility, no_profile

                if args.lane:
                    policy = instance_for_lane(entries, args.lane)
                    report = check_eligibility(
                        args.bundle,
                        policy,
                        assets_dir=args.assets_dir,
                        download=args.download_assets,
                    )
                else:
                    report = no_profile(slot_id=args.slot_id)
            elif args.lane:
                policy = require_qwen(instance_for_lane(entries, args.lane))
                if args.command == "artifact-config":
                    print(canonical_bytes(ARTIFACT_CONFIG).decode())
                    return 0
                report = managed_report(args, policy, entries)
            else:
                report = legacy_report(args, entries)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        if report.get("compatible") is False or report.get("status") == "unavailable":
            return 2
        return 1 if report.get("all_public_cutoffs_met") is False else 0
    except (OSError, ValueError, RuntimeError, KeyError, SchemaUnavailable) as exc:
        print(json.dumps({"status": "unavailable", "error": str(exc)[:500]}))
        return 2


def lane_report(entries):
    from .stage import _slot_policies

    return {
        "managed_lanes": list(instances(entries).values()),
        "legacy_slots": {
            slot_id: policy["status"] for slot_id, policy in _slot_policies(entries).items()
        },
        "window_blocks": entries.get("window_blocks"),
    }


def managed_report(args, policy, entries):
    if args.command == "check":
        return check_managed_bundle(args.bundle, policy)
    if args.slot_epoch is not None or getattr(args, "sparsity_target", None) is not None:
        raise ValueError("managed lanes use --fanout-window and their installed sparsity profile")
    if args.command == "prepare":
        checks = check_managed_bundle(args.bundle, policy)
        if not checks["compatible"]:
            return checks
    head = args.head if args.head is not None else mainnet_finalized_head()
    window = managed_window(
        policy, head=head, window_blocks=entries["window_blocks"], fanout_window=args.fanout_window
    )
    if args.head is None:
        window["head_source"] = "chain_finalized"
    if args.command == "preview":
        return window
    if window["status"] == "expired":
        raise ValueError("fanout window expired; preview a new window")
    candidate = managed_candidate(
        checks, window, artifact_ref=args.artifact_ref, hotkey=args.hotkey
    )
    schema = template(policy["template_id"])["submission_schema"]
    return record_candidate(args, candidate, window, checks, schema)


def legacy_report(args, entries):
    if getattr(args, "fanout_window", None) is not None:
        raise ValueError("legacy slots use --slot-epoch")
    policy = selectable_slot_policy(entries, args.slot_id)
    if args.command == "check":
        return check_bundle(args.bundle, policy)
    if args.head is None:
        raise ValueError("--head is required for legacy slots")
    window = window_preview(
        policy, head=args.head, epoch=args.slot_epoch, window_blocks=entries["window_blocks"]
    )
    window["head_source"] = "caller_supplied_finalized_observation"
    if args.command == "preview":
        return window
    if args.sparsity_target is None:
        raise ValueError("--sparsity-target is required for legacy slots")
    if window["status"] == "expired":
        raise ValueError("commit window expired; preview the next eligible epoch")
    checks = check_bundle(args.bundle, policy)
    if not checks["compatible"]:
        return checks
    candidate = build_candidate(
        args.bundle,
        artifact_ref=args.artifact_ref,
        slot_id=args.slot_id,
        slot_epoch=window["slot_epoch"],
        sparsity_target=args.sparsity_target,
        policy=policy,
        window_blocks=entries["window_blocks"],
        ref_hotkey=args.hotkey if args.artifact_ref.startswith("aurelius-artifact://") else None,
    )
    return record_candidate(
        args, candidate, window, checks, entries.get("config_schema.interp_sae")
    )


def record_candidate(args, candidate, window, checks, schema):
    errors = validate_config(candidate["config"], schema)
    if errors:
        raise ValueError("; ".join(errors))
    identity = identity_for(candidate, args.hotkey)
    journal = AttemptJournal(args.journal)
    identifier = journal.record(identity, "prepared", "local", {"window": window, "checks": checks})
    if args.stage:
        pool = StagingPool(args.pool)
        if managed_task(candidate["task_type"]):
            if not pool.add_once(candidate) and not pool.enabled().get(item_id(candidate), True):
                raise ValueError("candidate is staged but disabled; use aurelius-miner pool enable")
        else:
            pool.add(candidate)
        journal.record(identity, "staged", "local")
    return {
        "attempt_id": identifier,
        "identity": identity,
        "window": window,
        "staged": args.stage,
        "candidate": candidate,
        "checks": checks,
    }


def status_report(args):
    from .miner_results import refresh

    journal = AttemptJournal(args.journal)
    attempts = journal.attempts(limit=args.limit)
    if args.attempt_id:
        attempts = [row for row in attempts if row["attempt_id"] == args.attempt_id]
        if not attempts:
            raise ValueError("attempt not found within the selected journal limit")
    if (args.refresh or args.accounting) and not args.central:
        raise ValueError("--central is required for remote observations")
    minter = None
    if args.accounting or args.validator:
        from subnet.miner.serve import minter_from_env

        if args.netuid is None:
            raise ValueError("accounting requires --netuid")
        public_key = config_signing_pubkey()
        minter = minter_from_env()
    observations = []
    for attempt in attempts:
        identity = attempt["identity"]
        result = {"attempt_id": attempt["attempt_id"]}
        if args.refresh:
            result["public"] = (
                {"status": "managed_lane_public_verdict_unavailable"}
                if managed_task(identity["task_type"])
                else refresh(journal, identity, args.central)
            )
        if args.accounting and minter is not None:
            from subnet.miner.observation_client import observe

            if identity["hotkey"] != minter.hotkey_ss58:
                result["accounting"] = {"status": "different_hotkey"}
            else:
                try:
                    facts = observe(
                        args.central,
                        identity,
                        netuid=args.netuid,
                        signer=minter.sign_observation,
                        config_pubkey=public_key,
                    )
                    journal.record(identity, "charge_observation", "central", facts)
                    result["accounting"] = facts
                    events = next(
                        row["events"]
                        for row in journal.attempts(limit=args.limit)
                        if row["attempt_id"] == attempt["attempt_id"]
                    )
                    reports = {
                        event["data"]["id"]: event["data"]["report"]
                        for event in events
                        if event["stage"] == "result"
                    }
                    result["validator_results"] = [
                        dict(validator, report=reports.get(validator["id"]))
                        for validator in facts["validators"]
                    ]
                except (ValueError, RuntimeError, OSError) as exc:
                    journal.record(
                        identity, "status_unavailable", "central", {"code": str(exc)[:100]}
                    )
                    result["accounting"] = {"status": "unavailable"}
        if args.validator and identity["hotkey"] == minter.hotkey_ss58:
            from subnet.miner.observation_client import progress

            for endpoint in args.validator:
                validator, separator, url = endpoint.partition("=")
                if not separator:
                    raise ValueError("validator endpoint must be HOTKEY=HTTPS_URL")
                try:
                    facts = progress(
                        url,
                        identity,
                        netuid=args.netuid,
                        validator_hotkey=validator,
                        signer=minter.sign_observation,
                        config_pubkey=public_key,
                    )
                    journal.record(identity, "validator_progress", "validator", facts)
                except (ValueError, RuntimeError, OSError, TypeError) as exc:
                    journal.record(
                        identity,
                        "status_unavailable",
                        "validator",
                        {"validator_hotkey": validator, "code": str(exc)[:100]},
                    )
        observations.append(result)
    identifiers = {row["attempt_id"] for row in attempts}
    return {
        "schema_version": 1,
        "authority": "observations_only",
        "refresh": observations,
        "attempts": [
            row for row in journal.attempts(limit=args.limit) if row["attempt_id"] in identifiers
        ],
    }


if __name__ == "__main__":
    raise SystemExit(main())
