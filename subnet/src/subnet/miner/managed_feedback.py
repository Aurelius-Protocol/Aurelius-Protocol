"""Validate the optional miner-safe SAE feedback envelope for display and journaling."""

import re

_TASK = re.compile(r"managed_sae_[0-9a-f]{32}")
_DECIMAL = re.compile(r"-?(0|[1-9][0-9]{0,14})(\.[0-9]{1,16})?")
_VALIDATOR_SCORE = re.compile(r"-?[0-9]{1,16}(\.[0-9]{1,17})?([eE][+-]?[0-9]{1,3})?")
_STATES = {"queued", "running", "awaiting_verdict", "finalized", "infrastructure_failure"}
_STAGES = {
    "admitted",
    "evaluator_queued",
    "native_evaluation",
    "scientific_completion",
    "evaluator_result",
    "evaluator_failure",
    "validator_failure",
    "validator_verdict",
}
_GATES = {
    "reconstruction": ("cross_entropy_recovery", "ratio"),
    "sparsity": ("mean_l0", "active_features_per_token"),
    "anti_collapse": ("dead_feature_fraction", "fraction"),
}


def _number(value):
    return isinstance(value, str) and _DECIMAL.fullmatch(value) is not None


def _text(value):
    return isinstance(value, str) and 0 < len(value) <= 128


def _status(value):
    return (
        isinstance(value, dict)
        and value["state"] in _STATES
        and value["stage"] in _STAGES
        and (
            (set(value) == {"state", "stage", "updated_at"} and _text(value["updated_at"]))
            or (
                set(value) == {"state", "stage", "updated_at", "observed_at"}
                and value["updated_at"] is None
                and _text(value["observed_at"])
            )
        )
    )


def _tokens(value):
    if not isinstance(value, dict) or set(value) != {"charge", "refund"}:
        return False
    charge, refund = value["charge"], value["refund"]
    return (
        isinstance(charge, dict)
        and set(charge) == {"status", "amount", "pool", "confirmed_at"}
        and charge["status"] == "recorded"
        and type(charge["amount"]) is int
        and charge["amount"] > 0
        and charge["pool"] in {"real", "synthetic"}
        and _text(charge["confirmed_at"])
        and isinstance(refund, dict)
        and set(refund) == {"status", "amount", "confirmed_at"}
        and refund["status"] in {"recorded", "not_observed"}
        and type(refund["amount"]) is int
        and refund["amount"] >= 0
        and (refund["confirmed_at"] is None or _text(refund["confirmed_at"]))
    )


def _gates(value):
    if not isinstance(value, dict) or set(value) != set(_GATES):
        return False
    for name, gate in value.items():
        if (
            not isinstance(gate, dict)
            or not {"status", "metric", "unit"} <= set(gate)
            or not set(gate) <= {"status", "metric", "unit", "threshold", "value", "definition"}
            or gate["status"] not in {"passed", "failed", "unavailable"}
            or (gate["metric"], gate["unit"]) != _GATES[name]
            or ("value" in gate and not _number(gate["value"]))
        ):
            return False
        if "definition" in gate and gate["definition"] != (
            "Mean L0 is the average number of active features per token."
        ):
            return False
        if "threshold" in gate:
            bounds = gate["threshold"]
            if (
                not isinstance(bounds, dict)
                or not bounds
                or not set(bounds) <= {"minimum", "maximum"}
                or not all(_number(bound) for bound in bounds.values())
            ):
                return False
    return True


def _bench(value):
    if (
        not isinstance(value, dict)
        or not {"status", "components"} <= set(value)
        or not set(value) <= {"status", "components", "composite", "comparison"}
        or value["status"] not in {"complete", "partial", "unavailable"}
        or not isinstance(value["components"], list)
        or len(value["components"]) > 32
    ):
        return False
    seen = set()
    for row in value["components"]:
        if (
            not isinstance(row, dict)
            or not {"name", "status"} <= set(row)
            or not set(row) <= {"name", "status", "value"}
            or not isinstance(row["name"], str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", row["name"])
            or row["name"] in seen
            or row["status"] not in {"complete", "skipped", "unavailable"}
            or (_number(row.get("value")) if "value" in row else False)
            != (row["status"] == "complete")
            or ("value" in row and row["status"] != "complete")
        ):
            return False
        seen.add(row["name"])
    if value["status"] == "complete":
        return (
            bool(seen)
            and all(row["status"] == "complete" for row in value["components"])
            and _number(value.get("composite"))
            and value.get("comparison")
            in {"improved_crown", "incumbent_retained", "duplicate_artifact"}
        )
    return "composite" not in value and "comparison" not in value


def valid_crown_card(card, policy):
    """Only accept complete measurements for the selected profile and metric set."""
    bench = card["saebench"]
    return (
        set(card) == {"profile_id", "policy_revision", "eligibility", "weights", "saebench"}
        and card["profile_id"] == policy["scoring_profile_id"]
        and type(card["policy_revision"]) is int
        and 1 <= card["policy_revision"] <= policy["revision"]
        and card["weights"] == policy["scoring_weights"]
        and _gates(card["eligibility"])
        and _bench(bench)
        and bench["status"] == "complete"
        and bench["comparison"] == "improved_crown"
        and {row["name"] for row in bench["components"]} == set(card["weights"])
    )


def verified_feedback(rows, identity, validators):
    if not isinstance(rows, list) or len(rows) > 32:
        return []
    output = []
    for row in rows:
        try:
            if _attempt(row, identity, validators):
                output.append(row)
        except (KeyError, TypeError):
            continue
    return output


def _attempt(row, identity, validators):
    if (
        not isinstance(row, dict)
        or set(row)
        != {
            "lane_id",
            "instance_id",
            "task_type",
            "generation",
            "policy_revision",
            "profile_id",
            "admitted_at",
            "status",
            "validator_result",
            "work_tokens",
            "eligibility",
            "saebench",
        }
        or not _text(row["task_type"])
        or not _TASK.fullmatch(row["task_type"])
        or ("task_type" in identity and row["task_type"] != identity["task_type"])
        or not all(
            _text(row[key]) for key in ("lane_id", "instance_id", "profile_id", "admitted_at")
        )
        or row["task_type"] != "managed_sae_" + row["instance_id"].replace("-", "")
        or any(
            type(row[key]) is not int or row[key] < 1 for key in ("generation", "policy_revision")
        )
        or not _status(row["status"])
        or not _tokens(row["work_tokens"])
        or not _gates(row["eligibility"])
        or not _bench(row["saebench"])
    ):
        return False
    result = row["validator_result"]
    return result is None or (
        isinstance(result, dict)
        and set(result) == {"id", "validator_hotkey", "verdict", "score", "inserted_at"}
        and {key: value for key, value in result.items() if key != "score"} in validators
        and (
            result["score"] is None
            or (isinstance(result["score"], str) and _VALIDATOR_SCORE.fullmatch(result["score"]))
        )
    )
