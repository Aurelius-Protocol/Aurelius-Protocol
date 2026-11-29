"""Exact, dependency-free lane lifecycle and pool arithmetic (ADR-0521).

Inputs are authenticated policy/facts supplied by the caller. This module cannot
establish a scientific win, grant authority, charge, sign, or publish weights.
Unknown/missing evidence refuses; economic reductions are never renormalized.
"""

from __future__ import annotations

import re
from copy import deepcopy
from fractions import Fraction
from typing import Mapping

DAY = 86_400
MAX_INT = 2**63 - 1
MAX_LANES = 16
_ID = re.compile(r"[a-z0-9_]{1,64}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]{1,36})?\Z")
_LIFECYCLE = frozenset(
    {
        "duration_seconds",
        "decay_curve",
        "decay_days",
        "revival_enabled",
        "revival_after_days",
        "revived_decay_days",
    }
)
_CROWN = frozenset({"event_id", "semantic_sha256", "artifact_sha256", "hotkey", "confirmed_at"})


class LaneRewardError(ValueError):
    """Closed trust-boundary refusal, never an implicit zero/fallback."""


def encode_pool_weights(payouts: Mapping[int, Fraction], *, burn_uid: int) -> dict[int, int]:
    """Conservative SDK11 fixed point: quantization can only reduce a payout.

    Each destination is bounded by its exact pre-wire entitlement. All rounding
    residual goes to burn. The maximum emitted integer is exactly 65535, so the
    existing SDK max-upscale/round codec reproduces these integers unchanged.
    This is applied after summing exact lane contributions into the single vector.
    """
    _require(type(burn_uid) is int and 0 <= burn_uid < 65536, "invalid_wire_uid")
    _require(isinstance(payouts, Mapping), "invalid_wire_payouts")
    for uid, value in payouts.items():
        _require(type(uid) is int and 0 <= uid < 65536 and uid != burn_uid, "invalid_wire_uid")
        _require(type(value) is Fraction and 0 <= value <= 1, "invalid_wire_payouts")
    total = sum(payouts.values(), Fraction(0))
    _require(total <= 1, "invalid_wire_payouts")
    positive = {uid: value for uid, value in payouts.items() if value > 0}
    if not positive:
        return {burn_uid: 65535}
    burn = 1 - total
    scale = Fraction(65535) / max(burn, *positive.values())
    units = {uid: int(scale * value) for uid, value in positive.items()}
    remainder = scale - sum(units.values())
    burn_units = -(-remainder.numerator // remainder.denominator)
    if burn_units > 65535:
        # Near a maximal burn destination, reserving at most one unit per miner
        # bounds every floor error while keeping the burn integer within u16.
        scale = Fraction(65535 - len(positive)) / burn
        units = {uid: int(scale * value) for uid, value in positive.items()}
        burn_units = 65535
    if burn_units:
        units[burn_uid] = burn_units
    return {uid: value for uid, value in units.items() if value > 0}


def _require(condition: bool, kind: str = "invalid_lane_reward_policy") -> None:
    if not condition:
        raise LaneRewardError(kind)


def _integer(value: object, minimum: int = 0) -> None:
    _require(type(value) is int and minimum <= value <= MAX_INT)


def unit_decimal(value: object) -> Fraction:
    _require(type(value) is str and len(value) <= 128 and _DECIMAL.fullmatch(value) is not None)
    result = Fraction(value)
    _require(0 <= result <= 1)
    return result


def _factor(value: object, kind: str) -> Fraction:
    _require(type(value) in (Fraction, int) and not isinstance(value, bool), kind)
    _require(0 <= value <= 1, kind)
    return Fraction(value)


def default_lifecycle() -> dict:
    """Zero duration is the signed, null-free representation of unlimited."""
    return {
        "duration_seconds": 0,
        "decay_curve": "late_drop_v1",
        "decay_days": 14,
        "revival_enabled": True,
        "revival_after_days": 30,
        "revived_decay_days": 30,
    }


def validate_lifecycle(policy: object) -> dict:
    _require(type(policy) is dict and set(policy) == _LIFECYCLE)
    _integer(policy["duration_seconds"])
    _require(policy["decay_curve"] in {"none", "late_drop_v1"})
    _require(type(policy["revival_enabled"]) is bool)
    for key in ("decay_days", "revival_after_days", "revived_decay_days"):
        _integer(policy[key], 1)
        _require(policy[key] <= MAX_INT // DAY)
    _require(policy["revived_decay_days"] >= policy["decay_days"])
    return deepcopy(policy)


def initial_state(activated_at: int) -> dict:
    _integer(activated_at)
    return {"activated_at": activated_at, "incumbent": None, "revived": False, "crown_history": []}


def _timestamp_scale(scale: int) -> None:
    _require(type(scale) is int and scale in (1, 1000), "invalid_timestamp_scale")


def _ended(state: Mapping, policy: Mapping, timestamp: int, scale: int) -> bool:
    duration = policy["duration_seconds"]
    return (duration > 0 and timestamp >= state["activated_at"] + duration * scale) or (
        "retired_at" in state and timestamp >= state["retired_at"]
    )


def _state(state: object, timestamp: int) -> None:
    _integer(timestamp)
    _require(
        type(state) is dict
        and {"activated_at", "incumbent", "revived", "crown_history"} <= set(state),
        "invalid_lifecycle_state",
    )
    _require(
        set(state) <= {"activated_at", "incumbent", "revived", "crown_history", "retired_at"},
        "invalid_lifecycle_state",
    )
    _integer(state["activated_at"])
    _require(timestamp >= state["activated_at"], "time_before_activation")
    _require(
        type(state["revived"]) is bool and type(state["crown_history"]) is list,
        "invalid_lifecycle_state",
    )
    if "retired_at" in state:
        _integer(state["retired_at"])
        _require(state["retired_at"] >= state["activated_at"], "invalid_lifecycle_state")
    if state["incumbent"] is not None:
        _crown(state["incumbent"])
        _require(timestamp >= state["incumbent"]["confirmed_at"], "time_before_crown")


def _crown(fact: object) -> None:
    _require(type(fact) is dict and set(fact) == _CROWN, "invalid_crown_fact")
    for key in ("event_id", "semantic_sha256", "artifact_sha256"):
        _require(
            type(fact[key]) is str and _SHA.fullmatch(fact[key]) is not None, "invalid_crown_fact"
        )
    _require(
        type(fact["hotkey"]) is str and 1 <= len(fact["hotkey"].encode()) <= 128,
        "invalid_crown_fact",
    )
    _integer(fact["confirmed_at"])


def decay_factor(
    state: dict, policy: dict, timestamp: int, *, timestamp_scale: int = 1
) -> Fraction:
    """Replay in seconds or canonical chain milliseconds without rounding the clock."""
    validate_lifecycle(policy)
    _timestamp_scale(timestamp_scale)
    _state(state, timestamp)
    if _ended(state, policy, timestamp, timestamp_scale):
        return Fraction(0)
    if policy["decay_curve"] == "none" or state["incumbent"] is None:
        return Fraction(1)
    period = policy["revived_decay_days"] if state["revived"] else policy["decay_days"]
    elapsed = (timestamp - state["incumbent"]["confirmed_at"]) // (DAY * timestamp_scale)
    return Fraction(1) - Fraction(min(elapsed, period), period) ** 4


def apply_crown(state: dict, fact: dict, policy: dict, *, timestamp_scale: int = 1) -> dict:
    """Fold an already proven improved crown, refusing semantic/event replay."""
    validate_lifecycle(policy)
    _timestamp_scale(timestamp_scale)
    _crown(fact)
    # Historical idempotent deliveries do not rewind the projection's clock.
    for previous in state.get("crown_history", []):
        if previous["event_id"] == fact["event_id"]:
            _require(previous == fact, "conflicting_crown_fact")
            return deepcopy(state)
    _state(state, fact["confirmed_at"])
    _require(not _ended(state, policy, fact["confirmed_at"], timestamp_scale), "lane_ended")
    _require(
        all(old["semantic_sha256"] != fact["semantic_sha256"] for old in state["crown_history"]),
        "unchanged_artifact",
    )
    result = deepcopy(state)
    incumbent = state["incumbent"]
    if incumbent is not None and policy["revival_enabled"] and policy["decay_curve"] != "none":
        period = policy["revived_decay_days"] if state["revived"] else policy["decay_days"]
        zero_since = incumbent["confirmed_at"] + period * DAY * timestamp_scale
        if (
            fact["confirmed_at"]
            >= zero_since + policy["revival_after_days"] * DAY * timestamp_scale
        ):
            result["revived"] = True
    result["incumbent"] = deepcopy(fact)
    result["crown_history"].append(deepcopy(fact))
    return result


def validate_pool(policy: object) -> dict:
    _require(type(policy) is dict and type(policy.get("schema_version")) is int)
    version = policy["schema_version"]
    _require(version in (1, 2))
    fields = {"schema_version", "pool_fraction", "lanes"}
    if version == 2:
        fields.update(("legacy_transitions", "stake_supplements"))
    _require(set(policy) == fields)
    fraction = unit_decimal(policy["pool_fraction"])
    lanes = policy["lanes"]
    _require(type(lanes) is dict and len(lanes) <= MAX_LANES)
    total = Fraction(0)
    for identifier, lane in lanes.items():
        _require(type(identifier) is str and _ID.fullmatch(identifier) is not None)
        _require(
            type(lane) is dict
            and set(lane) == {"reservation", "maximum", "unused_rewards", "receive_rebalance"}
        )
        reservation, maximum = unit_decimal(lane["reservation"]), unit_decimal(lane["maximum"])
        _require(reservation <= maximum)
        _require(lane["unused_rewards"] in {"burn", "rebalance"})
        _require(type(lane["receive_rebalance"]) is bool)
        total += reservation
    _require(total <= (1 if version == 1 else fraction), "pool_overcommitted")
    if version == 2:
        transitions, supplements = policy["legacy_transitions"], policy["stake_supplements"]
        _require(type(transitions) is dict and set(transitions) <= set(lanes))
        _require(type(supplements) is dict and set(supplements) <= set(lanes) - set(transitions))
        for name, transition in transitions.items():
            _require(
                type(transition) is dict
                and set(transition)
                == {
                    "successor_lane_id",
                    "duration_seconds",
                }
            )
            successor = transition["successor_lane_id"]
            _require(type(successor) is str and successor in lanes and successor not in transitions)
            _integer(transition["duration_seconds"], 1)
            _require(transition["duration_seconds"] <= MAX_INT // 1000)
            _require(
                lanes[name]["unused_rewards"] == "burn" and not lanes[name]["receive_rebalance"]
            )
        for supplement in supplements.values():
            _require(
                type(supplement) is dict and set(supplement) == {"reference_principal", "maximum"}
            )
            reference = supplement["reference_principal"]
            _require(
                type(reference) is str and len(reference) <= 128 and _DECIMAL.fullmatch(reference)
            )
            _require(Fraction(reference) > 0 and unit_decimal(supplement["maximum"]) > 0)
    return deepcopy(policy)


def absolute_pool_budget(policy: Mapping, value: str) -> Fraction:
    amount = unit_decimal(value)
    return (
        unit_decimal(policy["pool_fraction"]) * amount if policy["schema_version"] == 1 else amount
    )


def allocate_pool(
    policy: dict,
    decay: Mapping[str, Fraction],
    eligible: set[str],
    conditioners: Mapping[str, Fraction] | None = None,
) -> dict:
    """Allocate lifecycle releases to all opted-in eligible decayed headroom."""
    validate_pool(policy)
    lanes = policy["lanes"]
    _require(set(decay) == set(lanes), "decay_evidence")
    _require(type(eligible) in (set, frozenset) and eligible <= set(lanes), "eligibility_evidence")
    modifiers = conditioners or {}
    _require(set(modifiers) <= set(lanes), "conditioner_evidence")
    factors = {name: _factor(value, "decay_evidence") for name, value in decay.items()}
    modifiers = {name: _factor(value, "conditioner_evidence") for name, value in modifiers.items()}
    reservations = {
        name: absolute_pool_budget(policy, lane["reservation"]) for name, lane in lanes.items()
    }
    direct = {
        name: amount * factors[name] if name in eligible else Fraction(0)
        for name, amount in reservations.items()
    }
    caps = {
        name: absolute_pool_budget(policy, lane["maximum"]) * factors[name]
        for name, lane in lanes.items()
    }
    budgets = dict(direct)
    sources = {
        name: amount * (1 - factors[name])
        for name, amount in reservations.items()
        if lanes[name]["unused_rewards"] == "rebalance"
    }
    weights = {
        name: unit_decimal(lane["reservation"]) * factors[name]
        for name, lane in lanes.items()
        if name in eligible and lane["receive_rebalance"] and factors[name] > 0
    }
    # Each saturated receiver is removed. An uncapped round consumes all reachable
    # sources, so at most N+1 rounds are needed. Proposals are simultaneous, making
    # outcomes independent of source/recipient iteration order.
    for _ in range(len(lanes) + 1):
        receivers = {
            name: weight
            for name, weight in weights.items()
            if weight > 0 and budgets[name] < caps[name]
        }
        proposals: dict[tuple[str, str], Fraction] = {}
        for source, amount in sources.items():
            denominator = sum(receivers.values(), Fraction(0))
            if amount > 0 and denominator > 0:
                proposals.update(
                    {
                        (source, name): amount * weight / denominator
                        for name, weight in receivers.items()
                    }
                )
        if not proposals:
            break
        accepted = Fraction(0)
        for receiver in receivers:
            offered = sum(
                (amount for (_, name), amount in proposals.items() if name == receiver), Fraction(0)
            )
            if offered == 0:
                continue
            ratio = min(Fraction(1), (caps[receiver] - budgets[receiver]) / offered)
            for (source, name), amount in proposals.items():
                if name == receiver:
                    taken = amount * ratio
                    sources[source] -= taken
                    budgets[receiver] += taken
                    accepted += taken
        if accepted == 0:
            break
    payouts = {name: amount * modifiers.get(name, Fraction(1)) for name, amount in budgets.items()}
    return {
        "direct": direct,
        "received": {name: budgets[name] - direct[name] for name in lanes},
        "budgets": budgets,
        "payouts": payouts,
        "burn": Fraction(1) - sum(payouts.values(), Fraction(0)),
    }
