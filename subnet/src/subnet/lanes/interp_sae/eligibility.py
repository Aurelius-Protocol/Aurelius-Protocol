"""Versioned local estimates for signed SAE lane selections."""

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from pathlib import Path

from subnet.shared.lane_instances import QWEN_PROFILE_ID, QWEN_TEMPLATE_ID

from .managed import check_managed_bundle, require_qwen


def _qwen_bundle(bundle, policy):
    return check_managed_bundle(bundle, require_qwen(policy))


def _measure_qwen(bundle, profile, *, assets_dir, download):
    try:
        from .qwen_preflight import measure
    except ImportError as exc:
        raise ValueError("install the subnet[sae-preflight] extra to run Qwen eligibility") from exc

    return measure(bundle, profile, assets_dir=assets_dir, download=download)


@dataclass(frozen=True)
class Preflight:
    profile_path: Path
    check_bundle: Callable
    measure: Callable


_PREFLIGHTS = {
    (QWEN_TEMPLATE_ID, QWEN_PROFILE_ID): Preflight(
        Path(__file__).with_name("qwen_preflight_v1.json"), _qwen_bundle, _measure_qwen
    ),
}


def no_profile(**selection):
    return {
        "scope": "public_sample_estimate",
        "status": "unavailable",
        **selection,
        "error": "no public eligibility preflight profile for this selection",
    }


def gate_result(value, cutoff):
    if not math.isfinite(value):
        raise ValueError("preflight produced a non-finite metric")
    margins = {}
    if "minimum" in cutoff:
        margins["above_minimum"] = value - cutoff["minimum"]
    if "maximum" in cutoff:
        margins["below_maximum"] = cutoff["maximum"] - value
    return {
        "value": value,
        "cutoff": cutoff,
        "margin": margins,
        "meets_public_cutoff": all(margin >= 0 for margin in margins.values()),
    }


def check_eligibility(bundle, policy, *, assets_dir, download):
    selection = {
        "lane_id": policy["lane_id"],
        "scoring_profile_id": policy["scoring_profile_id"],
        "lane_policy_revision": policy["revision"],
    }
    preflight = _PREFLIGHTS.get((policy["template_id"], policy["scoring_profile_id"]))
    if preflight is None:
        return no_profile(**selection)
    profile = json.loads(preflight.profile_path.read_bytes())
    if profile["lane_policy_revision"] != policy["revision"]:
        return no_profile(**selection)
    checks = preflight.check_bundle(bundle, policy)
    if not checks["compatible"]:
        return checks

    observation = preflight.measure(bundle, profile, assets_dir=assets_dir, download=download)
    gates = {
        metric: gate_result(observation[metric], cutoff)
        for metric, cutoff in profile["cutoffs"].items()
    }
    return {
        "scope": "public_sample_estimate",
        "status": "measured",
        "calibration_status": "uncalibrated",
        "preflight_profile_id": profile["id"],
        **selection,
        "sample": {
            "version": profile["sample"]["version"],
            "token_count": observation["token_count"],
            "intervened_token_count": observation["intervened_token_count"],
        },
        "metrics": gates,
        "all_public_cutoffs_met": all(gate["meets_public_cutoff"] for gate in gates.values()),
        "paid_eligibility_authority": "sealed_evaluator",
    }
