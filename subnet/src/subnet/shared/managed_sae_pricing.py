"""Installed SAE instance identity and operator-funded price authority (ADR-0522)."""

import hashlib
import re

from subnet.shared.canonicalization import canonical_bytes

COST_MODEL_VERSION = 3
COST_CLASS = "gpu_sae_fullbench"
WORK_TOKENS = 10
TARIFF_VERSION = "managed-sae-full-10wt-v1"
PRICING_AUTHORITY = "operator-funded-adr0522"
_TASK = re.compile(r"managed_sae_[0-9a-f]{32}\Z")


def managed_task(task):
    return type(task) is str and _TASK.fullmatch(task) is not None


def priced_tuple(task, cost_class, version):
    return (
        managed_task(task)
        and cost_class == COST_CLASS
        and type(version) is int
        and version == COST_MODEL_VERSION
    )


def authority_document():
    return {
        "schema_version": 1,
        "authority": PRICING_AUTHORITY,
        "tariff_version": TARIFF_VERSION,
        "task_namespace": "managed_sae_<instance_uuid_hex>",
        "cost_class": COST_CLASS,
        "cost_model_version": COST_MODEL_VERSION,
        "work_tokens": WORK_TOKENS,
        "operator_funded": ["challenger_full_suite", "incumbent_comparison", "external_judge"],
    }


def authority_sha256():
    return hashlib.sha256(
        b"aurelius/managed-sae-pricing/v1\n" + canonical_bytes(authority_document())
    ).hexdigest()
