"""Read-only finalized metagraph admission for an already-published Axon."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from subnet.bittensor_v11 import FinalizedChainSnapshot, FinalizedRpc
from subnet.shared.canonicalization import canonical_bytes, parse_canonical_json

PROFILE = "metagraph-v11-v1"
CHANNEL = "stable-mainnet"
# The catalog's bounds, the same two every reader holds: 4,096 admissions in 4 MiB. The list only
# grows, and reached 1,024 admissions on 2026-12-16; a reader bound to the earlier 1,024 entries
# refuses every catalog after that, on every permit refresh.
MAX_CATALOG_BYTES = 4_194_304
MAX_VALIDITY_SECONDS = 604_800
MAX_RPC_HEAD_LAG = 64
_U64_MAX = (1 << 64) - 1
CODE_KEY = "0x3a636f6465"
DOMAIN = b"aurelius/runtime-maintenance/v1\nmanifest\n"
_ROOT_FIELDS = {"schema_version", "version", "expires_at", "threshold", "keys"}
_MANIFEST_FIELDS = {
    "schema_version",
    "sequence",
    "channel",
    "genesis_hash",
    "issued_at",
    "expires_at",
    "minimum_agent",
    "admissions",
    "revocations",
}
_ADMISSION_FIELDS = {
    "spec_version",
    "transaction_version",
    "metadata_sha256",
    "code_sha256",
    "activation_block",
    "execution_from",
    "execution_through",
    "capabilities",
    "evidence_sha256",
    "semantics_sha256",
    "dependencies_sha256",
}


class DiscoveryUnavailable(ValueError):
    """The current chain identity cannot authorize a public metagraph read."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise DiscoveryUnavailable(reason)


def _integer(value, lower, upper=(1 << 63) - 1) -> bool:
    return type(value) is int and lower <= value <= upper


def _hex(value, digits=64, prefix="") -> bool:
    return type(value) is str and re.fullmatch(prefix + f"[0-9a-f]{{{digits}}}", value) is not None


def _digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def installed_bundle_sha256() -> str:
    """Bind a grant to the installed read code and SDK, independently of local settings."""
    package = Path(__file__).resolve().parents[1]
    files = (
        "miner/finalized_discovery.py",
        "miner/axon_serve.py",
        "bittensor_v11.py",
        "shared/canonicalization.py",
    )
    return _digest(
        {
            "profile": PROFILE,
            "files": {
                name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in files
            },
            "versions": {
                name: version(name)
                for name in ("bittensor", "bittensor-core", "cryptography", "websocket-client")
            },
        }
    )


def _root(root, now: int) -> dict:
    _require(type(root) is dict and set(root) == _ROOT_FIELDS, "discovery_root_shape")
    _require(
        _integer(root["schema_version"], 1, 1)
        and _integer(root["version"], 1)
        and _integer(root["expires_at"], now + 1),
        "discovery_root_identity",
    )
    keys = root["keys"]
    _require(
        type(keys) is dict
        and 1 <= len(keys) <= 16
        and _integer(root["threshold"], 1, len(keys))
        and all(
            _hex(key_id) and _hex(key) and hashlib.sha256(bytes.fromhex(key)).hexdigest() == key_id
            for key_id, key in keys.items()
        ),
        "discovery_root_keys",
    )
    return root


def _verify_catalog(raw: bytes, root, *, genesis: str, now: int) -> dict:
    _require(0 < len(raw) <= MAX_CATALOG_BYTES, "discovery_catalog_size")
    _root(root, now)
    document = parse_canonical_json(raw.decode())
    _require(
        type(document) is dict and set(document) == {"body", "signatures"},
        "discovery_catalog_envelope",
    )
    body, signatures = document["body"], document["signatures"]
    _require(type(body) is dict and set(body) == _MANIFEST_FIELDS, "discovery_catalog_shape")
    _require(
        type(signatures) is dict
        and 1 <= len(signatures) <= 32
        and all(_hex(key_id) and _hex(signature, 128) for key_id, signature in signatures.items()),
        "discovery_catalog_signatures",
    )
    preimage = DOMAIN + _digest(body).encode("ascii")
    valid = 0
    for key_id, signature in signatures.items():
        if key_id in root["keys"]:
            try:
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(root["keys"][key_id])).verify(
                    bytes.fromhex(signature), preimage
                )
                valid += 1
            except InvalidSignature:
                continue
    _require(valid >= root["threshold"], "discovery_catalog_signature_threshold")
    _require(
        _integer(body["schema_version"], 1, 1)
        and _integer(body["minimum_agent"], 1, 1)
        and _integer(body["sequence"], 1)
        and body["genesis_hash"] == genesis
        and body["channel"] == CHANNEL
        and _integer(body["issued_at"], 0, now)
        and _integer(body["expires_at"], now + 1, body["issued_at"] + MAX_VALIDITY_SECONDS),
        "discovery_catalog_identity",
    )
    admissions, revoked = body["admissions"], body["revocations"]
    _require(
        type(admissions) is list
        and 1 <= len(admissions) <= 4096
        and all(type(item) is dict and set(item) == _ADMISSION_FIELDS for item in admissions)
        and type(revoked) is list
        and len(revoked) <= 4096
        and all(_hex(item) for item in revoked),
        "discovery_catalog_admissions",
    )
    return body


def _grant(body, identity, *, height: int, bundle: str) -> None:
    revoked = set(body["revocations"])
    candidates = []
    for item in body["admissions"]:
        capabilities = item.get("capabilities")
        start, end = item.get("execution_from"), item.get("execution_through")
        if (
            type(capabilities) is dict
            and capabilities.get("discovery") == PROFILE
            and item.get("dependencies_sha256") == bundle
            and _integer(item.get("spec_version"), 1)
            and _integer(item.get("transaction_version"), 1)
            and _integer(start, 1, height)
            and _integer(end, height, _U64_MAX)
            and _integer(item.get("activation_block"), 0, start - 1)
            and item["activation_block"] + 1 == start
            and _hex(item["evidence_sha256"])
            and _hex(item["semantics_sha256"])
            and all(item.get(field) == value for field, value in identity.items())
            and _digest(item) not in revoked
        ):
            candidates.append(item)
    _require(len(candidates) == 1, "discovery_runtime_not_admitted")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise DiscoveryUnavailable("discovery_catalog_redirect")


def _catalog_bytes(url: str) -> bytes:
    with build_opener(_NoRedirect()).open(url, timeout=5) as response:
        return response.read(MAX_CATALOG_BYTES + 1)


def _remember_sequence(path: Path, sequence: int, digest: str) -> None:
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        _require(
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_nlink == 1,
            "discovery_state_file",
        )
        with closing(sqlite3.connect(path, timeout=3)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS recent_catalog "
                "(slot INTEGER PRIMARY KEY CHECK(slot = 1), sequence INTEGER, digest TEXT)"
            )
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT sequence, digest FROM recent_catalog WHERE slot=1"
            ).fetchone()
            _require(
                previous is None or sequence > previous[0] or previous == (sequence, digest),
                "discovery_catalog_rollback",
            )
            if previous != (sequence, digest):
                db.execute(
                    "INSERT INTO recent_catalog VALUES (1, ?, ?) ON CONFLICT(slot) "
                    "DO UPDATE SET sequence=excluded.sequence, digest=excluded.digest",
                    (sequence, digest),
                )
    finally:
        os.close(fd)


class FinalizedDiscovery:
    def __init__(self, config, *, secondary, state_path: Path, primary_endpoint: str):
        _require(
            type(config) is dict and set(config) == {"root", "catalog_url", "corroborating_rpc"},
            "discovery_config_shape",
        )
        catalog = urlsplit(config["catalog_url"])
        primary = urlsplit(primary_endpoint)
        witness = urlsplit(config["corroborating_rpc"])
        catalog_host = catalog.hostname or ""
        catalog_transport = catalog.scheme == "https" or (
            catalog.scheme == "http" and catalog_host.endswith(".svc.cluster.local")
        )
        _require(
            catalog_transport
            and bool(catalog_host)
            and catalog.username is None
            and not catalog.query
            and not catalog.fragment
            and primary.scheme == witness.scheme == "wss"
            and bool(primary.hostname)
            and bool(witness.hostname)
            and primary.hostname != witness.hostname,
            "discovery_endpoints",
        )
        _root(config["root"], int(time.time()))
        self.root = config["root"]
        self.catalog_url = config["catalog_url"]
        self.secondary = secondary
        self.state_path = state_path
        self.bundle = installed_bundle_sha256()
        self._digests = {}

    @classmethod
    def configured(cls, *, primary_endpoint: str, state_directory: Path):
        location = os.environ.get("AURELIUS_AXON_DISCOVERY_CONFIG")
        if not location:
            return None
        with Path(location).open("rb") as stream:
            raw = stream.read(16385)
        _require(0 < len(raw) <= 16384, "discovery_config_size")
        config = parse_canonical_json(raw.decode())
        _require(
            type(config) is dict
            and type(config.get("corroborating_rpc")) is str
            and type(config.get("catalog_url")) is str,
            "discovery_config_shape",
        )
        return cls(
            config,
            secondary=FinalizedRpc(config["corroborating_rpc"], timeout=5),
            state_path=state_directory / "discovery-catalog.sqlite3",
            primary_endpoint=primary_endpoint,
        )

    def close(self) -> None:
        self.secondary.close()

    def _identity(self, rpc, at: str) -> dict:
        runtime = rpc.call("state_getRuntimeVersion", [at])
        code_hash = rpc.call("state_getStorageHash", [CODE_KEY, at])
        _require(
            type(runtime) is dict
            and _integer(runtime.get("specVersion"), 1, (1 << 32) - 1)
            and _integer(runtime.get("transactionVersion"), 1, (1 << 32) - 1)
            and _hex(code_hash, prefix="0x"),
            "discovery_identity",
        )
        key = (rpc, code_hash)
        if key not in self._digests:
            code = bytes.fromhex(rpc.call("state_getStorage", [CODE_KEY, at])[2:])
            metadata = bytes.fromhex(rpc.call("state_getMetadata", [at])[2:])
            _require(
                metadata.startswith(b"meta")
                and "0x" + hashlib.blake2b(code, digest_size=32).hexdigest() == code_hash,
                "discovery_code_binding",
            )
            if len(self._digests) >= 16:
                self._digests.clear()
            self._digests[key] = {
                "code_sha256": hashlib.sha256(code).hexdigest(),
                "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
            }
        return {
            "spec_version": runtime["specVersion"],
            "transaction_version": runtime["transactionVersion"],
            **self._digests[key],
        }

    def admit(
        self, primary, snapshot, *, expected_chain: str, expected_genesis: str
    ) -> FinalizedChainSnapshot:
        try:
            return self._admit(primary, snapshot, expected_chain, expected_genesis)
        except DiscoveryUnavailable:
            raise
        except Exception:
            raise DiscoveryUnavailable("discovery_evidence_unavailable") from None

    def _admit(self, primary, snapshot, expected_chain, expected_genesis):
        now = int(time.time())
        body = _verify_catalog(
            _catalog_bytes(self.catalog_url), self.root, genesis=expected_genesis, now=now
        )
        _remember_sequence(self.state_path, body["sequence"], _digest(body))
        other = self.secondary.snapshot()
        for head in (snapshot, other):
            _require(
                head.genesis_hash == expected_genesis
                and head.chain == expected_chain
                and _hex(head.head_hash, prefix="0x")
                and _integer(head.block_number, 1, _U64_MAX),
                "discovery_chain_identity",
            )
        _require(
            abs(snapshot.block_number - other.block_number) <= MAX_RPC_HEAD_LAG,
            "discovery_finality",
        )
        _require(
            snapshot.block_number != other.block_number or snapshot.head_hash == other.head_hash,
            "discovery_finality",
        )
        common = min((snapshot, other), key=lambda head: head.block_number)
        first = None
        for rpc in (primary, self.secondary):
            block = common.head_hash
            header = rpc.call("chain_getHeader", [block])
            parent = header["parentHash"]
            _require(
                int(header["number"], 16) == common.block_number
                and rpc.call("chain_getBlockHash", [common.block_number]) == block
                and _hex(parent, prefix="0x")
                and rpc.call("chain_getBlockHash", [common.block_number - 1]) == parent,
                "discovery_block_not_canonical",
            )
            observed = self._identity(rpc, block)
            _require(
                observed == self._identity(rpc, parent)
                and observed["spec_version"] == common.runtime_spec_version
                and observed["transaction_version"] == common.transaction_version
                and (first is None or observed == first),
                "discovery_runtime_disagreement",
            )
            first = observed
        if common is not snapshot:
            # A slower witness must not let the primary cross into a different runtime.
            _require(
                self._identity(primary, snapshot.head_hash) == first,
                "discovery_runtime_disagreement",
            )
        _grant(body, first, height=common.block_number, bundle=self.bundle)
        return common
