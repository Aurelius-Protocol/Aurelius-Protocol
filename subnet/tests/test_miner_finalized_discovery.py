"""Public metagraph admission is independent of transaction authorization."""

import hashlib
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from subnet.bittensor_v11 import FinalizedChainSnapshot
from subnet.miner import axon_serve, finalized_discovery as subject
from subnet.shared.canonicalization import canonical_bytes

pytestmark = pytest.mark.shared

GENESIS = "0x" + "11" * 32
BLOCK = "0x" + "22" * 32
PARENT = "0x" + "33" * 32
EARLIER = "0x" + "77" * 32
HEIGHT = 5000
NOW = 1400
CODE = b"runtime code"
METADATA = b"meta reviewed metadata"
BUNDLE = "44" * 32


class Provider:
    def __init__(self, *, parent_spec=499, finalized_height=HEIGHT, genesis=GENESIS):
        self.hashes = {HEIGHT: BLOCK, HEIGHT - 1: PARENT, HEIGHT - 2: EARLIER}
        self.parent_spec = parent_spec
        self.finalized_height = finalized_height
        self.genesis = genesis

    def snapshot(self):
        return FinalizedChainSnapshot(
            self.hashes.get(self.finalized_height, BLOCK),
            self.finalized_height,
            self.genesis,
            "Bittensor",
            499,
            2,
        )

    def call(self, method, args):
        if method == "chain_getHeader":
            height = next(height for height, block in self.hashes.items() if block == args[0])
            return {"parentHash": self.hashes[height - 1], "number": hex(height)}
        if method == "chain_getBlockHash":
            return self.hashes[args[0]]
        if method == "state_getRuntimeVersion":
            return {
                "specVersion": self.parent_spec if args == [PARENT] else 499,
                "transactionVersion": 2,
            }
        if method == "state_getStorageHash":
            return "0x" + hashlib.blake2b(CODE, digest_size=32).hexdigest()
        if method == "state_getStorage":
            return "0x" + CODE.hex()
        if method == "state_getMetadata":
            return "0x" + METADATA.hex()
        raise AssertionError(method)


@pytest.fixture
def catalog(monkeypatch, tmp_path):
    key = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    public = key.public_key().public_bytes_raw()
    key_id = hashlib.sha256(public).hexdigest()
    root = {
        "schema_version": 1,
        "version": 1,
        "expires_at": NOW + 60,
        "threshold": 1,
        "keys": {key_id: public.hex()},
    }
    grant = {
        "spec_version": 499,
        "transaction_version": 2,
        "code_sha256": hashlib.sha256(CODE).hexdigest(),
        "metadata_sha256": hashlib.sha256(METADATA).hexdigest(),
        "activation_block": HEIGHT - 2,
        "execution_from": HEIGHT - 1,
        "execution_through": (1 << 64) - 1,
        "capabilities": {"discovery": subject.PROFILE},
        "dependencies_sha256": BUNDLE,
        "evidence_sha256": "55" * 32,
        "semantics_sha256": "66" * 32,
    }
    body = {
        "schema_version": 1,
        "sequence": 1,
        "channel": subject.CHANNEL,
        "genesis_hash": GENESIS,
        "issued_at": NOW - 1,
        "expires_at": NOW + 60,
        "minimum_agent": 1,
        "admissions": [grant],
        "revocations": [],
    }
    config = {
        "root": root,
        "catalog_url": "https://catalog.example/catalog.json",
        "corroborating_rpc": "wss://archive.example:443",
    }

    def sign(candidate):
        preimage = subject.DOMAIN + subject._digest(candidate).encode("ascii")
        return canonical_bytes(
            {"body": candidate, "signatures": {key_id: key.sign(preimage).hex()}}
        )

    monkeypatch.setattr(subject.time, "time", lambda: NOW)
    monkeypatch.setattr(subject, "installed_bundle_sha256", lambda: BUNDLE)
    monkeypatch.setattr(subject, "_catalog_bytes", lambda _url: sign(body))

    def client(provider):
        return subject.FinalizedDiscovery(
            config,
            secondary=provider,
            state_path=tmp_path / "catalog.sqlite3",
            primary_endpoint="wss://finney.example:443",
        )

    return client, body, grant, sign


def test_read_admission_requires_exact_identity_and_durable_catalog_order(catalog):
    client, body, grant, _ = catalog
    primary = Provider()

    def admit():
        client(Provider()).admit(
            primary, primary.snapshot(), expected_chain="Bittensor", expected_genesis=GENESIS
        )

    admit()
    body["sequence"] += 1
    body["revocations"] = [subject._digest(grant)]
    with pytest.raises(subject.DiscoveryUnavailable, match="not_admitted"):
        admit()
    body["revocations"] = []
    with pytest.raises(subject.DiscoveryUnavailable, match="rollback"):
        admit()
    body["sequence"] = 1
    with pytest.raises(subject.DiscoveryUnavailable, match="rollback"):
        admit()


@pytest.mark.parametrize(
    "fault", ["wrong_profile", "wrong_bundle", "bad_signature", "expired", "parent", "finality"]
)
def test_read_admission_refuses_invalid_evidence(catalog, monkeypatch, fault):
    client, body, grant, sign = catalog
    primary = Provider()
    secondary = Provider()
    if fault == "wrong_profile":
        grant["capabilities"] = {"discovery": "unreviewed-v1"}
    if fault == "wrong_bundle":
        grant["dependencies_sha256"] = "bb" * 32
    if fault == "expired":
        body["expires_at"] = NOW
    if fault == "parent":
        secondary.parent_spec = 498
    if fault == "finality":
        secondary.finalized_height = HEIGHT - subject.MAX_RPC_HEAD_LAG - 1
    if fault == "bad_signature":
        original = sign(body)
        monkeypatch.setattr(
            subject,
            "_catalog_bytes",
            lambda _url: original.replace(b'"sequence":1', b'"sequence":2'),
        )
    with pytest.raises(subject.DiscoveryUnavailable):
        client(secondary).admit(
            primary, primary.snapshot(), expected_chain="Bittensor", expected_genesis=GENESIS
        )


def test_read_admission_takes_a_catalog_above_the_old_bound_and_refuses_one_past_the_new(
    catalog, monkeypatch
):
    """A miner verifies the fetched catalog on every permit refresh and keeps no copy of it, so the
    catalog's bounds are the bounds it serves under: past 1,024 entries and still serving, refused
    one entry past 4,096 and one byte past 4 MiB."""
    client, body, grant, sign = catalog
    primary = Provider()
    other_bundle = dict(grant, dependencies_sha256="bb" * 32)  # never this miner's grant

    def serve(entries):
        body["admissions"] = entries
        body["sequence"] += 1
        raw = sign(body)
        monkeypatch.setattr(subject, "_catalog_bytes", lambda _url: raw)
        return raw

    def admit():
        client(Provider()).admit(
            primary, primary.snapshot(), expected_chain="Bittensor", expected_genesis=GENESIS
        )

    raw = serve([grant, *([other_bundle] * 1024)])
    assert len(raw) <= 1_048_576, "1,025 entries are inside the old envelope"
    admit()
    serve([grant, *([other_bundle] * 4095)])
    admit()
    serve([grant, *([other_bundle] * 4096)])
    with pytest.raises(subject.DiscoveryUnavailable, match="catalog_admissions"):
        admit()
    serve([grant])
    padded = sign(body)
    monkeypatch.setattr(
        subject,
        "_catalog_bytes",
        lambda _url: padded + b" " * (subject.MAX_CATALOG_BYTES - len(padded) + 1),
    )
    with pytest.raises(subject.DiscoveryUnavailable, match="catalog_size"):
        admit()


def test_read_admission_uses_latest_shared_height_without_crossing_the_primary_runtime(catalog):
    client, _, _, _ = catalog
    primary = Provider()
    secondary = Provider(finalized_height=HEIGHT - 1)
    discovery = client(secondary)

    def admit():
        return discovery.admit(
            primary, primary.snapshot(), expected_chain="Bittensor", expected_genesis=GENESIS
        )

    assert admit() == secondary.snapshot()
    call = primary.call

    def upgraded_tip(method, args):
        if method == "state_getRuntimeVersion" and args == [BLOCK]:
            return {"specVersion": 500, "transactionVersion": 2}
        return call(method, args)

    primary.call = upgraded_tip
    with pytest.raises(subject.DiscoveryUnavailable, match="runtime_disagreement"):
        admit()


@pytest.mark.parametrize("read_required,missing", [(False, False), (True, False), (True, True)])
def test_read_only_restart_reaches_listener_without_publication(
    monkeypatch, tmp_path, read_required, missing
):
    class Started(Exception):
        pass

    wallet = SimpleNamespace(
        hotkey=SimpleNamespace(ss58_address="hotkey"),
        coldkeypub=SimpleNamespace(ss58_address="coldkey"),
    )

    def admit(_rpc, snapshot, **_kw):
        events.append("admitted")
        return snapshot

    discovery = SimpleNamespace(
        admit=admit,
        close=lambda: None,
    )
    rpc = Provider()
    rpc.close = lambda: None
    events = []
    expected = axon_serve._existing_axon_identity(wallet, "198.51.100.37", 8091)
    permit = SimpleNamespace(hotkey="validator", validator_permit=True)
    metagraph = SimpleNamespace(netuid=37, block=HEIGHT, validators=[permit], neurons=[permit])
    sdk = SimpleNamespace(subnets=SimpleNamespace(metagraph=lambda *a, **kw: metagraph))
    for key, value in {
        "SUBSTRATE_URL": "wss://finney.example:443",
        "AURELIUS_AXON_PUBLISH_STATE_DIR": str(tmp_path),
        "AURELIUS_AXON_EXPECTED_CHAIN_NAME": "Bittensor",
        "AURELIUS_AXON_EXPECTED_GENESIS_HASH": GENESIS,
        "AURELIUS_RUNTIME_SPEC_PIN": "498",
        "AURELIUS_RUNTIME_TRANSACTION_VERSION_PIN": "2",
        "AURELIUS_AXON_EXTERNAL_IP": "198.51.100.37",
        "AURELIUS_AXON_EXTERNAL_PORT": "8091",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(axon_serve, "validate_miner_startup_posture", lambda: None)
    monkeypatch.setattr(axon_serve, "require_bittensor_v11", lambda: None)
    monkeypatch.setattr(axon_serve, "load_bittensor_wallet", lambda *a: wallet)
    monkeypatch.setattr(axon_serve, "minter_from_bittensor_wallet", lambda *a: None)
    monkeypatch.setattr(
        axon_serve, "ServingConfig", lambda: SimpleNamespace(start=lambda: None, close=lambda: None)
    )
    monkeypatch.setattr(
        axon_serve, "durable_btauth_nonce_store", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(axon_serve, "open_subtensor", lambda *a: sdk)
    monkeypatch.setattr(axon_serve, "FinalizedRpc", lambda *a: rpc)
    monkeypatch.setattr(axon_serve.FinalizedDiscovery, "configured", lambda **kw: discovery)
    monkeypatch.setattr(
        axon_serve.AxonEndpointPolicy,
        "build",
        lambda **kw: SimpleNamespace(require=lambda ip: ip),
    )
    monkeypatch.setattr(axon_serve, "_require_sdk_block_info", lambda *a, **kw: None)
    monkeypatch.setattr(axon_serve, "_published_axon", lambda *a: expected)
    monkeypatch.setattr(
        axon_serve, "_guarded_external_publish", lambda *a, **kw: pytest.fail("publication called")
    )

    if read_required:
        monkeypatch.setenv("AURELIUS_AXON_PUBLICATION_MODE", "read-only")
        monkeypatch.setenv("AURELIUS_RUNTIME_SPEC_PIN", "499")
    if missing:
        monkeypatch.setattr(axon_serve.FinalizedDiscovery, "configured", lambda **kw: None)
        with pytest.raises(axon_serve.AxonPublishError, match="requires finalized discovery"):
            axon_serve.serve_axon_forever(netuid=37)
        assert not events and not list(tmp_path.iterdir())
        return

    def listener(*args, **kwargs):
        assert events == ["admitted"]
        raise Started()

    monkeypatch.setattr(axon_serve, "make_server", listener)
    with pytest.raises(Started):
        axon_serve.serve_axon_forever(netuid=37)
    assert list(tmp_path.iterdir()) == []


def test_unresolved_publication_fences_read_only_restart(tmp_path):
    (tmp_path / "submission-claim-1.json").write_text("{}")
    with pytest.raises(axon_serve.AxonPublishError, match="pending Axon publication"):
        axon_serve._require_readable_publication(
            tmp_path, {}, chain="Bittensor", genesis=GENESIS, netuid=37
        )


@pytest.mark.parametrize("read_required", [False, True])
def test_read_admission_refreshes_permits_only_for_the_unchanged_axon(monkeypatch, read_required):
    permit = SimpleNamespace(hotkey="new-validator", validator_permit=True)
    graph = SimpleNamespace(netuid=37, block=HEIGHT, validators=[permit], neurons=[permit])
    subtensor = SimpleNamespace(subnets=SimpleNamespace(metagraph=lambda *a, **kw: graph))
    registered = axon_serve.RegisteredSet()
    registered.install_finalized(frozenset({"old-validator"}), HEIGHT - 1, PARENT)
    primary = Provider()
    configured = {"hotkey_ss58": "miner", "port": 8091}
    on_chain = {"hotkey_ss58": "miner", "port": 8092}
    monkeypatch.setattr(axon_serve, "_require_sdk_block_info", lambda *a, **kw: None)
    monkeypatch.setattr(axon_serve, "_published_axon", lambda *a: on_chain)
    admission = SimpleNamespace(admit=lambda _rpc, snapshot, **kw: snapshot)

    def refresh():
        return axon_serve._refresh_finalized_permits(
            registered,
            subtensor,
            primary,
            37,
            endpoint="wss://finney.example:443",
            expected_chain="Bittensor",
            expected_genesis=GENESIS,
            runtime_pin=499 if read_required else 498,
            transaction_pin=2,
            require_read_admission=read_required,
            discovery=admission,
            expected_axon=configured,
        )

    with pytest.raises(axon_serve.AxonPublishError, match="exact previously published Axon"):
        refresh()
    assert registered.hotkeys == frozenset({"old-validator"})
    on_chain["port"] = configured["port"]
    assert refresh().runtime_spec_version == 499
    assert registered.hotkeys == frozenset({"new-validator"})
