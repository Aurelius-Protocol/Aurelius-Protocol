"""Use the reviewed deposit-hotkey transaction layouts and signed Central responses with no chain writes."""

from copy import deepcopy
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from subnet.miner import gamma_funding, gamma_hotkey_funding as gamma
from subnet.miner.prepared_extrinsic import BITTENSOR_V11_SIGNED_EXTENSIONS
from subnet.miner.read_client import ReadUnavailable
from subnet.miner.serve import WorkIdMinter
from subnet.shared.signing import keypair_from_seed, sign, verify
from subnet.shared.ss58 import ss58_decode, ss58_encode

pytestmark = pytest.mark.miner
DEPOSIT_PAIR = keypair_from_seed(b"d" * 32)
MINER_PAIR = keypair_from_seed(b"m" * 32)
DEPOSIT = ss58_encode(DEPOSIT_PAIR[0])
MINER = ss58_encode(MINER_PAIR[0])
OWNER = ss58_encode(bytes([1]) * 32)
SERVICE = ss58_encode(bytes([2]) * 32)
BASE = "https://central.example"
HASH = "0x" + "ab" * 32
BLOCK = "0x" + "bc" * 32
ATOMS = 2_000_000_000


def signed(key, domain, body):
    return {"body": body, "signature_hex": key.sign(gamma.message(domain, body)).hex()}


def unsigned_call(service, atoms, spec):
    call = gamma.spend_call(service, atoms)
    extra = bytes.fromhex("45021c0000")
    additional = (
        spec.to_bytes(4, "little")
        + bytes.fromhex("02000000")
        + bytes.fromhex(gamma.GENESIS_HASH[2:])
        + bytes.fromhex(HASH[2:])
        + b"\x00"
    )
    return {
        "call_data": "0x" + call.hex(),
        "address": DEPOSIT,
        "public_key": "0x" + DEPOSIT_PAIR[0].hex(),
        "crypto_type": 1,
        "era": {"period": 64, "current": 100},
        "nonce": 7,
        "tip": 0,
        "tip_asset_id": None,
        "genesis_hash": gamma.GENESIS_HASH,
        "era_block_hash": HASH,
        "spec_version": spec,
        "transaction_version": 2,
        "metadata_hash": None,
        "payload": "0x" + (call + extra + additional).hex(),
        "included_in_extrinsic": "0x" + extra.hex(),
        "included_in_signed_data": "0x" + additional.hex(),
        "payload_json": {
            "address": DEPOSIT,
            "blockHash": HASH,
            "genesisHash": gamma.GENESIS_HASH,
            "method": "0x" + call.hex(),
            "nonce": "0x00000007",
            "specVersion": f"0x{spec:08x}",
            "tip": "0x" + "00" * 16,
            "transactionVersion": "0x00000002",
            "era": "0x4502",
            "version": 4,
            "signedExtensions": list(BITTENSOR_V11_SIGNED_EXTENSIONS),
            "mode": 0,
            "metadataHash": None,
        },
    }


class Purchase:
    def __init__(self, journal, spec):
        self.journal = journal
        self.config_signer = Ed25519PrivateKey.from_private_bytes(b"c" * 32)
        self.quote_signer = Ed25519PrivateKey.from_private_bytes(b"q" * 32)
        self.config_key = self.config_signer.public_key().public_bytes_raw().hex()
        self.minter = WorkIdMinter(hotkey_ss58=MINER, signer=lambda data: sign(data, MINER_PAIR))
        self.policy = {
            "genesis_hash": gamma.GENESIS_HASH,
            "netuid": 37,
            "spec_version": spec,
            "transaction_version": 2,
            "service_hotkey": SERVICE,
            "quote_pubkey": self.quote_signer.public_key().public_bytes_raw().hex(),
            "valid_from_block": 1,
            "valid_until_block": 300,
            "packs": {"entry": {"gamma_atoms": ATOMS, "work_tokens": 10}},
        }
        self.bt = SimpleNamespace(calls=SimpleNamespace(SubtensorModule=self))
        self.point = SimpleNamespace(
            runtime_spec_version=spec,
            transaction_version=2,
            block_number=100,
            genesis_hash=gamma.GENESIS_HASH,
        )
        self.signed_messages = []
        self.broadcasts = []
        self.quote = None
        self.binding = None
        self.receipt = None
        self.bind_available = True
        self.service_registered = True
        self.deposit_owner = OWNER
        self.broadcast_timeout = False
        self.quote_override = {}
        self.unsigned_service = SERVICE
        self.requests = []

    def snapshot(self):
        return self.point

    def at(self, head):
        assert head == self.point.block_number
        return self

    def query(self, item, args):
        responses = {
            ("Services", 37, SERVICE): {"url": "https://service.example"}
            if self.service_registered
            else None,
            ("Owner", MINER): OWNER,
            ("Uids", 37, MINER): 204,
        }
        return responses[(item[1], *args)]

    def read(self, name, *, netuid, hotkey_ss58):
        assert (name, netuid, hotkey_ss58) == ("gamma_deposit", 37, DEPOSIT)
        return {
            "hotkey": DEPOSIT,
            "netuid": netuid,
            "coldkey": self.deposit_owner,
            "spendable_gamma": "9",
        }

    def spend_gamma(self, *, service, netuid, amount):
        assert (service, netuid, amount) == (SERVICE, 37, ATOMS)
        return object()

    def prepare_call(self, call, *, address, crypto_type, period, tip):
        assert (address, crypto_type, period, tip) == (DEPOSIT, 1, 64, 0)
        return SimpleNamespace(
            to_dict=lambda: unsigned_call(
                self.unsigned_service, ATOMS, self.point.runtime_spec_version
            )
        )

    def load_wallet(self, bt, *, name, hotkey, path):
        assert (bt, name, hotkey, path) == (self.bt, "wallet", "deposit", "/wallets")
        return SimpleNamespace(
            coldkeypub=SimpleNamespace(ss58_address=OWNER),
            hotkey=SimpleNamespace(ss58_address=DEPOSIT, sign=self.sign_deposit),
        )

    def sign_deposit(self, data):
        self.signed_messages.append(data)
        return sign(data, DEPOSIT_PAIR)

    def fetch(self, url, body=None):
        path = url.removeprefix(BASE + gamma.ROUTE)
        self.requests.append(path)
        if path == "/policy":
            assert body is None
            return {
                "status": "available",
                "policy": signed(self.config_signer, gamma.POLICY_DOMAIN, self.policy),
            }
        domain, signer = (
            (gamma.BIND_DOMAIN, DEPOSIT) if path == "/bind" else (gamma.AUTH_DOMAIN, MINER)
        )
        assert verify(
            bytes.fromhex(body["signature_hex"]),
            gamma.message(domain, body["body"]),
            ss58_decode(signer),
        )
        if path == "/intents":
            request = body["body"]["request"]
            self.quote = {
                **request,
                "miner_hotkey": MINER,
                "coldkey": OWNER,
                "intent_id": "a" * 64,
                "service_hotkey": SERVICE,
                "gamma_atoms": ATOMS,
                "work_tokens": 10,
                "valid_from_block": 100,
                "valid_until_block": 200,
                **self.quote_override,
            }
            return signed(self.quote_signer, gamma.QUOTE_DOMAIN, self.quote)
        if path == "/bind":
            if not self.bind_available:
                raise ReadUnavailable("network_unavailable")
            self.binding = body["body"]
            return signed(self.quote_signer, gamma.BOUND_DOMAIN, self.binding)
        assert path == "/status"
        if self.receipt is None:
            return {"status": "pending"}
        return {
            "status": "credited",
            "receipt": signed(self.quote_signer, gamma.RECEIPT_DOMAIN, self.receipt),
        }

    def call(self, method, params):
        if method == "chain_getBlockHash":
            return {100: HASH, 105: BLOCK}[params[0]]
        assert (method, params) == ("chain_getBlock", [BLOCK])
        return {"block": {"extrinsics": ["0xdeadbeef", self.broadcasts[0]]}}

    def submit(self, raw):
        tx_hash = gamma.extrinsic_tx_hash(bytes.fromhex(raw[2:]))
        assert self.journal.read("hotkey_submission") == {"tx_hash": tx_hash}
        assert tx_hash == self.binding["tx_hash"]
        decoded = gamma_funding.decode_signed_extrinsic(
            bytes.fromhex(raw[2:]), expected_call=gamma.spend_call(SERVICE, ATOMS)
        )
        assert decoded["signer_public_key"] == DEPOSIT_PAIR[0]
        self.broadcasts.append(raw)
        if self.broadcast_timeout:
            raise TimeoutError
        return tx_hash

    def prepare(self):
        return gamma.prepare(
            journal=self.journal,
            rpc=self,
            client=self,
            bt=self.bt,
            minter=self.minter,
            fetch=self.fetch,
            base_url=BASE,
            config_key=self.config_key,
            point=self.point,
            pack="entry",
            deposit_hotkey=DEPOSIT,
            wallet_path="/wallets",
            wallet_name="wallet",
            hotkey_name="deposit",
            era_period=64,
            expected_intent=None,
        )

    def execute(self):
        return gamma.execute(
            journal=self.journal,
            rpc=self,
            client=self,
            fetch=self.fetch,
            base_url=BASE,
            config_key=self.config_key,
            submit=self.submit,
        )

    def status(self):
        return gamma.status(
            journal=self.journal,
            rpc=self,
            fetch=self.fetch,
            base_url=BASE,
            config_key=self.config_key,
            minter=self.minter,
        )

    def settle(self):
        self.point.block_number = 105
        self.receipt = {
            **{
                key: self.quote[key]
                for key in (
                    "intent_id",
                    "miner_hotkey",
                    "coldkey",
                    "deposit_hotkey",
                    "service_hotkey",
                    "gamma_atoms",
                    "work_tokens",
                )
            },
            "tx_hash": self.binding["tx_hash"],
            "block_number": 105,
            "block_hash": BLOCK,
            "extrinsic_index": 1,
            "event_index": 8,
        }


@pytest.fixture(params=[497, 498])
def purchase(tmp_path, monkeypatch, request):
    flow = Purchase(gamma.HotkeyGammaJournal(tmp_path / "purchase"), request.param)
    monkeypatch.setattr(gamma, "chain_scope", lambda rpc: rpc.snapshot())
    monkeypatch.setattr(gamma, "load_wallet", flow.load_wallet)
    return flow


def test_prepare_bind_submit_and_observe_signed_credit(purchase):
    prepared = purchase.prepare()
    assert prepared["status"] == "PREPARED_NOT_SUBMITTED"
    assert prepared["work_tokens"] == 10 and prepared["fee_tao_rao"] == 0
    assert len(purchase.signed_messages) == 2 and purchase.broadcasts == []
    assert purchase.prepare() == prepared
    assert len(purchase.signed_messages) == 2
    assert purchase.execute()["status"] == "SUBMISSION_ATTEMPTED"
    assert purchase.execute()["executed"] is False
    assert len(purchase.broadcasts) == 1
    assert purchase.status()["status"] == "OUTCOME_UNKNOWN"
    purchase.settle()
    credit = purchase.status()
    assert credit == {"status": "CENTRAL_CREDITED", "executed": False, "receipt": purchase.receipt}
    assert purchase.status() == credit
    assert purchase.requests.count("/status") == 2


def test_status_retains_the_old_policy_after_a_runtime_change(purchase):
    purchase.prepare()
    purchase.execute()
    purchase.settle()
    purchase.point.runtime_spec_version = 499
    assert purchase.status()["status"] == "CENTRAL_CREDITED"
    assert len(purchase.broadcasts) == 1


def test_signed_policy_for_a_different_runtime_cannot_prepare(purchase):
    purchase.policy["spec_version"] = 498 if purchase.point.runtime_spec_version == 497 else 497
    with pytest.raises(gamma.GammaRefused, match="gamma_policy_runtime_mismatch"):
        purchase.prepare()
    assert purchase.signed_messages == []


def test_prepare_recovers_lost_binding_without_resigning_the_transaction(purchase):
    purchase.bind_available = False
    with pytest.raises(ReadUnavailable):
        purchase.prepare()
    assert purchase.status()["status"] == "AWAITING_BINDING"
    with pytest.raises(gamma.GammaRefused):
        purchase.execute()
    first = deepcopy(purchase.journal.read("hotkey_prepared"))
    purchase.bind_available = True
    purchase.prepare()
    assert purchase.journal.read("hotkey_prepared") == first
    assert purchase.requests.count("/intents") == 1
    assert sum(not entry.startswith(gamma.BIND_DOMAIN) for entry in purchase.signed_messages) == 1
    assert purchase.broadcasts == []


def test_unknown_broadcast_is_never_repeated(purchase):
    purchase.prepare()
    purchase.broadcast_timeout = True
    assert purchase.execute()["status"] == "OUTCOME_UNKNOWN"
    assert purchase.execute()["executed"] is False
    assert len(purchase.broadcasts) == 1


@pytest.mark.parametrize("fault", ["quote", "service", "owner", "call"])
def test_prepare_rejects_mismatched_authority_before_signing(purchase, fault):
    if fault == "quote":
        purchase.quote_override["gamma_atoms"] = ATOMS + 1
    elif fault == "service":
        purchase.service_registered = False
    elif fault == "owner":
        purchase.deposit_owner = SERVICE
    else:
        purchase.unsigned_service = OWNER
    with pytest.raises(RuntimeError):
        purchase.prepare()
    assert purchase.signed_messages == []


@pytest.mark.parametrize("fault", ["changed_policy", "expired", "runtime", "owner"])
def test_execute_rechecks_live_authority_before_broadcast(purchase, fault):
    purchase.prepare()
    if fault == "changed_policy":
        purchase.policy["packs"]["entry"]["gamma_atoms"] += 1
    elif fault == "expired":
        purchase.point.block_number = 163
    elif fault == "runtime":
        purchase.point.transaction_version = 3
    else:
        purchase.deposit_owner = SERVICE
    with pytest.raises(gamma.GammaRefused):
        purchase.execute()
    assert purchase.journal.read("hotkey_submission") is None
    assert purchase.broadcasts == []


@pytest.mark.parametrize(
    "field,value", [("work_tokens", 11), ("tx_hash", HASH), ("extrinsic_index", 0)]
)
def test_signed_but_wrong_receipt_never_confirms_credit(purchase, field, value):
    purchase.prepare()
    purchase.execute()
    purchase.settle()
    purchase.receipt[field] = value
    with pytest.raises(gamma.GammaRefused):
        purchase.status()
    assert purchase.journal.read("hotkey_receipt") is None


def test_unavailable_endpoint_is_read_only(purchase, monkeypatch):
    def fetch(*args, **kwargs):
        raise ReadUnavailable("invalid_response")

    monkeypatch.setattr(gamma, "request_json", fetch)
    result = gamma.run(
        action="check",
        base_url=BASE,
        endpoint="wss://chain.example",
        rpc=purchase,
        journal=None,
        pack=None,
        gamma_hotkey=None,
        intent=None,
        era_period=64,
        wallet_path=None,
        wallet_name=None,
        hotkey_name="default",
        execute_requested=False,
    )
    assert (
        result["gamma_available"] is False and result["reason"] == "gamma_policy_invalid_response"
    )
    assert purchase.signed_messages == [] and purchase.broadcasts == []


@pytest.mark.parametrize("retained_legacy", [False, True])
def test_cli_dispatch_keeps_the_correct_gamma_protocol(
    purchase, monkeypatch, capsys, retained_legacy
):
    from subnet.miner import cli, serve

    purchase.close = lambda: None
    monkeypatch.setattr(gamma_funding, "FinalizedRpc", lambda endpoint: purchase)
    monkeypatch.setattr(gamma, "request_json", purchase.fetch)
    monkeypatch.setattr(gamma, "require_bittensor_v11", lambda: purchase.bt)
    monkeypatch.setattr(serve, "minter_from_env", lambda: purchase.minter)

    if retained_legacy:
        purchase.journal.claim("prepared", {"runtime": 490})
        monkeypatch.setattr(gamma_funding, "read_gamma_terms", lambda *args, **kwargs: {})
        monkeypatch.setattr(
            gamma_funding,
            "gamma_status",
            lambda **kwargs: {"status": "legacy_observation"},
        )
        expected = "legacy_observation"
    else:
        expected = "NO_PREPARED_OPERATION"
    assert (
        cli.main(
            [
                "fund",
                "--method",
                "gamma",
                "--status",
                "--accept-incentives",
                "--intent-dir",
                str(purchase.journal.directory),
            ]
        )
        == 0
    )
    assert expected in capsys.readouterr().out
    assert purchase.signed_messages == [] and purchase.broadcasts == []
