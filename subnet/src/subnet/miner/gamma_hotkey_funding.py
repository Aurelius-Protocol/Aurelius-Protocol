"""Finney Gamma purchases signed by the deposit hotkey on reviewed runtimes."""

from __future__ import annotations

import hashlib
import re
import secrets
import struct
import time

from subnet.bittensor_v11 import (
    BittensorV11Error,
    load_wallet,
    open_subtensor,
    require_bittensor_v11,
)
from subnet.miner.funding import FundingRefused, amount_rao, chain_scope
from subnet.miner.gamma_funding import (
    MAX_U64,
    NETUID,
    GammaFundingJournal,
    GammaRefused,
    SingleShotSubmitter,
    _ed25519_verify,
    compose_signed_extrinsic,
    extrinsic_tx_hash,
    require,
)
from subnet.miner.prepared_extrinsic import validate_era_chain_anchor, validate_unsigned_dict
from subnet.miner.read_client import ReadUnavailable, request_json
from subnet.miner.trust import config_signing_pubkey
from subnet.shared.canonicalization import canonical_bytes
from subnet.shared.signing import verify
from subnet.shared.sn37_economics import GENESIS_HASH
from subnet.shared.ss58 import ss58_decode, ss58_encode

REVIEWED_SPEC_VERSIONS = frozenset({497, 498})
TRANSACTION_VERSION = 2
ROUTE = "/api/miner/funding/gamma/v2"
MIN_SPEND_ATOMS = 100_000_000
AUTH_DOMAIN = b"aurelius/gamma_hotkey_auth/v2"
POLICY_DOMAIN = b"aurelius/gamma_hotkey_policy/v2"
QUOTE_DOMAIN = b"aurelius/gamma_hotkey_quote/v2"
BIND_DOMAIN = b"aurelius/gamma_hotkey_bind/v2"
BOUND_DOMAIN = b"aurelius/gamma_hotkey_bound/v2"
RECEIPT_DOMAIN = b"aurelius/gamma_hotkey_receipt/v2"

POLICY_KEYS = {
    "genesis_hash",
    "netuid",
    "spec_version",
    "transaction_version",
    "service_hotkey",
    "quote_pubkey",
    "packs",
    "valid_from_block",
    "valid_until_block",
}
QUOTE_KEYS = {
    "intent_id",
    "request_id",
    "policy_sha256",
    "miner_hotkey",
    "coldkey",
    "deposit_hotkey",
    "pack",
    "service_hotkey",
    "gamma_atoms",
    "work_tokens",
    "valid_from_block",
    "valid_until_block",
}
RECEIPT_KEYS = {
    "intent_id",
    "tx_hash",
    "miner_hotkey",
    "coldkey",
    "deposit_hotkey",
    "service_hotkey",
    "gamma_atoms",
    "work_tokens",
    "block_number",
    "block_hash",
    "extrinsic_index",
    "event_index",
}


class HotkeyGammaJournal(GammaFundingJournal):
    RECORDS = GammaFundingJournal.RECORDS | {
        "hotkey_request",
        "hotkey_quote",
        "hotkey_prepared",
        "hotkey_binding",
        "hotkey_submission",
        "hotkey_receipt",
    }


def message(domain, body):
    return domain + b"\x00" + canonical_bytes(body)


def have_keys(body, keys):
    return type(body) is dict and set(body) == keys


def uint(value, minimum=0, maximum=MAX_U64):
    return type(value) is int and minimum <= value <= maximum


def hex32(value, *, prefixed=False):
    pattern = r"0x[0-9a-f]{64}" if prefixed else r"[0-9a-f]{64}"
    return type(value) is str and re.fullmatch(pattern, value) is not None


def ss58(value):
    require(type(value) is str and ss58_encode(ss58_decode(value)) == value, "noncanonical SS58")
    return value


def verified_envelope(envelope, *, keys, domain, key):
    require(have_keys(envelope, {"body", "signature_hex"}), "invalid Gamma signed envelope")
    body = envelope["body"]
    require(
        have_keys(body, keys)
        and _ed25519_verify(message(domain, body), envelope["signature_hex"], key),
        "invalid Gamma signed document",
    )
    return body


def verified_policy(envelope, config_key):
    policy = verified_envelope(envelope, keys=POLICY_KEYS, domain=POLICY_DOMAIN, key=config_key)
    require(
        policy["genesis_hash"] == GENESIS_HASH
        and uint(policy["netuid"], NETUID, NETUID)
        and type(policy["spec_version"]) is int
        and policy["spec_version"] in REVIEWED_SPEC_VERSIONS
        and uint(policy["transaction_version"], TRANSACTION_VERSION, TRANSACTION_VERSION)
        and hex32(policy["quote_pubkey"])
        and uint(policy["valid_from_block"])
        and uint(policy["valid_until_block"], policy["valid_from_block"] + 1)
        and type(policy["packs"]) is dict
        and 1 <= len(policy["packs"]) <= 64,
        "invalid Gamma policy scope",
    )
    ss58(policy["service_hotkey"])
    for pack, price in policy["packs"].items():
        require(
            re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", pack)
            and have_keys(price, {"gamma_atoms", "work_tokens"})
            and uint(price["gamma_atoms"], MIN_SPEND_ATOMS, MAX_U64 - 1)
            and uint(price["work_tokens"], 1),
            "invalid Gamma pack",
        )
    return policy


def verified_quote(envelope, *, policy, request, miner_hotkey):
    quote = verified_envelope(
        envelope, keys=QUOTE_KEYS, domain=QUOTE_DOMAIN, key=policy["quote_pubkey"]
    )
    require(
        quote["pack"] == request["pack"]
        and quote["deposit_hotkey"] == request["deposit_hotkey"]
        and quote["request_id"] == request["request_id"]
        and quote["miner_hotkey"] == miner_hotkey
        and quote["policy_sha256"] == request["policy_sha256"] == policy_digest(policy)
        and quote["service_hotkey"] == policy["service_hotkey"]
        and hex32(quote["intent_id"])
        and uint(quote["valid_from_block"], policy["valid_from_block"], policy["valid_until_block"])
        and uint(
            quote["valid_until_block"], quote["valid_from_block"] + 1, policy["valid_until_block"]
        ),
        "Gamma quote does not match this purchase",
    )
    price = policy["packs"].get(quote["pack"])
    require(
        price is not None
        and uint(quote["gamma_atoms"], price["gamma_atoms"], price["gamma_atoms"])
        and uint(quote["work_tokens"], price["work_tokens"], price["work_tokens"]),
        "Gamma quote differs from the signed pack",
    )
    ss58(quote["coldkey"])
    require(
        len({miner_hotkey, quote["deposit_hotkey"], quote["service_hotkey"], quote["coldkey"]})
        == 4,
        "Gamma deposit, miner, service and owner must use distinct keys",
    )
    return quote


def policy_digest(policy):
    return hashlib.sha256(canonical_bytes(policy)).hexdigest()


def get_policy(fetch, base_url, config_key, point):
    try:
        result = fetch(base_url + ROUTE + "/policy")
    except ReadUnavailable as exc:
        if exc.status in (404, 405):
            return None, "gamma_policy_endpoint_unavailable"
        if exc.code == "invalid_response":
            return None, "gamma_policy_invalid_response"
        raise
    if have_keys(result, {"status", "reason"}) and result["status"] == "unavailable":
        require(type(result["reason"]) is str, "invalid Gamma availability response")
        return None, result["reason"][:128]
    require(
        have_keys(result, {"status", "policy"}) and result["status"] == "available",
        "invalid Gamma policy response",
    )
    policy = verified_policy(result["policy"], config_key)
    if policy["spec_version"] != point.runtime_spec_version:
        return None, "gamma_policy_runtime_mismatch"
    if not policy["valid_from_block"] <= point.block_number <= policy["valid_until_block"]:
        return None, "gamma_policy_outside_validity"
    return result["policy"], None


def signed_request(minter, action, request):
    body = {
        "action": action,
        "miner_hotkey": minter.hotkey_ss58,
        "nonce": secrets.token_hex(32),
        "timestamp": int(time.time()),
        "request": request,
    }
    signature = minter.sign_gamma_hotkey_auth(message(AUTH_DOMAIN, body))
    require(type(signature) is bytes and len(signature) == 64, "invalid miner authorization")
    return {"body": body, "signature_hex": signature.hex()}


def spend_call(service, atoms):
    # Reviewed Finney 497 and 498 call layout. The deposit hotkey is the outer SR25519 signer.
    return b"\x07\xa8" + ss58_decode(service) + struct.pack("<HQ", NETUID, atoms)


def authority_for(unsigned, quote, period, policy):
    return validate_unsigned_dict(
        unsigned,
        expected_address=quote["deposit_hotkey"],
        expected_genesis_hash=GENESIS_HASH,
        expected_spec_version=policy["spec_version"],
        expected_transaction_version=TRANSACTION_VERSION,
        expected_period=period,
        expected_call_data_sha256=hashlib.sha256(
            spend_call(quote["service_hotkey"], quote["gamma_atoms"])
        ).hexdigest(),
    )


def checked_scope(rpc):
    snapshot = chain_scope(rpc)
    require(
        snapshot.runtime_spec_version in REVIEWED_SPEC_VERSIONS
        and snapshot.transaction_version == TRANSACTION_VERSION,
        "unreviewed Gamma hotkey runtime",
    )
    return snapshot


def review_deposit(client, head, policy, deposit_hotkey, *, atoms=None, owner=None, miner=None):
    snapshot = client.at(head)
    require(
        snapshot.query(("SubtensorModule", "Services"), [NETUID, policy["service_hotkey"]])
        is not None,
        "Gamma service is not registered",
    )
    if miner is not None:
        require(
            snapshot.query(("SubtensorModule", "Owner"), [miner]) == owner
            and uint(snapshot.query(("SubtensorModule", "Uids"), [NETUID, miner])),
            "registered miner is not owned by the Gamma deposit coldkey",
        )
    if deposit_hotkey is None:
        return None
    deposit = snapshot.read("gamma_deposit", netuid=NETUID, hotkey_ss58=deposit_hotkey)
    require(deposit is not None, "Gamma deposit is absent")
    require(
        deposit["hotkey"] == deposit_hotkey
        and deposit["netuid"] == NETUID
        and (owner is None or deposit["coldkey"] == owner),
        "Gamma deposit identity differs",
    )
    if atoms is not None:
        require(
            deposit["spendable_gamma"] != "0" and amount_rao(deposit["spendable_gamma"]) >= atoms,
            "Gamma balance or daily cap cannot pay this pack",
        )
    return deposit


def validate_prepared(record, quote, policy):
    period = record["period"]
    require(uint(period, 4, 65_536) and period & (period - 1) == 0, "invalid Gamma era period")
    authority = authority_for(record["unsigned"], quote, period, policy)
    require(
        quote["valid_from_block"]
        <= authority.scan_start_block
        <= authority.scan_end_block
        <= quote["valid_until_block"],
        "Gamma transaction era is outside quote validity",
    )
    signature = bytes.fromhex(record["signature_hex"])
    public_key = ss58_decode(quote["deposit_hotkey"])
    require(
        len(signature) == 64 and verify(signature, authority.payload, public_key),
        "Gamma deposit transaction signature differs",
    )
    raw = compose_signed_extrinsic(
        call=spend_call(quote["service_hotkey"], quote["gamma_atoms"]),
        extra=bytes.fromhex(record["unsigned"]["included_in_extrinsic"][2:]),
        signer_public_key=public_key,
        signature=signature,
    )
    binding = {
        "action": "bind",
        "intent_id": quote["intent_id"],
        "tx_hash": extrinsic_tx_hash(raw),
        "deposit_hotkey": quote["deposit_hotkey"],
        "era_start_block": authority.scan_start_block,
        "era_end_block": authority.scan_end_block,
    }
    return authority, "0x" + raw.hex(), binding


def verify_binding(envelope, policy, binding):
    body = verified_envelope(
        envelope, keys=set(binding), domain=BOUND_DOMAIN, key=policy["quote_pubkey"]
    )
    require(
        canonical_bytes(body) == canonical_bytes(binding),
        "Central bound a different Gamma transaction",
    )


def prepared_result(quote, binding):
    return {
        "status": "PREPARED_NOT_SUBMITTED",
        "executed": False,
        "intent_id": quote["intent_id"],
        "deposit_hotkey": quote["deposit_hotkey"],
        "service_hotkey": quote["service_hotkey"],
        "gamma_atoms": quote["gamma_atoms"],
        "work_tokens": quote["work_tokens"],
        "fee_tao_rao": 0,
        "tx_hash": binding["tx_hash"],
        "valid_until_block": binding["era_end_block"],
    }


def local_quote(journal, config_key):
    request = journal.read("hotkey_request")
    require(request is not None, "no Gamma request was retained")
    policy = verified_policy(request["policy"], config_key)
    envelope = journal.read("hotkey_quote")
    require(envelope is not None, "Gamma quote is absent; rerun --prepare")
    quote = verified_quote(
        envelope, policy=policy, request=request["request"], miner_hotkey=request["miner_hotkey"]
    )
    return policy, quote


def prepare(
    *,
    journal,
    rpc,
    client,
    bt,
    minter,
    fetch,
    base_url,
    config_key,
    point,
    pack,
    deposit_hotkey,
    wallet_path,
    wallet_name,
    hotkey_name,
    era_period,
    expected_intent,
):
    from subnet.miner.gamma_funding import _require_era_period

    _require_era_period(era_period)
    head = point.block_number
    ss58(deposit_hotkey)
    require(wallet_path and wallet_name and pack, "Gamma prepare requires a wallet and pack")
    with journal.lock():
        require(
            journal.read("prepared") is None
            and journal.read("mint_prepared") is None
            and journal.read("quote") is None,
            "this journal already holds a runtime 490 operation",
        )
        retained = journal.read("hotkey_request")
        if retained is None:
            envelope, reason = get_policy(fetch, base_url, config_key, point)
            require(envelope is not None, reason)
            policy = verified_policy(envelope, config_key)
            require(pack in policy["packs"], "Gamma pack is not offered")
            review_deposit(
                client, head, policy, deposit_hotkey, atoms=policy["packs"][pack]["gamma_atoms"]
            )
            retained = {
                "miner_hotkey": minter.hotkey_ss58,
                "request": {
                    "request_id": secrets.token_hex(32),
                    "deposit_hotkey": deposit_hotkey,
                    "policy_sha256": policy_digest(policy),
                    "pack": pack,
                },
                "policy": envelope,
                "period": era_period,
            }
            journal.claim("hotkey_request", retained)
        request = retained["request"]
        require(
            retained["miner_hotkey"] == minter.hotkey_ss58
            and request["pack"] == pack
            and request["deposit_hotkey"] == deposit_hotkey
            and retained["period"] == era_period,
            "Gamma request changed; reuse the original arguments",
        )
        policy = verified_policy(retained["policy"], config_key)
        require(
            policy["spec_version"] == point.runtime_spec_version,
            "Gamma request belongs to another runtime; use --status or prepare a new intent",
        )
        envelope = journal.read("hotkey_quote")
        if envelope is None:
            envelope = fetch(
                base_url + ROUTE + "/intents", body=signed_request(minter, "quote", request)
            )
        quote = verified_quote(
            envelope, policy=policy, request=request, miner_hotkey=minter.hotkey_ss58
        )
        require(expected_intent in (None, quote["intent_id"]), "Gamma intent ID differs")
        journal.claim("hotkey_quote", envelope)
        record = journal.read("hotkey_prepared")
        if record is not None:
            _, _, binding = validate_prepared(record, quote, policy)
            acknowledged = journal.read("hotkey_binding")
            if acknowledged is not None:
                verify_binding(acknowledged, policy, binding)
                if journal.read("hotkey_submission") is not None:
                    return {"status": "SUBMISSION_ATTEMPTED", "executed": False, **binding}
                return prepared_result(quote, binding)
        require(
            quote["valid_from_block"] <= head < quote["valid_until_block"],
            "Gamma quote is outside its validity",
        )
        review_deposit(
            client,
            head,
            policy,
            deposit_hotkey,
            atoms=quote["gamma_atoms"],
            owner=quote["coldkey"],
            miner=quote["miner_hotkey"],
        )
        wallet = load_wallet(bt, name=wallet_name, hotkey=hotkey_name, path=wallet_path)
        require(wallet.coldkeypub.ss58_address == quote["coldkey"], "Gamma wallet owner differs")
        if record is None:
            call = bt.calls.SubtensorModule.spend_gamma(
                service=policy["service_hotkey"], netuid=NETUID, amount=quote["gamma_atoms"]
            )
            unsigned = client.prepare_call(
                call, address=deposit_hotkey, crypto_type=1, period=era_period, tip=0
            )
            unsigned_dict = unsigned.to_dict()
            authority = authority_for(unsigned_dict, quote, era_period, policy)
            latest = checked_scope(rpc)
            require(
                latest.runtime_spec_version == policy["spec_version"]
                and quote["valid_from_block"]
                <= authority.scan_start_block
                <= authority.scan_end_block
                <= quote["valid_until_block"]
                and authority.era_current <= latest.block_number < authority.scan_end_block,
                "Gamma transaction era does not fit inside the quote",
            )
            validate_anchor(rpc, authority)
        if record is not None:
            require(head < binding["era_end_block"], "Gamma transaction expired before binding")
        signer = wallet.hotkey
        require(
            signer.ss58_address == deposit_hotkey, "selected wallet hotkey is not the Gamma deposit"
        )
        if record is None:
            record = {
                "period": era_period,
                "unsigned": unsigned_dict,
                "signature_hex": signer.sign(authority.payload).hex(),
            }
            validate_prepared(record, quote, policy)
            journal.claim("hotkey_prepared", record)
        _, _, binding = validate_prepared(record, quote, policy)
        signature = signer.sign(message(BIND_DOMAIN, binding))
        require(
            verify(signature, message(BIND_DOMAIN, binding), ss58_decode(deposit_hotkey)),
            "invalid Gamma binding signature",
        )
        response = fetch(
            base_url + ROUTE + "/bind",
            body={"body": binding, "signature_hex": signature.hex()},
        )
        verify_binding(response, policy, binding)
        journal.claim("hotkey_binding", response)
        return prepared_result(quote, binding)


def validate_anchor(rpc, authority):
    validate_era_chain_anchor(
        authority,
        current_finalized_block_number=authority.era_current,
        birth_block_hash=rpc.call("chain_getBlockHash", [authority.era_birth]),
    )


def execute(*, journal, rpc, client, fetch, base_url, config_key, submit):
    with journal.lock():
        policy, quote = local_quote(journal, config_key)
        record = journal.read("hotkey_prepared")
        require(record is not None, "no prepared Gamma transaction")
        authority, raw, binding = validate_prepared(record, quote, policy)
        verify_binding(journal.read("hotkey_binding"), policy, binding)
        if journal.read("hotkey_submission") is not None:
            return {
                "status": "OUTCOME_UNKNOWN",
                "executed": False,
                "tx_hash": binding["tx_hash"],
                "note": "Use --status to observe the retained transaction.",
            }
        point = checked_scope(rpc)
        head = point.block_number
        require(
            point.runtime_spec_version == policy["spec_version"],
            "Gamma runtime changed since preparation; observe this intent with --status",
        )
        require(
            authority.era_current <= head < binding["era_end_block"],
            "Gamma transaction expired before submission",
        )
        validate_anchor(rpc, authority)
        active, reason = get_policy(fetch, base_url, config_key, point)
        require(active is not None, reason)
        require(
            verified_policy(active, config_key) == policy, "Gamma policy changed since preparation"
        )
        review_deposit(
            client,
            head,
            policy,
            quote["deposit_hotkey"],
            atoms=quote["gamma_atoms"],
            owner=quote["coldkey"],
            miner=quote["miner_hotkey"],
        )
        latest = checked_scope(rpc)
        require(
            latest.runtime_spec_version == policy["spec_version"]
            and head <= latest.block_number < binding["era_end_block"],
            "Gamma runtime changed or the transaction expired before submission",
        )
        journal.claim("hotkey_submission", {"tx_hash": binding["tx_hash"]})
        try:
            returned = submit(raw)
            require(returned == binding["tx_hash"], "node reported a different transaction hash")
        except Exception:  # Submission may already have happened. Never send a replacement.
            return {"status": "OUTCOME_UNKNOWN", "executed": True, "tx_hash": binding["tx_hash"]}
        return {"status": "SUBMISSION_ATTEMPTED", "executed": True, "tx_hash": binding["tx_hash"]}


def status(*, journal, rpc, fetch, base_url, config_key, minter):
    with journal.lock():
        record = journal.read("hotkey_prepared")
        if record is None:
            return {"status": "NO_PREPARED_OPERATION", "executed": False}
        policy, quote = local_quote(journal, config_key)
        require(
            minter.hotkey_ss58 == quote["miner_hotkey"], "Gamma status requires the original miner"
        )
        _, raw, binding = validate_prepared(record, quote, policy)
        acknowledged = journal.read("hotkey_binding")
        if acknowledged is None:
            return {"status": "AWAITING_BINDING", "executed": False, "tx_hash": binding["tx_hash"]}
        verify_binding(acknowledged, policy, binding)
        if journal.read("hotkey_submission") is None:
            return prepared_result(quote, binding)
        envelope = journal.read("hotkey_receipt")
        if envelope is None:
            response = fetch(
                base_url + ROUTE + "/status",
                body=signed_request(minter, "status", {"intent_id": quote["intent_id"]}),
            )
            if have_keys(response, {"status"}) and response["status"] in ("pending", "expired"):
                return {
                    "status": "OUTCOME_UNKNOWN" if response["status"] == "pending" else "EXPIRED",
                    "executed": False,
                    "tx_hash": binding["tx_hash"],
                }
            require(
                have_keys(response, {"status", "receipt"}) and response["status"] == "credited",
                "invalid Gamma status response",
            )
            envelope = response["receipt"]
        receipt = verified_envelope(
            envelope, keys=RECEIPT_KEYS, domain=RECEIPT_DOMAIN, key=policy["quote_pubkey"]
        )
        scope = {
            key: quote[key]
            for key in (
                "intent_id",
                "miner_hotkey",
                "coldkey",
                "deposit_hotkey",
                "service_hotkey",
                "gamma_atoms",
                "work_tokens",
            )
        }
        require(
            canonical_bytes({key: receipt[key] for key in scope}) == canonical_bytes(scope)
            and receipt["tx_hash"] == binding["tx_hash"]
            and uint(receipt["block_number"], binding["era_start_block"], binding["era_end_block"])
            and hex32(receipt["block_hash"], prefixed=True)
            and uint(receipt["extrinsic_index"])
            and uint(receipt["event_index"]),
            "Gamma receipt does not match the retained purchase",
        )
        point = rpc.snapshot()
        require(
            point.genesis_hash == GENESIS_HASH
            and receipt["block_number"] <= point.block_number
            and rpc.call("chain_getBlockHash", [receipt["block_number"]]) == receipt["block_hash"],
            "Gamma receipt block is not canonical and finalized",
        )
        block = rpc.call("chain_getBlock", [receipt["block_hash"]])
        extrinsics = block["block"]["extrinsics"]
        index = receipt["extrinsic_index"]
        require(
            index < len(extrinsics) and extrinsics[index] == raw, "Gamma receipt extrinsic differs"
        )
        journal.claim("hotkey_receipt", envelope)
        return {"status": "CENTRAL_CREDITED", "executed": False, "receipt": receipt}


def run(
    *,
    action,
    base_url,
    endpoint,
    rpc,
    journal,
    pack,
    gamma_hotkey,
    intent,
    era_period,
    wallet_path,
    wallet_name,
    hotkey_name,
    execute_requested,
):
    from subnet.miner.serve import minter_from_env

    fetch = request_json
    bt_error = ()
    base_url = base_url.rstrip("/")
    config_key = config_signing_pubkey()
    try:
        if action == "status":
            return status(
                journal=journal,
                rpc=rpc,
                fetch=fetch,
                base_url=base_url,
                config_key=config_key,
                minter=minter_from_env(),
            )
        require(
            action != "mint-setup",
            "Gamma deposits are minted separately with btcli gamma mint",
        )
        require(action != "prepare" or not execute_requested, "prepare and execute are separate")
        point = checked_scope(rpc)
        if action == "check":
            envelope, reason = get_policy(fetch, base_url, config_key, point)
            if envelope is None:
                return {
                    "status": "gamma_check",
                    "executed": False,
                    "gamma_available": False,
                    "reason": reason,
                    "runtime": point.runtime_spec_version,
                    "transaction_version": TRANSACTION_VERSION,
                }
        bt = require_bittensor_v11()
        from bittensor.keyfiles import KeyfileError

        bt_error = (bt.BittensorError, KeyfileError)
        with open_subtensor(bt, endpoint) as client:
            if action == "check":
                policy = verified_policy(envelope, config_key)
                require(pack is None or pack in policy["packs"], "Gamma pack is not offered")
                deposit = review_deposit(
                    client,
                    point.block_number,
                    policy,
                    ss58(gamma_hotkey) if gamma_hotkey is not None else None,
                    atoms=policy["packs"][pack]["gamma_atoms"] if pack is not None else None,
                )
                return {
                    "status": "gamma_check",
                    "executed": False,
                    "gamma_available": True,
                    "runtime": point.runtime_spec_version,
                    "transaction_version": TRANSACTION_VERSION,
                    "policy": policy,
                    "deposit": deposit,
                }
            if action == "execute":
                return execute(
                    journal=journal,
                    rpc=rpc,
                    client=client,
                    fetch=fetch,
                    base_url=base_url,
                    config_key=config_key,
                    submit=SingleShotSubmitter(endpoint),
                )
            require(action == "prepare", "unsupported Gamma action")
            return prepare(
                journal=journal,
                rpc=rpc,
                client=client,
                bt=bt,
                minter=minter_from_env(),
                fetch=fetch,
                base_url=base_url,
                config_key=config_key,
                point=point,
                pack=pack,
                deposit_hotkey=gamma_hotkey,
                wallet_path=wallet_path,
                wallet_name=wallet_name,
                hotkey_name=hotkey_name,
                era_period=era_period,
                expected_intent=intent,
            )
    except (FundingRefused, ReadUnavailable):
        raise
    except (
        *bt_error,
        BittensorV11Error,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise GammaRefused("invalid or unavailable Gamma deposit-hotkey operation") from exc
