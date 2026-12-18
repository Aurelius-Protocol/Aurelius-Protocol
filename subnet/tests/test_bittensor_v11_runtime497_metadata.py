"""Independent SCALE review of the attributed runtime497 ServeAxon call.

Runtime497 is the first reviewed runtime at transaction version 2. What the miner signs at 497
is compared with runtime479, the last runtime reviewed before it: the signed-extension list,
the extrinsic version and the ServeAxon wire schema, then the exact endpoint bytes through an
independent codec and the SDK's. Runtime508 is reviewed the same way against runtime502, the
last runtime reviewed before it: the first at transaction version 3, whose signed-extension list
508 keeps. Runtime509 is reviewed against runtime508: between the two the ServeAxon call, the
extrinsic format and the signed-extension list did not move.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from scalecodec.base import RuntimeConfigurationObject, ScaleBytes
from scalecodec.type_registry import load_type_registry_preset

from subnet.miner import axon_serve
from subnet.miner.prepared_extrinsic import (
    BITTENSOR_V11_SIGNED_EXTENSIONS,
    FINNEY_502_SIGNED_EXTENSIONS,
)

pytestmark = pytest.mark.shared
FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = FIXTURES / "runtime497"
METADATA_SHA256 = "d54cab26911b8c2d840b5bc0534945e43d43cf7be23266d5100f9c0c64ecdd4e"
CODE_SHA256 = "a335ac30eeadb3829486179a3162387d167984efff4ae3ee787de1b4e9da1e21"
CODE_STORAGE_HASH = "0x1ef826aebed0d77300b7da09d4e3b23ad507317d72c8c01d827537643dbf2c15"
BLOCK_HASH = "0x99057c78d3da30f9dcf71dd5ff059355c7afa828054402c97a9fb60c30ed9635"
# The transaction version each reviewed runtime was captured at.
TRANSACTION_VERSIONS = {497: 2, 498: 2, 499: 2, 508: 3, 509: 3}


def decoded(path):
    """The metadata at `path`, decoded by scalecodec with no help from the miner."""
    runtime = RuntimeConfigurationObject(ss58_format=42)
    runtime.update_type_registry(load_type_registry_preset(name="core"))
    metadata = runtime.create_scale_object("MetadataVersioned", data=ScaleBytes(path.read_bytes()))
    metadata.decode()
    runtime.add_portable_registry(metadata)
    return runtime, metadata, metadata.value[1]["V14"]


def test_runtime498_metadata_attribution():
    fixture = FIXTURES / "runtime498"
    raw = (fixture / "metadata.scale").read_bytes()
    capture = json.loads((fixture / "capture.json").read_text())
    assert len(raw) == capture["metadata_bytes"] == 412195
    assert (
        hashlib.sha256(raw).hexdigest()
        == capture["metadata_sha256"]
        == ("119aa43beb044dd758daf0630d8d301ab266170b2ae3d558b46f24e2cb16c8c6")
    )
    assert (
        capture["genesis_hash"]
        == "0x2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03"
    )
    assert (
        capture["block_hash"]
        == "0xd4f1e984636ff6a02ffd1d9bb727b47f6e79050edfbf357573d66058cd31ff09"
    )
    assert capture["height"] == 9643300
    assert capture["runtime"]["specVersion"] == 498
    assert capture["runtime"]["transactionVersion"] == 2
    assert raw[:5] == b"meta\x0e"
    assert len(set(capture["corroborating_endpoints"])) == 2


def test_runtime497_metadata_attribution():
    raw = (FIXTURE / "metadata.scale").read_bytes()
    capture = json.loads((FIXTURE / "capture.json").read_text())
    assert len(raw) == capture["metadata_bytes"] == 409264
    assert hashlib.sha256(raw).hexdigest() == capture["metadata_sha256"] == METADATA_SHA256
    assert capture["code_sha256"] == CODE_SHA256 and capture["code_length"] == 2958775
    assert capture["code_storage_hash"] == CODE_STORAGE_HASH
    assert (
        capture["source_attribution"]
        == "configured-finalized-chain-and-two-independent-public-rpc-digest-match"
    )
    assert raw[:5] == b"meta\x0e"
    assert capture["height"] == capture["block_number"] == 9602450
    assert capture["block_hash"] == BLOCK_HASH
    assert capture["runtime"]["specVersion"] == capture["parent_runtime"]["specVersion"] == 497
    assert capture["runtime"]["transactionVersion"] == 2
    assert capture["transaction_version"] == 2
    # Two providers, each having read the same finalized block and agreed on every digest.
    assert len(capture["providers"]) == 2
    for provider in capture["providers"]:
        assert provider["captured_block_hash"] == BLOCK_HASH
        assert provider["runtime"]["specVersion"] == 497
        assert provider["runtime"]["transactionVersion"] == 2
        assert provider["metadata_sha256"] == METADATA_SHA256
        assert provider["code_sha256"] == CODE_SHA256
        assert provider["code_storage_hash"] == CODE_STORAGE_HASH


def test_runtime499_metadata_attribution():
    fixture = FIXTURES / "runtime499"
    raw = (fixture / "metadata.scale").read_bytes()
    capture = json.loads((fixture / "capture.json").read_text())
    assert raw[:5] == b"meta\x0e"
    assert len(raw) == capture["metadata_bytes"] == 413082
    assert (
        hashlib.sha256(raw).hexdigest()
        == capture["metadata_sha256"]
        == "53a8711bef00dc0def175e936b1d75b6f6c17d33dfa15b454d24a0ac75598b22"
    )
    assert capture["height"] == 9687296
    assert capture["block_hash"] == (
        "0x0ed2cc654f335c26c0b2aa9edd157100846ff50f477a75130f68aa43e434a6d4"
    )
    assert capture["code_storage_hash"] == (
        "0x394fd5613fb6a726d1c9814e71db722921d5ecffc91bc815a0e8cfbf28a5789c"
    )
    assert capture["runtime"] == capture["parent_runtime"]
    assert capture["runtime"]["specVersion"] == 499
    assert capture["runtime"]["transactionVersion"] == 2
    providers = capture["providers"]
    assert len({provider["endpoint"] for provider in providers}) == len(providers) == 2
    for provider in providers:
        assert provider["finalized_height"] >= capture["height"]
        assert provider["metadata_sha256"] == capture["metadata_sha256"]
        assert (
            provider["code_sha256"]
            == capture["code_sha256"]
            == "293322360e0ba0c5e83fcb697efa44a2e80bcb20da730e603e47ebb53771d3be"
        )


def test_runtime508_metadata_attribution():
    fixture = FIXTURES / "runtime508"
    raw = (fixture / "metadata.scale").read_bytes()
    capture = json.loads((fixture / "capture.json").read_text())
    assert raw[:5] == b"meta\x0e"
    assert len(raw) == capture["metadata_bytes"] == 471040
    assert (
        hashlib.sha256(raw).hexdigest()
        == capture["metadata_sha256"]
        == "c2a196289e8a289a9880fffdd0144900b7dcd28a80d6c9d4ba1808265de4d528"
    )
    assert capture["height"] == 9744774
    assert capture["block_hash"] == (
        "0x106027221a27556f0c2c04238b2f36bc152726e3ccdb089ae663ec54c85516d9"
    )
    assert capture["code_bytes"] == 3415256
    assert capture["code_storage_hash"] == (
        "0xfff89d91c8b0ad16124429cdfff864269a27cf135a4b5bd572f0890cd73ae9e9"
    )
    assert capture["runtime"]["specVersion"] == 508
    assert capture["runtime"]["transactionVersion"] == capture["transaction_version"] == 3
    providers = capture["providers"]
    assert len({provider["endpoint"] for provider in providers}) == len(providers) == 2
    for provider in providers:
        assert provider["metadata_sha256"] == capture["metadata_sha256"]
        assert provider["code_storage_hash"] == capture["code_storage_hash"]
        assert (
            provider["code_sha256"]
            == capture["code_sha256"]
            == "bfdc937db26ae7d8790c4c93ea02553ad0d90149aea73105f33d664c967adcef"
        )


def test_runtime509_metadata_attribution():
    fixture = FIXTURES / "runtime509"
    raw = (fixture / "metadata.scale").read_bytes()
    capture = json.loads((fixture / "capture.json").read_text())
    assert raw[:5] == b"meta\x0e"
    assert len(raw) == capture["metadata_bytes"] == 476583
    assert (
        hashlib.sha256(raw).hexdigest()
        == capture["metadata_sha256"]
        == "1023f28c13fdfbc49e0915370274fa1f281f7247a83823b8ef5f7d4a90843331"
    )
    assert capture["height"] == 9750673
    assert capture["block_hash"] == (
        "0x5d02d2a8507c4012d8aa079fd61ef0799005a7b978ea85a0e6541dc9ea763daf"
    )
    assert capture["code_bytes"] == 3452722
    assert capture["code_storage_hash"] == (
        "0x88e1ca4c20acfa9b632874d0368cc03305d3de7bae5869fd68e63938287ead98"
    )
    assert capture["runtime"]["specVersion"] == 509
    assert capture["runtime"]["transactionVersion"] == capture["transaction_version"] == 3
    # The on-chain code is the upstream release's asset, by the digest GitHub records for it.
    assert capture["upstream_release"] == (
        "https://github.com/RaoFoundation/subtensor/releases/tag/v509"
    )
    assert capture["upstream_commit"] == "30a3d5cd5ab804e570d2e0c22b278cb426687f67"
    providers = capture["providers"]
    assert len({provider["endpoint"] for provider in providers}) == len(providers) == 2
    for provider in providers:
        assert provider["metadata_sha256"] == capture["metadata_sha256"]
        assert provider["code_storage_hash"] == capture["code_storage_hash"]
        assert (
            provider["code_sha256"]
            == capture["code_sha256"]
            == "947874af6ddcc2cb46ff3c70c36993ae06d0f13754b9b2cbac3edec76945fee2"
        )


@pytest.fixture(scope="module", params=[497, 498, 499, 508, 509])
def independent(request):
    path = FIXTURES / f"runtime{request.param}" / "metadata.scale"
    return request.param, path, decoded(path)


def test_serve_axon_signing_extensions_are_unchanged_since_479(independent):
    """The list is the one the runtime's transaction version declares: 479's at 2, 502's at 3.

    509 is compared with 508, the last runtime reviewed before it.
    """
    spec, _, (_, _, document) = independent
    identifiers = tuple(item["identifier"] for item in document["extrinsic"]["signed_extensions"])
    if spec in (508, 509):
        assert identifiers == FINNEY_502_SIGNED_EXTENSIONS
        # Each is compared with the last runtime reviewed before it: 502 for 508, 508 for 509.
        earlier = decoded(FIXTURES / f"runtime{502 if spec == 508 else 508}/metadata.scale")[2]
    else:
        assert identifiers == BITTENSOR_V11_SIGNED_EXTENSIONS
        earlier = decoded(FIXTURES / "runtime479/metadata.scale")[2]
    assert identifiers == tuple(
        item["identifier"] for item in earlier["extrinsic"]["signed_extensions"]
    )
    assert document["extrinsic"]["version"] == earlier["extrinsic"]["version"] == 4


def test_serve_axon_wire_schema(independent):
    _, _, (_, _, document) = independent
    types = {item["id"]: item["type"] for item in document["types"]["types"]}
    pallet = next(p for p in document["pallets"] if p["name"] == "SubtensorModule")
    variants = types[pallet["calls"]["ty"]]["def"]["variant"]["variants"]
    call = next(v for v in variants if v["name"] == "serve_axon")
    assert bytes([pallet["index"], call["index"]]).hex() == "0704"
    assert tuple(f["name"] for f in call["fields"]) == axon_serve._SERVE_AXON_CALL_ARG_ORDER

    def primitive(identifier):
        definition = types[identifier]["def"]
        if "primitive" in definition:
            return definition["primitive"]
        fields = definition["composite"]["fields"]
        assert len(fields) == 1 and fields[0]["name"] is None
        return primitive(fields[0]["type"])

    assert tuple(primitive(f["type"]) for f in call["fields"]) == (
        "u16",
        "u32",
        "u128",
        "u16",
        "u8",
        "u8",
        "u8",
        "u8",
    )


@pytest.mark.parametrize("port", [8091, 30137])
def test_sn37_endpoints_match_independent_and_native_codecs(independent, port):
    spec, path, (runtime, metadata, _) = independent
    ip = int(ipaddress.ip_address("198.51.100.37"))
    args = dict(
        netuid=37,
        version=1,
        ip=ip,
        port=port,
        ip_type=4,
        protocol=4,
        placeholder1=0,
        placeholder2=0,
    )
    call = runtime.create_scale_object("Call", metadata=metadata)
    encoded = call.encode(
        dict(call_module="SubtensorModule", call_function="serve_axon", call_args=args)
    )
    expected = (
        b"\x07\x04"
        + (37).to_bytes(2, "little")
        + (1).to_bytes(4, "little")
        + ip.to_bytes(16, "little")
        + port.to_bytes(2, "little")
        + bytes([4, 4, 0, 0])
    )
    assert bytes(encoded.data) == expected
    decoded_call = runtime.create_scale_object("Call", data=ScaleBytes(expected), metadata=metadata)
    decoded_call.decode()
    assert decoded_call.value["call_index"] == axon_serve._SERVE_AXON_CALL_INDEX
    assert {a["name"]: a["value"] for a in decoded_call.value["call_args"]} == args
    import bittensor as bt
    from bittensor._transport.codec import RuntimeCodec

    assert bt.__version__ == "11.3.7"
    native = RuntimeCodec(
        path.read_bytes(),
        spec_version=spec,
        transaction_version=TRANSACTION_VERSIONS[spec],
        spec_name="node-subtensor",
    )
    call = native.compose_call("SubtensorModule", "serve_axon", args)
    assert call.data == expected
    assert native.decode_call(call.data) == decoded_call.value
    data, version, call_hash = axon_serve._validate_planned_serve_axon_call(
        SimpleNamespace(decode_scale=lambda type_name, data: native.decode_call(data)),
        call,
        runtime_pin=spec,
        expected_call_args=args,
    )
    assert data == expected and version == spec
    assert call_hash == "0x" + hashlib.blake2b(expected, digest_size=32).hexdigest()


def test_serve_axon_explicitly_reviewed():
    assert {497, 498, 499, 508, 509} <= axon_serve._REVIEWED_SERVE_AXON_RUNTIME_SPECS


@pytest.mark.parametrize("spec", [506, 507, 510])
def test_a_later_or_unreviewed_runtime_still_refuses(spec):
    """506, 507 and 510 were never reviewed here: none may plan a ServeAxon."""
    assert spec not in axon_serve._REVIEWED_SERVE_AXON_RUNTIME_SPECS
    with pytest.raises(axon_serve.AxonPublishError, match="no reviewed exact call schema"):
        axon_serve._validate_planned_serve_axon_call(
            SimpleNamespace(),
            SimpleNamespace(data=b"", spec_version=spec),
            runtime_pin=spec,
            expected_call_args={},
        )
