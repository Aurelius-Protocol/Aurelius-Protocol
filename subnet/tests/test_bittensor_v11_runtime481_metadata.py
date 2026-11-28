"""Independent SCALE review of the attributed runtime481 ServeAxon call.

Runtime481 is the runtime of a local network that keeps mainnet's chain software; a miner
serving there signs the same ServeAxon call. What is signed at 481 is compared with runtime479:
the signed-extension list, the extrinsic version and the ServeAxon wire schema, then the exact
endpoint bytes through an independent codec and the SDK's.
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
from subnet.miner.prepared_extrinsic import BITTENSOR_V11_SIGNED_EXTENSIONS

pytestmark = pytest.mark.shared
FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = FIXTURES / "runtime481"
METADATA_SHA256 = "4dc0d25bc11d1ea15118b433ba34e78f40ae2bfbaa188757e6f67f0a3240266a"
CODE_SHA256 = "48225f3199bf317966d0214588bc45fb49c28c3e7bd510293bb4da7d6aea224b"
BLOCK_HASH = "0x99e1a0637e9fbc3d6ad949a6f5db9e4b411c128809f261d1c6161361d9d7335d"


def decoded(path):
    """The metadata at `path`, decoded by scalecodec with no help from the miner."""
    runtime = RuntimeConfigurationObject(ss58_format=42)
    runtime.update_type_registry(load_type_registry_preset(name="core"))
    metadata = runtime.create_scale_object("MetadataVersioned", data=ScaleBytes(path.read_bytes()))
    metadata.decode()
    runtime.add_portable_registry(metadata)
    return runtime, metadata, metadata.value[1]["V14"]


def test_runtime481_metadata_attribution():
    raw = (FIXTURE / "metadata.scale").read_bytes()
    capture = json.loads((FIXTURE / "capture.json").read_text())
    assert len(raw) == 364065
    assert hashlib.sha256(raw).hexdigest() == capture["metadata_sha256"] == METADATA_SHA256
    assert capture["code_sha256"] == CODE_SHA256
    assert raw[:5] == b"meta\x0e"
    assert capture["height"] == 9320995
    assert capture["block_hash"] == BLOCK_HASH
    assert capture["runtime"]["specVersion"] == 481
    assert capture["runtime"]["transactionVersion"] == 1


@pytest.fixture(scope="module")
def independent():
    return decoded(FIXTURE / "metadata.scale")


def test_runtime481_signing_extensions_are_unchanged_since_479(independent):
    _, _, document = independent
    identifiers = tuple(item["identifier"] for item in document["extrinsic"]["signed_extensions"])
    assert identifiers == BITTENSOR_V11_SIGNED_EXTENSIONS
    earlier = decoded(FIXTURES / "runtime479/metadata.scale")[2]
    assert identifiers == tuple(
        item["identifier"] for item in earlier["extrinsic"]["signed_extensions"]
    )
    assert document["extrinsic"]["version"] == earlier["extrinsic"]["version"] == 4


def test_runtime481_serve_axon_wire_schema(independent):
    _, _, document = independent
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
def test_runtime481_sn37_endpoints_match_independent_and_native_codecs(independent, port):
    runtime, metadata, _ = independent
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

    assert bt.__version__ == "11.0.0"
    native = RuntimeCodec(
        (FIXTURE / "metadata.scale").read_bytes(),
        spec_version=481,
        transaction_version=1,
        spec_name="node-subtensor",
    )
    call = native.compose_call("SubtensorModule", "serve_axon", args)
    assert call.data == expected
    assert native.decode_call(call.data) == decoded_call.value
    data, version, call_hash = axon_serve._validate_planned_serve_axon_call(
        SimpleNamespace(decode_scale=lambda type_name, data: native.decode_call(data)),
        call,
        runtime_pin=481,
        expected_call_args=args,
    )
    assert data == expected and version == 481
    assert call_hash == "0x" + hashlib.blake2b(expected, digest_size=32).hexdigest()


def test_runtime481_serve_axon_explicitly_reviewed():
    assert 481 in axon_serve._REVIEWED_SERVE_AXON_RUNTIME_SPECS
