# Gamma hotkey purchase protocol v2

The public miner uses this contract on reviewed Finney runtimes 497 and 498, transaction version 2. Central must
deploy the policy, purchase, binding and status endpoints before this route is available. The
scope is SN37 and the Bittensor mainnet genesis
`0x2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03`.

The Gamma deposit hotkey signs one fee-free `SubtensorModule.spend_gamma(service, netuid, amount)`.
Its coldkey retains ownership and controls minting and daily caps. The registered miner hotkey
authenticates requests for its own WT account. These three keys and the service hotkey are
distinct. The chain call does not carry a Central intent reference.

## Encoding and trust

All paths below are relative to `/api/miner/funding/gamma/v2`. Envelope keys are exactly
`body` and `signature_hex`. Sign the bytes
`ASCII(domain) || 0x00 || App-F canonical JSON(body)`, using the existing Aurelius App-F
canonical encoder. Public addresses are canonical SS58-42. Signatures are lowercase hex
without `0x`. Intent IDs, request IDs, auth nonces, policy digests and Ed25519 public keys
are 32 bytes in lowercase hex without `0x`. Chain hashes use the `0x` prefix. Gamma
amounts are integer atoms at 10⁹ atoms per Gamma. WT amounts and block coordinates are
integers. Validity block coordinates are inclusive. Fields in each shape are required.

| Document | Signature domain | Signer |
| --- | --- | --- |
| Policy | `aurelius/gamma_hotkey_policy/v2` | Config Ed25519 key trusted by the miner |
| Quote and status request | `aurelius/gamma_hotkey_auth/v2` | Registered mining SR25519 hotkey |
| Quote | `aurelius/gamma_hotkey_quote/v2` | Ed25519 quote key named by the policy |
| Transaction binding request | `aurelius/gamma_hotkey_bind/v2` | Gamma deposit SR25519 hotkey |
| Transaction binding acknowledgment | `aurelius/gamma_hotkey_bound/v2` | Policy quote key |
| Credited receipt | `aurelius/gamma_hotkey_receipt/v2` | Policy quote key |

## Endpoints

### GET /policy

Return `{"status":"available","policy":<signed policy envelope>}` or
`{"status":"unavailable","reason":"purchase_policy_unselected"}` with the applicable reason.
The policy body has these fields.

- `genesis_hash`, `netuid`, `spec_version`, `transaction_version`
- `service_hotkey`, `quote_pubkey`
- `valid_from_block`, `valid_until_block`
- `packs` mapping a pack ID matching `[a-z0-9][a-z0-9_-]{0,63}` to
  `{"gamma_atoms": integer, "work_tokens": integer}`. Publish at most 64 packs.
  Each pack costs at least 100,000,000 atoms and credits at least one WT.

Serve an available policy when the reviewed Gamma runtime, observer and selected
on-chain service are operational. `policy_sha256` is lowercase SHA-256 of the canonical
policy body without the domain prefix or envelope.

### POST /intents

The signed request body has `action: "quote"`, `miner_hotkey`, `nonce`, `timestamp` (Unix
seconds) and `request` (an object with `request_id`, `deposit_hotkey`, `policy_sha256`, `pack`).
Verify the request signature and reject replays and requests outside a 60-second freshness
window. Resolve the registered miner's coldkey and prove it owns the Gamma deposit on the same
finalized chain. Verify the pack and service. Apply account-scoped limits. A fresh authenticated
retry with the same `(miner_hotkey, request_id)` and request fields returns the exact original
signed quote. Reusing that ID for different fields refuses.

Return the signed quote envelope directly. Its body has `intent_id`, `request_id`,
`policy_sha256`, `miner_hotkey`, `coldkey`, `deposit_hotkey`, `pack`, `service_hotkey`,
`gamma_atoms`, `work_tokens`, `valid_from_block`, `valid_until_block`. Quote validity must
sit inside the policy's validity and allow the default 64-block mortal era plus time for setup
and binding. Keep at most one open payment intent for the same deposit and service until it
settles or finalized observation covers its expiry.

### POST /bind

The submitted envelope is signed by the deposit hotkey and its body has exactly
`action: "bind"`, `intent_id`, `tx_hash`, `deposit_hotkey`, `era_start_block`,
`era_end_block`. The hash is BLAKE2b-256 of the exact full signed extrinsic bytes, including
the SCALE compact length prefix. The miner sends only the hash and a separate proof of deposit
hotkey control. It keeps the broadcastable extrinsic local.

Verify the signature, quoted deposit and active intent. Require the era range inside the quote
window and time left to submit. Atomically bind the hash to the intent once, with global
uniqueness per genesis. A repeated identical binding returns the original acknowledgment.
Reject a second hash for the intent and a hash bound to a different intent. Return the signed
binding acknowledgment with exactly the same body. The miner verifies it before broadcasting.

### POST /status

The signed request body has `action: "status"`, `miner_hotkey`, `nonce`, `timestamp` and
`request: {"intent_id": …}`. Apply the same own-account and replay checks. Return
`{"status":"pending"}`, `{"status":"expired"}` or
`{"status":"credited","receipt":<signed receipt envelope>}`. Report expiry after the complete
finalized era has been observed without accepted settlement. Return the same receipt on retry.

The receipt body has `intent_id`, `tx_hash`, `miner_hotkey`, `coldkey`, `deposit_hotkey`,
`service_hotkey`, `gamma_atoms`, `work_tokens`, `block_number`, `block_hash`,
`extrinsic_index`, `event_index`. The last two fields are zero-based indices in the finalized
block body and its full event vector. Keep historical policy signer authority available for
outstanding and credited intents.

## Settlement and rollout

- Register the intended Aurelius service hotkey on SN37 with its public service URL
  using the subnet owner or eligible validator authority. Publish a signed pack covering
  one 10-WT Qwen entry. Treat the pack price and wallet operations as operator decisions.
- Review and pin the policy runtime and its exact execution metadata and code. Use 498/2 for current Finney purchases. Update the Gamma
  observer and settlement verifier for the new call and `GammaSpent {netuid, hotkey, service,
  amount}` event. Use the execution parent's runtime and independent finalized-chain evidence.
  Verify the deposit and miner belong to the quote's coldkey. Bind the exact transaction hash,
  direct deposit signature, service, subnet, amount, era and successful event phase. A balance
  delta or matching tuple alone is insufficient to settle an intent.
- In one transaction, consume the intent and hash, deduplicate the finalized event by chain,
  block hash and indices, post the real ledger deposit and persist the signed receipt. Preserve
  unmatched, late, duplicate or ambiguous evidence for reconciliation without issuing credit.
  Route old 490 evidence through its historical verifier.
- Qualify on staging with shared wire fixtures, crash and replay coverage, wrong miner or
  service and runtime drift cases. Then prove one live Gamma deposit-hotkey spend credits
  exactly the quoted WT and one Qwen attempt charges exactly 10 real WT. Keep availability
  closed until the observer, registration, signed policy and deployed endpoints pass.
