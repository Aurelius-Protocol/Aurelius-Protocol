# Runtime508 serving and funding client verification

Runtime 509 has been reviewed since this was written: the pins and the refused set it names are
history, and the current ones are in [the 509 record](funding-runtime509-verification.md).

The public miner admits runtime508 at transaction version 3: `aurelius-miner serve` for the
ServeAxon call, and `aurelius-miner fund` using the exact reviewed metadata SHA256 and `:code`
storage BLAKE2b-256 hash. The earlier funding profiles remain available, each at the
transaction version it was reviewed at.

Finney moved on from 502 to 506 and 507 on 2026-12-15 and to 508 on 2026-12-16, keeping
transaction version 3 each time. What a signer encodes is declared by that version, so 508
signs what 502 introduced: the signed-extension list with `CheckPqBinding` before
`CheckMetadataHash`, in an extrinsic of format 4. The miner now selects that list by the
transaction version a reviewed runtime carries rather than by its spec version. Runtimes 506
and 507 were never reviewed here and are refused.

On 2026-12-17 the following was read from Finney, with no wallet loaded:

- The OpenTensor archive and OnFinality each read the same finalized block, 9744774,
  `0x106027221a27556f0c2c04238b2f36bc152726e3ccdb089ae663ec54c85516d9`. They agreed on the
  metadata (471,040 bytes, SHA256 `c2a19628…`), the runtime code (3,415,256 bytes, SHA256
  `bfdc937d…`) and its `:code` storage hash, and on the full version, 508 at 3. The code's
  SHA256 is also the digest of the `subtensor.wasm` asset of the upstream
  [v508 release](https://github.com/RaoFoundation/subtensor/releases/tag/v508).
- The observations are retained in `subnet/tests/fixtures/runtime508/`.

The tests compare 508 with 502, the last runtime reviewed before it, through an independent
SCALE codec and the SDK's:

- The ServeAxon call index, field order and types, and the exact endpoint bytes, are the same
  as at 497, 498 and 499; the signed extensions are 502's list, and the extrinsic version is 4.
- The treasury-bound `transfer_stake` bytes and the `spend_gamma` bytes match both codecs, and
  the mortal signing payload carries 508 and 3 in its signed data.
- On every reviewed funding runtime the exact code, metadata, transaction version and genesis
  are still required; a chain, a retained intent or a server naming another runtime or version
  is refused. A prepared transfer missing `CheckPqBinding` is refused before the wallet unlocks.
  Runtimes 507 and 509 at version 3 are refused as unreviewed.

The client requires Central's executable funding terms to name the same finalized runtime and
transaction version before wallet unlock; terms naming another version, and unknown identities,
still refuse. A chain inclusion or a refund-related balance increase cannot establish purchase
credit: only the exact signed Central deposit receipt can do so. Central admits the runtime only
when the signed runtime catalog carries a `deposit_decode` admission for its exact identity.

`.env.example` pins 508 and 3. `fund --method gamma` is unchanged and remains reviewed for its
own runtimes.

No endpoint was published, alpha transfer signed or chain mutation submitted during these
checks. This does not claim a real purchase or a PyPI release.
