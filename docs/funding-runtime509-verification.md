# Runtime509 serving and funding client verification

Runtime 600 has been reviewed since this was written: the pins and the refused set it names are
history, and the current ones are in [the 600 record](funding-runtime600-verification.md).

The public miner admits runtime509 at transaction version 3: `aurelius-miner serve` for the
ServeAxon call, and `aurelius-miner fund` using the exact reviewed metadata SHA256 and `:code`
storage BLAKE2b-256 hash. The earlier funding profiles remain available, each at the
transaction version it was reviewed at.

Finney moved on from 508 to 509 at block 9,750,433 on 2026-12-18, keeping transaction version
3. What a signer encodes is declared by that version, so 509 signs what 502 introduced and 508
kept: the signed-extension list with `CheckPqBinding` before `CheckMetadataHash`, in an
extrinsic of format 4. Of the thirty runtime APIs one changed between the two, `SubnetInfoRuntimeApi`,
which grew from version 4 to 5 by five added methods; no call and no signed extension moved.

On 2026-12-18 the following was read from Finney, with no wallet loaded:

- The OpenTensor archive and OnFinality each read the same finalized block, 9750673,
  `0x5d02d2a8507c4012d8aa079fd61ef0799005a7b978ea85a0e6541dc9ea763daf`. They agreed on the
  metadata (476,583 bytes, SHA256 `1023f28c…`), the runtime code (3,452,722 bytes, SHA256
  `947874af…`) and its `:code` storage hash, and on the full version, 509 at 3. The code's
  SHA256 is also the digest GitHub records for the `subtensor.wasm` asset of the upstream
  [v509 release](https://github.com/RaoFoundation/subtensor/releases/tag/v509).
- The observations are retained in `subnet/tests/fixtures/runtime509/`.

The tests compare 509 with 508, the last runtime reviewed before it, through an independent
SCALE codec and the SDK's:

- The ServeAxon call index, field order and types, and the exact endpoint bytes, are the same
  as at 508; the signed extensions are 502's list, and the extrinsic version is 4.
- The treasury-bound `transfer_stake` bytes and the `spend_gamma` bytes match both codecs, and
  the mortal signing payload carries 509 and 3 in its signed data.
- On every reviewed funding runtime the exact code, metadata, transaction version and genesis
  are still required; a chain, a retained intent or a server naming another runtime or version
  is refused. A prepared transfer missing `CheckPqBinding` is refused before the wallet unlocks.
  Runtimes 506 and 507 at version 3 are refused as unreviewed, and so is the next one.

The client requires Central's executable funding terms to name the same finalized runtime and
transaction version before wallet unlock; terms naming another version, and unknown identities,
still refuse. A chain inclusion or a refund-related balance increase cannot establish purchase
credit: only the exact signed Central deposit receipt can do so. Central admits the runtime only
when the signed runtime catalog carries a `deposit_decode` admission for its exact identity.

`.env.example` pins 509 and 3. `fund --method gamma` is unchanged and remains reviewed for its
own runtimes.

No endpoint was published, alpha transfer signed or chain mutation submitted during these
checks. This does not claim a real purchase or a PyPI release.
