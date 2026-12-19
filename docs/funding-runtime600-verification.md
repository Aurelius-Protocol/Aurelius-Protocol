# Runtime600 serving and funding client verification

The public miner admits runtime600 at transaction version 3: `aurelius-miner serve` for the
ServeAxon call, and `aurelius-miner fund` using the exact reviewed metadata SHA256 and `:code`
storage BLAKE2b-256 hash. The earlier funding profiles remain available, each at the
transaction version it was reviewed at.

Finney moved on from 509 to 600 at block 9,751,811 on 2026-12-18, about 20:37Z, keeping
transaction version 3. What a signer encodes is declared by that version, so 600 signs what 502
introduced and 508 and 509 kept: the signed-extension list with `CheckPqBinding` before
`CheckMetadataHash`, in an extrinsic of format 4. Between 509 and 600 nothing in the metadata
moved: the two differ in two bytes alone, the spec number inside the `system` pallet's `Version`
constant, and each of the thirty runtime APIs keeps its version. Upstream, the release makes one
change under that version bump, rescaling credited-flow ranking by the square root of the
subnet's TAO reserve, which touches no call, type or signed extension.

On 2026-12-18 the following was read from Finney, with no wallet loaded:

- The OpenTensor archive and OnFinality each read the same finalized block, 9752297,
  `0x5e936a17e249e42d0a78eacb39293d85bdd631658a7f7805155f414a741b5d48`. They agreed on the
  metadata (476,583 bytes, SHA256 `92f6e873…`), the runtime code (3,447,583 bytes, SHA256
  `628afc39…`) and its `:code` storage hash, and on the full version, 600 at 3. The code's
  SHA256 is also the digest GitHub records for the `subtensor.wasm` asset of the upstream
  [v600 release](https://github.com/RaoFoundation/subtensor/releases/tag/v600).
- The observations are retained in `subnet/tests/fixtures/runtime600/`.

The tests compare 600 with 509, the last runtime reviewed before it, through an independent
SCALE codec and the SDK's:

- The two metadata differ in two bytes alone, the spec number; every call, constant and type is
  509's.
- The ServeAxon call index, field order and types, and the exact endpoint bytes, are the same
  as at 509; the signed extensions are 502's list, and the extrinsic version is 4.
- The treasury-bound `transfer_stake` bytes and the `spend_gamma` bytes match both codecs, and
  the mortal signing payload carries 600 and 3 in its signed data.
- On every reviewed funding runtime the exact code, metadata, transaction version and genesis
  are still required; a chain, a retained intent or a server naming another runtime or version
  is refused. A prepared transfer missing `CheckPqBinding` is refused before the wallet unlocks.
  Runtimes 506 and 507 at version 3 are refused as unreviewed, and so are the next ones.

The client requires Central's executable funding terms to name the same finalized runtime and
transaction version before wallet unlock; terms naming another version, and unknown identities,
still refuse. A chain inclusion or a refund-related balance increase cannot establish purchase
credit: only the exact signed Central deposit receipt can do so. Central admits the runtime only
when the signed runtime catalog carries a `deposit_decode` admission for its exact identity.

`.env.example` pins 600 and 3. `fund --method gamma` is unchanged and remains reviewed for its
own runtimes.

No endpoint was published, alpha transfer signed or chain mutation submitted during these
checks. This does not claim a real purchase or a PyPI release.
