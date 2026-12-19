# Runtime 600 Axon serving and funding evidence

The OpenTensor archive and OnFinality each read the same finalized Finney block, at height
9,752,297. They agreed on the metadata, the runtime code, its `:code` storage hash and the
full runtime version: 600 at transaction version 3. The on-chain code SHA-256 is also the
digest GitHub records for the `subtensor.wasm` asset in the upstream
[runtime 600 release](https://github.com/RaoFoundation/subtensor/releases/tag/v600).

The miner tests compare 600 with 509, the last runtime reviewed before it. The two metadata
differ in two bytes alone, the spec number inside the `system` pallet's `Version` constant, so
the ServeAxon call index and field layout, the extrinsic format and the signed extensions are
502's list, which every runtime since has kept at transaction version 3, and the exact endpoint
bytes are the same through both SCALE decoders. For funding they check the `transfer_stake`
bytes through both codecs and the mortal signing payload at transaction version 3. No
publication or transfer was submitted when this evidence was collected.
