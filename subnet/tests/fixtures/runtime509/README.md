# Runtime 509 Axon serving and funding evidence

The OpenTensor archive and OnFinality each read the same finalized Finney block, at height
9,750,673. They agreed on the metadata, the runtime code, its `:code` storage hash and the
full runtime version: 509 at transaction version 3. The on-chain code SHA-256 is also the
digest GitHub records for the `subtensor.wasm` asset in the upstream
[runtime 509 release](https://github.com/RaoFoundation/subtensor/releases/tag/v509).

The miner tests compare 509 with 508, the last runtime reviewed before it: the ServeAxon call
index and field layout, the extrinsic format and the signed extensions (502's list, which both
keep at transaction version 3), and the exact endpoint bytes through both SCALE decoders. For
funding they check the `transfer_stake` bytes through both codecs and the mortal signing
payload at transaction version 3. No publication or transfer was submitted when this evidence
was collected.
