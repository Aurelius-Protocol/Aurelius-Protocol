# Runtime 508 Axon serving and funding evidence

The OpenTensor archive and OnFinality each read the same finalized Finney block, at height
9,744,774. They agreed on the metadata, the runtime code, its `:code` storage hash and the
full runtime version: 508 at transaction version 3. The on-chain code SHA-256 is also the
digest of the `subtensor.wasm` asset in the upstream
[runtime 508 release](https://github.com/RaoFoundation/subtensor/releases/tag/v508).

The miner tests check the ServeAxon call index and field layout, the extrinsic format and
the signed extensions (502's list, selected by the transaction version), and the exact
endpoint bytes through both SCALE decoders. For funding they check the `transfer_stake`
bytes through both codecs and the mortal signing payload at transaction version 3. No
publication or transfer was submitted when this evidence was collected.
