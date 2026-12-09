# Runtime 499 Axon serving evidence

OnFinality and the OpenTensor archive each corroborated the finalized Finney block
at height 9,687,296. They agreed on the metadata, runtime code and full runtime version.
The on-chain code SHA-256 matches the Wasm asset in the upstream
[runtime 499 release](https://github.com/RaoFoundation/subtensor/releases/tag/v499).

The miner tests check the ServeAxon call index and field layout, the extrinsic format
and signed extensions, and the exact endpoint bytes through both SCALE decoders.
This review covers Axon serving. Funding keeps its existing exact runtime policies.
