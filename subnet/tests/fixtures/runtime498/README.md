# Runtime 498 Axon serving evidence

The finalized Finney capture and metadata are from v5's corroborated runtime 498
discovery review. The capture identifies the runtime, the finalized block and the
hashes agreed by the Finney and archive RPCs.

The miner tests independently compare the ServeAxon index, call layout, extrinsic
format and signed extensions with 497. They check the exact encoded call through
both SCALE decoders and the existing SDK11 miner call validator. No wallet or
signed transaction is needed. WT and Gamma funding keep their existing runtime
policies.
