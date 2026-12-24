# Finney 602 Axon serving

At finalized height 9,792,375, OpenTensor archive and OnFinality returned
identical metadata and agreed on the runtime version, Wasm digest and code
storage hash. This capture is for serving only. The metadata changed since
600. The tests decode the ServeAxon fields, compare the extension list and
check the exact endpoint bytes at ports 8091 and 30137 through two codecs.
No live transaction was signed or submitted. Runtime 601 remains unreviewed.
