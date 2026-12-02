# Exploratory execution diagnostics, 2026-12-01

The primary benchmark remains in `mac-xnnpack/`. These are short exploratory controls on the same Mac, same PTE pair, same inputs, Release Swift runner and 5 warmups, but only 20 paired calls per variant. The runtime default pool was directly queried as 10 threads. The source and raw JSON/CSV are retained here.

The thread sweep ran 10 (default), 4, 2 and 1 threads, sequentially. Four threads improved latency modestly; it did not close the gap with iPhone. A second pair requested userInitiated vs default Swift task priority with 10 threads, recording actor QoS 25 vs 21. Raising priority did not remove the gap either. Background work, clock behavior and temporal drift were not independently controlled, so single-process differences must not be interpreted as clean causal estimates or used to select a best final result.

The pool is initialized by the diagnostic bridge before loading models. Priority controls also set the caller QoS before pool creation. These conditions differ from the primary CLI. See `diagnostics.json` for limitations and logs for actual counts/QoS.

Conclusion: the earlier PyTorch and new XNNPACK runs differ in runtime and threading. The exact cause of the cross-device XNNPACK gap has not been established. Operator profiling and core/clock measurements are still needed. Do not attribute it solely to thread count, scheduling, GroupNorm, or processor capabilities.

The `source/` directory retains diagnostic build scripts and upstream ExecuTorch v1.5.1 headers/sources with their license notices. Build scripts describe the session cache layout; this directory is a provenance snapshot, not an installed benchmark package.
