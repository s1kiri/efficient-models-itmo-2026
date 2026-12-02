# Matched Mac / iPhone control, 2026-12-01

This experiment runs the exact `artifacts/mobile/fp32.pte` and `int8.pte` used in the retained iPhone session, with identical held-out `.f32` inputs. Both INT8 executions use the same per-channel weights and XNNPACK graph. No re-export or recalibration occurred.

- MacBook Air M5, macOS 26.6.2, Apple Silicon. ExecuTorch 1.5.1 Apple macOS libraries / XNNPACK CPU.
- Swift `-O` (Release). Shared iOS `ExperimentRunner.swift` and `ExperimentProfile.swift`, including the same synchronous forward and output-release timer. CSV serialization needed explicit string types for compiler compatibility, with no change to inference or timing.
- Three fresh processes, five warmups per variant, 60 paired calls per variant per process, alternating variant order over two held-out inputs. Aggregate: 180 measured calls per variant. Quality/rendering occurs after timing.
- Runtime default thread policy, matching the API used by iPhone. Actual thread counts were not recorded. Different devices/platform kernels remain part of the comparison.
- Low Power Mode off; every recorded thermal state nominal.

| Variant | Aggregate p50, ms | Aggregate p95, ms |
| --- | ---: | ---: |
| FP32 | 313.8087705 | 339.468584 |
| INT8 | 289.4205625 | 304.083292 |

Median ratio: 1.084266x; latency reduction: 7.771678%. iPhone, one retained session: 230.1075625 / 201.496271 ms (FP32 / INT8). These are configuration measurements, not isolated processor ratings.

Each `repeat-N/` retains `report.json`, matching `measurements.csv`, and original PNG previews of both held-out inputs/outputs. `runtime.json` records the build command, source/library/binary hashes, manifest and report hashes. Per-process FP32 medians: 313.9997295 / 313.755042 / 313.9045205 ms; INT8: 289.0173125 / 289.747458 / 289.5505205 ms.

Mac quality matches iPhone to displayed precision on both inputs: coffee MAE255 4.076729 / PSNR 33.560049 dB; motorcycle 4.853152 / 32.197906 dB.

The 12-scene A/B votes and operator profile retained elsewhere evaluate the earlier **QNNPACK per-tensor** experiment. They do not evaluate this per-channel XNNPACK pair.

Validate with `python3 scripts/analyze_results.py`. Repeat on a Mac with `python3 scripts/run_mac_xnnpack.py --output runs/mac-xnnpack-new`. Existing results are never overwritten. The script downloads the runtime using the iOS package's pinned URLs and archive checksums if the local cache is absent.
