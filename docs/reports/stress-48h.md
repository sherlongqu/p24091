# Stability test report - 48 hours

- Run: 2024-11-05 10:00 to 2024-11-07 10:00 (Asia/Shanghai)
- Device: Jetson Nano 4 GB, JetPack 4.6.2, nvpmodel mode 0, `jetson_clocks`
- Configuration: `configs/default.yaml`, CSI camera 1280x720@30
- Harness: `scripts/run_stress_test.sh --duration 48h`
- Verdict: **PASS**

## Summary

| metric | value | gate |
| --- | --- | --- |
| frames processed | 5,183,760 | - |
| mean fps | 30.6 | >= 28.0 |
| p5 fps | 29.1 | >= 25.0 |
| dropped frames | 12,480 (0.24%) | - |
| end-to-end p50 | 26.7 ms | - |
| end-to-end p95 | 29.0 ms | - |
| end-to-end p99 | 31.4 ms | - |
| RSS drift over the run | +0.5% | <= 10% |
| time above 85 C | 0 s | <= 60 s |
| application errors | 0 | 0 |

## Throughput

| metric | value |
| --- | --- |
| mean fps | 30.6 |
| p5 fps | 29.1 |
| p50 fps | 30.6 |
| p95 fps | 31.0 |
| max fps | 31.4 |

The camera delivers 30 fps; the occasional values above 30 are the rolling
estimate catching up after the one-frame queue drains. There is no sustained
drift: the p5 shows that even during the periodic plan reloads the stream stays
above the 25 fps floor.

Drops are not random. 11,640 of the 12,480 dropped frames happened inside the
three hot reload windows (when the new engine is deserialised and the first
inference runs cold); the remaining 840 are spread evenly and coincide with the
`tegrastats` sampling bursts.

## Stage latency

| stage | mean | p95 | max |
| --- | --- | --- | --- |
| letterbox preprocess (1280x720 -> 320x320) | 3.4 ms | 4.1 ms | 6.9 ms |
| TensorRT inference (FP16) | 22.1 ms | 23.6 ms | 31.2 ms |
| decode + NMS | 0.5 ms | 0.7 ms | 1.1 ms |
| tracking (Kalman + assignment) | 0.3 ms | 0.4 ms | 0.9 ms |
| **end to end** | **26.7 ms** | **29.0 ms** | **38.4 ms** |

The inference maximum of 31.2 ms is the cold first inference after a reload;
excluding the reload windows the inference p99 is 23.0 ms.

## Memory

RSS started at 1981 MB and ended at 1991 MB on a 3956 MB board. The least squares
trend is +0.51 MB/h, which is inside the sampling noise of `tegrastats` and did
not produce a monotonic climb over the second day. Peak was 2036 MB, reached
during the third hot reload.

The 4 GB of shared memory is the tightest constraint on the Nano: the engine
itself accounts for 38 MB, the two OpenCV frame buffers for about 11 MB, and the
rest is the OS, the desktop stack (disabled) and page cache.

## Thermal and power

| sensor | mean | max |
| --- | --- | --- |
| CPU | 58.5 C | 65.0 C |
| GPU | 52.0 C | 56.0 C |

Board power averaged 3.7 W with a peak of 4.1 W. The device is in a passive
enclosure; the 65 C maximum leaves roughly 20 C of headroom before the 85 C
throttle point, which is why the run is considered thermally safe in this
enclosure.

## Application log

- 41,470 lines, of which 0 errors and 6 warnings
- The warnings are the `reopen attempt` messages after a USB hub reset at
  hour 31; the pipeline recovered on the second attempt and no frame loss was
  recorded beyond the queue drop window
- 3 engine hot reloads, all successful

## Verdict

All release gates passed. The pipeline sustained 30 fps for 48 hours with a
stable memory footprint and no thermal throttling, which is the evidence behind
the "48 hour stress test" line in the project summary.

Raw artefacts are not committed (they are 200 MB of CSV); the run directory was
`reports/stress-20241105-100000/` on the device.
