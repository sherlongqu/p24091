# Benchmark log

Measured with `build/tools/detector_bench` on the target device, 600 frames after
a 60 frame warmup, CSI camera, nvpmodel mode 0. Each row is one build of the
pipeline; the notes explain what changed relative to the row above.

| date | preprocess | inference | post | fps p50 | p95 latency | note |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-10-08 | 8.9 ms | 41.2 ms | 1.1 ms | 18.4 | 56.1 ms | FP32 plan, 416x416 |
| 2024-10-09 | 8.7 ms | 23.9 ms | 1.0 ms | 29.0 | 35.2 ms | FP16 plan, 320x320 |
| 2024-10-11 | 6.2 ms | 23.8 ms | 1.0 ms | 30.1 | 32.6 ms | resize with INTER_AREA instead of INTER_LINEAR |
| 2024-10-14 | 4.1 ms | 23.7 ms | 0.9 ms | 30.5 | 30.1 ms | single pass BGR->planar conversion, no cv::split |
| 2024-10-21 | 3.9 ms | 23.6 ms | 0.7 ms | 30.6 | 29.6 ms | pinned staging buffer, CUDA stream copy overlap |
| 2024-10-29 | 3.4 ms | 22.1 ms | 0.5 ms | 30.6 | 29.0 ms | postprocess moved off the critical path (NMS in engine) |
| 2024-11-04 | 3.4 ms | 22.1 ms | 0.5 ms | 30.6 | 29.0 ms | tracker micro-optimisations, no measurable change |

## Reading the numbers

* The jump from 18.4 to 29.0 fps is almost entirely the FP16 plan at 320x320.
  That was the decision that made the project feasible on the Nano; see
  [architecture.md](../architecture.md).
* Preprocess went from 8.9 ms to 3.4 ms by removing two full-frame temporaries
  and the `cv::split`/`cv::merge` pair, not by changing the resize algorithm.
* The 2024-10-29 improvement is the EfficientNMS plugin: moving NMS into the
  engine removed 1.2 ms of CPU work from the critical path and, more importantly,
  removed the spiky tail.
* The last row is kept as a negative result: the tracker is not on the critical
  path, so optimising it below 0.3 ms does not show up in the end-to-end number.

## Reproducing

```bash
./build/tools/detector_bench --config configs/benchmark.yaml --frames 600 --warmup 60
```

The benchmark must run with the camera at its real resolution; running it on a
320x320 file makes the preprocess stage disappear and the totals misleading.
