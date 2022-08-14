# Tuning

The defaults in `configs/default.yaml` are the values from the 48 hour run.
This document explains what each group controls and how to move it safely.

## Model

| key | effect |
| --- | --- |
| `input_width` / `input_height` | must match the plan. 320 is the sweet spot for YOLO-Fastest on the Nano; 416 costs about 12 ms more per frame for a small accuracy gain. |
| `score_threshold` | detections below this are discarded before NMS. Lower it only together with the tracker's `low_score_threshold`. |
| `nms_iou_threshold` | 0.45 works for people; dense crowds need 0.5-0.6 to avoid merging neighbours. |
| `max_detections` | the NMS plugin caps its output at this number; 100 is far above what the tracker can keep alive. |
| `layout` | must match how the plan was exported (`efficient_nms` or `raw_yolo`). A mismatch shows up as zero detections. |
| `fp16` | only used by `engine_builder`. Keep it on: INT8 calibration was not reliable for this model on the Nano. |

## Camera

| key | effect |
| --- | --- |
| `source` | `csi://0` for the sensor, `v4l2:///dev/video0` for USB, `file://` for clips. |
| `width` / `height` | the letterbox cost scales with this. 1280x720 is the largest mode that still leaves 3-4 ms of headroom. |
| `fps` | the sensor mode; requesting 60 fps on the IMX219 drops the resolution. |
| `pixel_format` | `UYVY` for CSI, `MJPG` for most USB cameras (lower USB bandwidth, more CPU decode). |
| `buffer_count` | V4L2 queue depth passed to the driver; 4 is the driver default and enough. |

## Tracker

The two score bands are the main tuning surface.

```
score >= high_score_threshold (0.50)        can start and continue tracks
low_score_threshold <= score < 0.50 (0.10)  can only continue an existing track
score < low_score_threshold                 ignored
```

* Raising `high_score_threshold` reduces false tracks but drops weak objects.
* Lowering `new_track_threshold` starts tracks on weaker boxes; expect more
  short-lived ids.
* `max_age` trades id continuity against ghost tracks: 30 frames (1 s at 30 fps)
  suits a person walking behind a pole, 45 is better for slow occlusions but any
  id that dies slowly keeps a stale box in the trajectory rendering.
* `n_init` is the number of consecutive hits before a track is reported. Three
  is the minimum that stopped one-frame detector noise from producing ids.
* `appearance_weight` blends the histogram distance into the cost. At 0.4 a
  colour change (jacket taken off) can still be bridged by motion; above 0.6 the
  tracker starts to prefer appearance over IoU and can jump between people.
* `appearance_threshold` is a hard gate on the appearance distance. Raise it if
  ids switch between similarly dressed people, lower it if ids are lost when the
  lighting changes.
* `enable_low_score_association` is what keeps ids through partial occlusion.
  Disable it only when the detector produces many spurious low score boxes.

## Runtime

| key | effect |
| --- | --- |
| `capture_queue_size` | frames of back-pressure. 3 is about 100 ms of buffer at 30 fps; larger values add latency instead of throughput. |
| `run_seconds` | 0 means run until terminated; the stress harness sets it explicitly. |
| `warmup_frames` | samples excluded from the first metric print; TensorRT and the camera both need a few frames to settle. |
| `enable_hot_reload` | watch the plan file. Disable for benchmarks to remove the polling thread. |
| `metrics_interval_ms` | how often the application prints the rolling summary line. |

## Benchmarking changes

Always benchmark with the camera at its real resolution and with
`--no-hot-reload`, and run at least 300 frames after a 30 frame warmup:

```bash
./build/tools/detector_bench --config configs/benchmark.yaml --frames 600 --warmup 60
```

Compare p95, not the mean: a change that improves the average but adds a tail is
a regression for a live stream. The measurement to beat is the 48 hour run:

| metric | value |
| --- | --- |
| mean fps | 30.6 |
| p5 fps | 29.1 |
| end-to-end p95 | 29.0 ms |
| inference mean | 22.1 ms |

## Diagnostic recipes

**fps drops after a while.** Check `tegrastats` for a RAM rise (`watch -n1 'free -m'`).
A slow leak usually comes from a Mat that was not released; the pipeline reuses
buffers, so a leak points at a recently added stage.

**ids switch when two people cross.** Raise `appearance_weight` to 0.5 and
`appearance_threshold` to 0.4, and check that `enable_appearance` is on. If the
switch persists, the histogram is too coarse for the scene; reduce
`HistogramAppearanceExtractor::Options::grid` to 2 to make it more global.

**boxes flicker on and off.** The detector is borderline at
`score_threshold`; lower it to 0.30 and raise `new_track_threshold` so tentative
tracks still need a confident box.

**first frames after start are slow.** `edgevision-perf.service` must have run
before the pipeline; check `systemctl status edgevision-perf`.
