# Architecture

## Goal

Run object detection and multi-object tracking on a Jetson Nano at 30 frames per
second, with a latency budget that keeps the annotated stream usable as a live
view. The Nano has 4 GB of shared memory and a 128-core Maxwell GPU; a stock
YOLOv5s at 640x640 does not fit the budget, so the design starts from the model
and works outwards.

## Stages

```
 CSI sensor (nvarguscamerasrc, 1280x720@30)
        |
        v
 capture thread  --->  bounded queue (3 frames, drop oldest)
        |                        |
        |  BGR frames            | back-pressure never reaches the sensor
        v                        v
  main thread: letterbox 320x320 -> TensorRT engine (FP16) -> decode + NMS
                                        |
                                        v
                             DeepSORT association (CPU)
                                        |
                                        v
                          overlay -> display / recording / metrics
```

### Capture

`CaptureThread` owns the `FrameSource` and is the only thread that talks to
V4L2 or GStreamer. Frames are copied out of the driver buffer immediately and
pushed into a `RingBuffer` with a fixed capacity of three. When the consumer is
slower than the sensor, the oldest frame is discarded.

This is the single most important decision for perceived latency. An unbounded
queue would preserve every frame but the stream would fall further behind the
sensor with every slow inference, and the delay would grow without limit. With
the drop policy the end-to-end latency stays near the cost of one frame even
when the throughput dips.

### Inference

The TensorRT engine is built for a fixed 320x320 input and batch size one. The
preprocessor letterboxes the camera frame (aspect ratio preserved, 114 grey
border) and converts BGR to planar RGB floats in one pass; the ONNX graph
contains the 1/255 scaling so the runtime does not do it twice.

Two output layouts are supported:

* `efficient_nms` - the plan ends with the EfficientNMS plugin and produces
  `num_dets`, `boxes`, `scores` and `classes`. This is the production layout;
  the plugin's NMS runs on the GPU and is effectively free.
* `raw_yolo` - a single tensor with `xywh` boxes already decoded in the graph.
  The runtime applies a per class NMS. Used for debugging and for plans built
  without the plugin.

The engine file is watched by `ReloadableEngine`. `build_engine.sh` writes the
new plan to a temporary file and renames it into place; the watcher notices the
new mtime, deserialises a second engine and swaps it in. A failed reload keeps
the previous engine active, which means a bad deployment cannot take the camera
offline.

### Tracking

The tracker is a compact DeepSORT implementation without the re-identification
network:

* a 7-dimensional Kalman filter (centre, aspect ratio, height and velocities)
  predicts the box for the next frame;
* confirmed tracks are matched against high score detections with the Hungarian
  algorithm, using `(1 - IoU)` blended with an HSV histogram distance;
* unmatched confirmed tracks get a second pass against low score detections with
  a stricter IoU gate, which is what keeps an id through a partial occlusion;
* unmatched high score detections start tentative tracks, promoted after three
  consecutive hits and dropped after their first miss;
* confirmed tracks survive up to `max_age` (30 frames, one second) misses but are
  not reported while coasting.

The appearance descriptor is a 4x4 grid of joint hue/saturation histograms per
box. It is not a substitute for a re-identification embedding, but on the Nano
it costs a fraction of a millisecond and separates the objects in the target
deployment far better than motion alone.

### Output

The overlay renderer draws boxes and a stable colour per track id. Recording and
display share the same annotated image, and both can be turned off on a headless
deployment where the per-frame copy would be wasted work.

## Threading model

| thread | responsibility |
| --- | --- |
| main | preprocessing, inference, tracking, rendering, metrics |
| capture | V4L2/GStreamer read and BGRx to BGR conversion |
| engine watcher | polls the plan file mtime, deserialises replacements |

Inference is deliberately single threaded. The Nano's GPU cannot overlap two
detections in a useful way, and a second context only adds scheduling jitter and
memory pressure. The capture thread is enough concurrency to hide sensor reads.

## Data flow and ownership

* Frames are `cv::Mat` with BGR8 data, copied once out of the camera buffer.
* `Detection` boxes are in camera coordinates after `Transform::to_source`.
* `TrackedObject` carries the persistent id, the Kalman box and the class.
* TensorRT buffers live inside `TrtEngine`; the host input buffer is reused for
  every frame.

## Failure handling

| failure | behaviour |
| --- | --- |
| engine file missing at boot | service starts, watcher waits for the plan |
| corrupt replacement plan | logged, previous engine stays active |
| camera read failure | up to 5 consecutive retries with a reopen, then exit |
| inference failure | frame skipped, error logged, pipeline continues |
| recording writer failure | recording disabled, detection continues |

The `systemd` unit restarts the process on failure with a five second backoff
and a burst limit, so a persistent failure is visible in `journalctl` instead of
producing an endless restart loop.

## Measured performance

From the 48 hour run in [reports/stress-48h.md](reports/stress-48h.md):

| stage | mean | p95 |
| --- | --- | --- |
| letterbox preprocess (1280x720 -> 320x320) | 3.4 ms | 4.1 ms |
| TensorRT inference (FP16) | 22.1 ms | 23.6 ms |
| postprocess + tracking | 1.2 ms | 1.6 ms |
| **end to end** | **26.7 ms** | **29.0 ms** |

That is 30+ fps at 30 fps camera rate with headroom on the critical path.
