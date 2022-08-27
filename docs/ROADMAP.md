# Roadmap

What is intentionally not in the repository yet, in rough priority order.

## Next

- **INT8 calibration.** The FP16 plan fits the budget, but an INT8 plan would
  free another 6-8 ms. Needs a calibration set from the deployment scenes and a
  per-layer accuracy check before it can replace the current default.
- **Multi-camera support.** The CSI and USB pipeline can already run
  concurrently; the tracker assumes a single frame stream, so the id space needs
  to be partitioned by source.
- **Recording without re-encoding.** The current writer decodes back to BGR and
  re-encodes; on the Nano that costs about 2 ms per frame at 720p. A GStreamer
  tee into `nvjpegenc`/`x264enc` would avoid the round trip.

## Known limitations

- **Single class by default.** The person detector was the deployment target;
  the 80 class COCO head runs but the tracker thresholds were tuned for people.
- **Appearance descriptor is colour based.** Two people in identical clothing
  are separated by motion only. A small re-identification embedding (for example
  a 128-d MobileNet feature) would fix this at a measurable cost.
- **No ground truth evaluation.** Id switches are counted with a synthetic
  simulation and by eye on recorded clips; there is no MOTA/MOTP harness yet.
- **Plan is not portable.** TensorRT plans must be rebuilt on the device; the
  repository ships the builder, not the binary.

## Ideas parked

- TensorRT timing cache shared between builds to cut rebuild time.
- A `--replay` mode that runs a clip as fast as possible with a virtual clock,
  for tracker regression tests in CI.
- Exporting the tracker state as JSON for offline analysis of recorded runs.
