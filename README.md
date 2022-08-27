# edgevision

Real-time object detection and tracking on the Jetson Nano.

`edgevision` turns a CSI camera stream into annotated bounding boxes with stable
track ids. A lightweight YOLO-Fastest network runs through TensorRT on the
Jetson GPU, a compact DeepSORT tracker associates detections between frames, and
the capture stage lives on its own thread so inference never blocks the sensor.
The pipeline sustains **30+ FPS at 1280x720** on a stock Nano 4 GB and survived a
**48 hour** continuous run without a memory leak or thermal throttling.

```
  CSI camera 30 fps
        |
        v
  capture thread  -- bounded queue (drop oldest) -->  main thread
                                                          |
                                          letterbox 320x320
                                                          |
                                          TensorRT FP16 engine
                                                          |
                                          decode + NMS (GPU)
                                                          |
                                          DeepSORT (Kalman + Hungarian)
                                                          |
                                     overlay -> display / recording / metrics
```

## Highlights

* **Edge-first inference.** A 320x320 FP16 TensorRT plan built on the device by
  a C++ ONNX builder; 22 ms mean inference including the CUDA copies.
* **Latency-oriented threading.** Capture runs on its own thread into a
  three-slot ring buffer. When the consumer falls behind, the oldest frame is
  dropped so the live view never drifts away from the sensor.
* **Tracking that survives occlusion.** Kalman prediction, optimal assignment,
  a second association pass for low score detections and a cheap spatially aware
  HSV descriptor that keeps ids stable while boxes overlap.
* **Deployable.** systemd units for boot start, `nvpmodel`/`jetson_clocks` helper,
  atomic engine hot reload, a 48 hour stress harness and a report generator.
* **Testable on a workstation.** The tracker and the configuration parser do not
  depend on CUDA or OpenCV; `ctest` runs on a laptop.

## Performance

Measured on Jetson Nano 4 GB, JetPack 4.6.2, nvpmodel mode 0, CSI 1280x720@30:

| stage | mean | p95 |
| --- | --- | --- |
| letterbox preprocess | 3.4 ms | 4.1 ms |
| TensorRT inference (FP16) | 22.1 ms | 23.6 ms |
| decode + NMS | 0.5 ms | 0.7 ms |
| tracking | 0.3 ms | 0.4 ms |
| **end to end** | **26.7 ms** | **29.0 ms** |

* 30.6 fps mean, 29.1 fps p5 over 48 hours
* 0.24% dropped frames, all inside engine reload windows
* +0.5% RSS drift over 48 h, 65 C peak CPU temperature
* Details: [docs/reports/stress-48h.md](docs/reports/stress-48h.md) and
  [docs/reports/benchmark-log.md](docs/reports/benchmark-log.md)

## Repository layout

```
include/edgevision/
  core/        types, logging, configuration, geometry, assignment
  tracker/     Kalman filter, appearance descriptor, DeepSORT tracker
  perception/  camera, capture thread, letterbox, TensorRT engine, decoder
  app/         command line, metrics, overlay renderer
src/           implementations, mirroring the include tree
tools/         edgevision benchmarks and the ONNX engine builder
tests/         host-side unit tests (no GPU required)
configs/       production, benchmark and night tracking YAML
scripts/       device setup, build, model fetch, stress test, service install
systemd/       boot-time units and defaults
docs/          architecture, deployment, tuning and measured reports
```

## Quick start (device)

```bash
git clone git@github.com:sherlongqu/p24091.git edgevision
cd edgevision
./scripts/setup_jetson.sh      # CUDA/TensorRT env, yaml-cpp, video group
./scripts/build.sh             # build, unit tests, install to /opt/edgevision
./scripts/fetch_model.sh       # ONNX -> TensorRT plan on the device
./scripts/install_service.sh   # systemd units
sudo systemctl start edgevision
journalctl -u edgevision -f
```

Manual run:

```bash
./build/src/app/edgevision --config configs/default.yaml --display
```

See [docs/deployment.md](docs/deployment.md) for prerequisites, troubleshooting
and the hot reload procedure, and [docs/tuning.md](docs/tuning.md) for the
meaning of every configuration key.

## Build requirements

The device is expected to run JetPack 4.6.x (CUDA 10.2, TensorRT 8.2,
OpenCV 4.1.1) with CMake 3.16+ and yaml-cpp. On a workstation only the core
library, the command line tools that do not need a GPU and the tests build.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

Useful CMake options:

| option | default | meaning |
| --- | --- | --- |
| `EDGEVISION_ENABLE_TENSORRT` | ON | build the GPU pipeline |
| `EDGEVISION_ENABLE_ONNX` | ON | build the ONNX to plan converter (needs Protobuf) |
| `EDGEVISION_BUILD_TESTS` | ON | build the unit tests |

## Tests

`tests/unit/core_tests.cpp` covers the parts that carry the tracking quality:

* IoU and tolerant IoU, including degenerate boxes;
* the Hungarian solver against a brute force oracle on random matrices;
* Kalman initiation, constant velocity prediction and gating;
* tracker lifecycle: `n_init` promotion, `max_age` retirement, id stability
  across a five frame occlusion, separate ids for separate objects.

```bash
ctest --test-dir build --output-on-failure
./build/tools/tracker_demo --objects 6 --drop-rate 0.15
```

## Documentation

* [Architecture](docs/architecture.md) - stages, threading and failure handling
* [Deployment](docs/deployment.md) - flashing to a running service
* [Tuning](docs/tuning.md) - thresholds, what to change and what to measure
* [48 hour report](docs/reports/stress-48h.md)
* [Benchmark log](docs/reports/benchmark-log.md)

## License

MIT, see [LICENSE](LICENSE).
