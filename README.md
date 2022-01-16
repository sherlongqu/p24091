# edgevision

Real-time object detection and tracking on Jetson Nano.

`edgevision` turns a CSI camera stream into annotated bounding boxes with stable
track ids. It runs a lightweight YOLO-Fastest network through TensorRT on the
Jetson GPU, associates detections between frames with a compact DeepSORT
tracker, and keeps the capture stage on its own thread so that inference never
blocks the sensor.

## Status

Early development. The project is being built up module by module: core
utilities and tracker first, then the TensorRT pipeline, then the deployment
scripts used on the device.

## Layout

```
include/edgevision/   public headers, grouped by module
src/                  implementation
tools/                command line utilities
tests/                host-side unit tests
configs/              YAML runtime configuration
scripts/              device setup, stress test, service installation
systemd/              service unit for boot-time start
docs/                 architecture, tuning and measured results
```

## Build

Dependencies on the device are JetPack 4.6.x (CUDA 10.2, TensorRT 8.2,
OpenCV 4.1.1), CMake 3.16 and yaml-cpp. On a workstation only the core library
and the unit tests are expected to build; see `docs/deployment.md`.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

## License

MIT, see [LICENSE](LICENSE).
