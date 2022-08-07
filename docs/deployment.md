# Deployment

Target: Jetson Nano 4 GB, JetPack 4.6.x (L4T 32.7), CUDA 10.2, TensorRT 8.2,
OpenCV 4.1.1. The instructions assume a fresh image with the CSI camera
connected and the device on the network.

## 1. Prepare the image

```bash
git clone git@github.com:sherlongqu/p24091.git edgevision
cd edgevision
./scripts/setup_jetson.sh
```

The script installs the build dependencies, builds yaml-cpp 0.7 under
`/usr/local` (JetPack does not package the CMake config for it), writes
`/etc/profile.d/edgevision.sh` with the CUDA and TensorRT paths and adds the
current user to the `video` group. Log out and back in afterwards so the group
membership takes effect.

Verify the stack:

```bash
source /etc/profile.d/edgevision.sh
/usr/src/tensorrt/bin/trtexec --version
pkg-config --modversion opencv4
```

## 2. Build

```bash
./scripts/build.sh
```

The build produces:

```
build/src/app/edgevision                 the service binary
build/tools/detector_bench               latency benchmark
build/tools/tracker_demo                 synthetic tracker replay
build/tools/engine_builder               ONNX -> plan converter (needs Protobuf)
build/tests/unit_tests                   host side unit tests
```

`ctest --test-dir build` runs the unit tests; the tracker tests do not need a
GPU, so they also run on a workstation.

## 3. Provide the model

TensorRT plans are specific to the TensorRT version and GPU. Build on the device:

```bash
# either point at an existing export
EDGEVISION_ONNX_FILE=~/yolo_fastest_person_320.onnx ./scripts/fetch_model.sh

# or download one with a pinned checksum
EDGEVISION_ONNX_URL=https://.../yolo_fastest_person_320.onnx \
EDGEVISION_ONNX_SHA256=<sha256> ./scripts/fetch_model.sh
```

The script writes `models/yolo_fastest.engine` through `engine_builder`. The
first build takes a few minutes on the Nano; later builds are incremental.

To rebuild only the plan:

```bash
./build/tools/engine_builder \
  --onnx models/yolo_fastest_person_320.onnx \
  --out models/yolo_fastest.engine \
  --width 320 --height 320 --classes 1 --fp16
```

The ONNX export must contain the EfficientNMS plugin if the configuration uses
`layout: efficient_nms` (the default). Exporting a plan with `--layout raw_yolo`
skips the check and applies NMS in the runtime instead.

## 4. Run manually

```bash
./build/src/app/edgevision --config configs/default.yaml --seconds 30 --csv /tmp/metrics.csv
```

Useful overrides:

```
--source v4l2:///dev/video0   USB camera instead of the CSI sensor
--display                     show the annotated stream (needs a desktop session)
--record recordings/run.mp4   write the annotated stream
--log-level debug             per frame diagnostics
--no-hot-reload               freeze the engine for benchmarking
```

## 5. Install as a service

```bash
./scripts/install_service.sh install
sudo systemctl start edgevision
journalctl -u edgevision -f
```

The units:

* `edgevision-perf.service` sets `nvpmodel -m 0` and `jetson_clocks` before the
  pipeline starts;
* `edgevision.service` runs the binary as `nano` with the configuration from
  `/etc/default/edgevision`.

Logs go to the journal; the application also appends to `logs/edgevision.log`
and writes per frame metrics to `logs/metrics.csv` (both configured in YAML and
relative to the working directory `/opt/edgevision`).

## 6. Validate

```bash
./build/tools/detector_bench --config configs/benchmark.yaml --frames 300
./scripts/run_stress_test.sh --smoke        # 10 minutes
./scripts/run_stress_test.sh --duration 48h # release gate
```

The stress script writes `reports/stress-<timestamp>/report.md` and exits
non-zero if any gate fails. Copy the resulting report into `docs/reports/` when
it is used as evidence for a release.

## Troubleshooting

| symptom | check |
| --- | --- |
| `cannot open CSI pipeline` | `ls /dev/video0`; the sensor may be held by another process (`sudo fuser -v /dev/video*`) |
| `deserializeCudaEngine rejected` | plan was built for a different TensorRT version, rebuild on the device |
| fps far below 30 | confirm `jetson_clocks --show`, check the power supply (the Nano needs 5V/4A in mode 0) |
| `engine expects N input elements` | `input_width`/`input_height` in YAML disagree with the plan, rebuild the plan or fix the config |
| service restarts every few seconds | `journalctl -u edgevision -n 100`; a missing camera or engine is logged before the exit |

## Updating the model without stopping the service

With `runtime.enable_hot_reload: true`, the watcher polls the plan file. Write
the replacement atomically so a partially written file is never observed:

```bash
./build/tools/engine_builder --onnx models/new.onnx --out models/new.engine
mv models/new.engine models/yolo_fastest.engine
```

The rename keeps the same inode change visible to `stat`, and the watcher
deserialises the new plan in the background. Inference continues on the old
engine until the swap completes.
