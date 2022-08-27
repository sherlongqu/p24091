# Contributing

The project targets one specific board and one specific deployment, so the bar
for a change is not "it compiles" but "it does not regress the 30 fps budget or
the tracking behaviour on the recorded clips".

## Workflow

1. Build and run the unit tests:
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j"$(nproc)"
   ctest --test-dir build --output-on-failure
   ```
2. Benchmark on the device with `configs/benchmark.yaml`. Compare p95, not the
   mean, against [docs/reports/benchmark-log.md](reports/benchmark-log.md).
3. Run the smoke stress test (`./scripts/run_stress_test.sh --smoke`) for
   changes that touch the capture thread, the engine wrapper or the lifecycle.
4. Update the relevant document when a threshold or a default changes.

## Style

* C++17, formatted with the repository `.clang-format`:
  ```bash
  clang-format -i $(git ls-files '*.cpp' '*.hpp')
  ```
* Comments explain *why* a decision was made, not what the next line does.
* No OpenCV types in `include/edgevision/core` or `include/edgevision/tracker`;
  those layers must stay testable without a GPU.
* Configuration keys are snake_case and must be documented in
  [docs/tuning.md](docs/tuning.md).

## Commit messages

Subject in the imperative mood, under 72 characters, followed by a short body
that explains the problem and the reasoning. Keep the change focused: a commit
that mixes a behavioural change with a refactor is hard to benchmark.

## Reporting performance results

Performance claims must be reproducible:

* state the board, JetPack version and `nvpmodel` mode;
* use the camera at its real resolution (or say explicitly that a file source
  was used);
* give the command line and the frame count;
* report p50, p95 and the dropped frame count, not only the average fps.

## Adding a model

The decoder supports two output layouts. A new model needs either an ONNX export
that ends with the EfficientNMS plugin (`layout: efficient_nms`) or a tensor
with decoded `xywh` boxes (`layout: raw_yolo`). Anything else requires a new
`OutputLayout` and a decoder in `src/perception/postprocessor.cpp`, plus a
unit test for the layout inference.
