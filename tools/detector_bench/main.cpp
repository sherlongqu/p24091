#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "edgevision/app/command_line.hpp"
#include "edgevision/app/metrics.hpp"
#include "edgevision/core/config.hpp"
#include "edgevision/core/logging.hpp"
#include "edgevision/perception/capture_thread.hpp"
#include "edgevision/perception/detector.hpp"
#include "edgevision/perception/trt_engine.hpp"
#include "edgevision/tracker/deep_sort_tracker.hpp"

namespace {

constexpr const char* kUsage =
    "detector_bench - measure detection latency on a live or recorded stream\n"
    "\n"
    "Usage: detector_bench --config PATH --source URI [options]\n"
    "  --config PATH     YAML configuration (default: configs/default.yaml)\n"
    "  --source URI      camera or file source, overrides the config\n"
    "  --engine PATH     engine path, overrides the config\n"
    "  --frames N        number of frames to measure (default 300)\n"
    "  --warmup N        frames to discard before measuring (default 30)\n"
    "  --csv PATH        write per frame timings\n"
    "  --help            print this message\n";

}  // namespace

int main(int argc, char** argv) {
  edgevision::CommandLine cli(argc, argv, kUsage);
  std::string error;
  if (!cli.validate(&error)) {
    return 0;
  }
  const std::string unknown =
      cli.first_unknown({"config", "source", "engine", "frames", "warmup", "csv", "help", "h"});
  if (!unknown.empty()) {
    std::fprintf(stderr, "unknown option '--%s'\n%s", unknown.c_str(), kUsage);
    return 1;
  }

  edgevision::Config config;
  if (!edgevision::load_config(cli.get("config", "configs/default.yaml"), &config, &error)) {
    std::fprintf(stderr, "configuration error: %s\n", error.c_str());
    return 1;
  }
  if (cli.has("source")) {
    config.camera.source = cli.get("source");
  }
  if (cli.has("engine")) {
    config.model.engine_path = cli.get("engine");
  }
  config.runtime.enable_hot_reload = false;
  config.runtime.enable_display = false;
  config.runtime.enable_recording = false;

  edgevision::Logger::instance().set_level(edgevision::LogLevel::kInfo);

  auto source = edgevision::create_frame_source(config.camera);
  edgevision::CaptureThread capture(std::move(source), 4);
  if (!capture.start(&error)) {
    std::fprintf(stderr, "cannot start capture: %s\n", error.c_str());
    return 1;
  }

  auto engine = std::make_unique<edgevision::ReloadableEngine>(
      config.model, std::chrono::milliseconds(2000), false);
  edgevision::Detector detector(config, std::move(engine));
  if (!detector.start(&error)) {
    std::fprintf(stderr, "cannot start detector: %s\n", error.c_str());
    return 1;
  }

  const int frames = std::max(1, cli.get_int("frames", 300));
  const int warmup = std::max(0, cli.get_int("warmup", 30));
  edgevision::MetricsCollector metrics(static_cast<std::size_t>(frames));
  if (cli.has("csv") && !metrics.open_csv(cli.get("csv"))) {
    std::fprintf(stderr, "cannot open %s\n", cli.get("csv").c_str());
  }

  std::vector<double> latencies_ms;
  latencies_ms.reserve(static_cast<std::size_t>(frames));
  int measured = 0;
  while (measured < frames) {
    edgevision::CapturedFrame frame;
    if (!capture.fetch(&frame, std::chrono::milliseconds(1000))) {
      if (!capture.running()) {
        break;
      }
      continue;
    }
    std::vector<edgevision::Detection> detections;
    edgevision::StageTimings timings;
    if (!detector.detect(frame.bgr, &detections, &timings, &error)) {
      std::fprintf(stderr, "detection failed: %s\n", error.c_str());
      continue;
    }
    const double end_to_end =
        std::chrono::duration<double, std::milli>(edgevision::Clock::now() - frame.captured_at)
            .count();
    if (measured >= warmup) {
      metrics.record_frame(timings, frame.id, capture.dropped_frames(), end_to_end);
      latencies_ms.push_back(end_to_end);
    }
    ++measured;
  }

  if (latencies_ms.empty()) {
    std::fprintf(stderr, "no frames measured\n");
    return 1;
  }
  std::sort(latencies_ms.begin(), latencies_ms.end());
  const auto at = [&](double fraction) {
    const std::size_t index = static_cast<std::size_t>(
        fraction * static_cast<double>(latencies_ms.size() - 1));
    return latencies_ms[index];
  };
  std::printf("frames=%zu\n", latencies_ms.size());
  std::printf("fps=%.1f\n", metrics.total_fps());
  std::printf("latency_ms: p50=%.2f p90=%.2f p95=%.2f p99=%.2f max=%.2f\n", at(0.50), at(0.90),
              at(0.95), at(0.99), latencies_ms.back());
  std::printf("inference_ms: mean=%.2f p95=%.2f\n", metrics.mean_latency_ms(true),
              metrics.percentile(0.95, true));
  metrics.close_csv();
  capture.stop();
  detector.stop();
  return 0;
}
