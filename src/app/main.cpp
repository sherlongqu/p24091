#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include "edgevision/app/command_line.hpp"
#include "edgevision/app/metrics.hpp"
#include "edgevision/app/overlay_renderer.hpp"
#include "edgevision/core/config.hpp"
#include "edgevision/core/logging.hpp"
#include "edgevision/perception/camera_source.hpp"
#include "edgevision/perception/capture_thread.hpp"
#include "edgevision/perception/detector.hpp"
#include "edgevision/perception/histogram_appearance.hpp"
#include "edgevision/perception/trt_engine.hpp"
#include "edgevision/tracker/deep_sort_tracker.hpp"

namespace {

constexpr const char* kUsage =
    "edgevision - real time detection and tracking on Jetson Nano\n"
    "\n"
    "Usage: edgevision [options]\n"
    "  --config PATH        YAML configuration (default: configs/default.yaml)\n"
    "  --engine PATH        override model.engine_path\n"
    "  --source URI         override camera.source (csi://0, v4l2:///dev/video0)\n"
    "  --display            show the annotated stream in a window\n"
    "  --record PATH        write the annotated stream to an mp4 file\n"
    "  --seconds N          stop after N seconds (0 = run until interrupted)\n"
    "  --csv PATH           write per frame timings to PATH\n"
    "  --log-level LEVEL    trace|debug|info|warn|error\n"
    "  --no-hot-reload      disable engine file watching\n"
    "  --help               print this message\n";

std::atomic<bool> g_running{true};

void handle_signal(int) { g_running.store(false); }

bool apply_overrides(const edgevision::CommandLine& cli, edgevision::Config* config,
                     std::string* error) {
  const std::string unknown = cli.first_unknown(
      {"config", "engine", "source", "display", "record", "seconds", "csv", "log-level",
       "no-hot-reload", "help", "h"});
  if (!unknown.empty()) {
    *error = "unknown option '--" + unknown + "'";
    return false;
  }

  if (cli.has("engine")) {
    config->model.engine_path = cli.get("engine");
  }
  if (cli.has("source")) {
    config->camera.source = cli.get("source");
  }
  if (cli.has("display")) {
    config->runtime.enable_display = true;
  }
  if (cli.has("record")) {
    config->runtime.enable_recording = true;
    config->runtime.recording_path = cli.get("record");
  }
  if (cli.has("seconds")) {
    config->runtime.run_seconds = cli.get_double("seconds", config->runtime.run_seconds);
  }
  if (cli.has("csv")) {
    config->runtime.metrics_csv = cli.get("csv");
  }
  if (cli.has("log-level")) {
    config->log_level = cli.get("log-level");
  }
  if (cli.has("no-hot-reload")) {
    config->runtime.enable_hot_reload = false;
  }
  return true;
}

bool open_writer(cv::VideoWriter* writer, const edgevision::Config& config,
                 const cv::Size& frame_size, std::string* error) {
  const char* extension = std::strrchr(config.runtime.recording_path.c_str(), '.');
  const std::string codec = extension != nullptr && std::string(extension) == ".avi" ? "MJPG"
                                                                                    : "mp4v";
  writer->open(config.runtime.recording_path, cv::CAP_ANY, cv::VideoWriter::fourcc(
                                                              codec[0], codec[1], codec[2], codec[3]),
               static_cast<double>(config.runtime.recording_fps), frame_size);
  if (!writer->isOpened()) {
    *error = "cannot open recording '" + config.runtime.recording_path + "'";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  edgevision::CommandLine cli(argc, argv, kUsage);
  std::string error;
  if (!cli.validate(&error)) {
    return error.empty() ? 0 : 1;
  }

  edgevision::Config config;
  const std::string config_path = cli.get("config", "configs/default.yaml");
  if (!edgevision::load_config(config_path, &config, &error)) {
    std::fprintf(stderr, "configuration error: %s\n", error.c_str());
    return 1;
  }
  if (!apply_overrides(cli, &config, &error)) {
    std::fprintf(stderr, "%s\n%s", error.c_str(), kUsage);
    return 1;
  }

  edgevision::LogLevel level = edgevision::LogLevel::kInfo;
  if (!edgevision::parse_log_level(config.log_level, &level)) {
    std::fprintf(stderr, "unknown log level '%s'\n", config.log_level.c_str());
    return 1;
  }
  edgevision::Logger::instance().set_level(level);
  if (!config.log_file.empty() && !edgevision::Logger::instance().set_file(config.log_file)) {
    LOG_WARN("cannot open log file %s", config.log_file.c_str());
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  LOG_INFO("starting edgevision, config=%s", config_path.c_str());

  // --- capture ------------------------------------------------------------
  auto source = edgevision::create_frame_source(config.camera);
  edgevision::CaptureThread capture(std::move(source),
                                    static_cast<std::size_t>(config.runtime.capture_queue_size));
  if (!capture.start(&error)) {
    LOG_ERROR("cannot start capture: %s", error.c_str());
    return 1;
  }
  LOG_INFO("capture: %s", capture.source().description().c_str());

  // --- inference ----------------------------------------------------------
  auto engine = std::make_unique<edgevision::ReloadableEngine>(
      config.model, std::chrono::milliseconds(config.runtime.hot_reload_interval_ms),
      config.runtime.enable_hot_reload);
  edgevision::Detector detector(config, std::move(engine));
  if (!detector.start(&error)) {
    LOG_ERROR("detector failed to start: %s", error.c_str());
    // Keep running: hot reload picks the engine up when it appears.
  }

  // --- tracking -----------------------------------------------------------
  auto tracker = std::make_shared<edgevision::DeepSORTTracker>(config.tracker);
  if (config.tracker.enable_appearance) {
    tracker->set_appearance_extractor(std::make_shared<edgevision::HistogramAppearanceExtractor>());
  }

  edgevision::OverlayRenderer renderer({false, true, true, 0.5F, 2});
  edgevision::MetricsCollector metrics(180);

  cv::VideoWriter writer;
  if (config.runtime.enable_recording) {
    // The writer is opened on the first frame, when the annotated frame size is
    // known; the source may have negotiated a different resolution than asked.
    LOG_INFO("recording to %s", config.runtime.recording_path.c_str());
  }
  if (!config.runtime.metrics_csv.empty()) {
    if (!metrics.open_csv(config.runtime.metrics_csv)) {
      LOG_WARN("cannot open metrics csv %s", config.runtime.metrics_csv.c_str());
    }
  }

  const auto start_time = edgevision::Clock::now();
  int warmup_left = config.runtime.warmup_frames;
  std::uint64_t shown = 0;
  const bool display = config.runtime.enable_display;

  LOG_INFO("entering main loop (display=%s, hot reload=%s)", display ? "on" : "off",
           config.runtime.enable_hot_reload ? "on" : "off");

  while (g_running.load()) {
    if (config.runtime.run_seconds > 0.0) {
      const double elapsed =
          std::chrono::duration<double>(edgevision::Clock::now() - start_time).count();
      if (elapsed >= config.runtime.run_seconds) {
        LOG_INFO("reached run duration of %.0f s", config.runtime.run_seconds);
        break;
      }
    }

    edgevision::CapturedFrame frame;
    if (!capture.fetch(&frame, std::chrono::milliseconds(500))) {
      if (!capture.running()) {
        LOG_ERROR("capture thread stopped: %s", capture.last_error().c_str());
        break;
      }
      continue;  // timeout, check the stop flags again
    }

    edgevision::StageTimings timings;
    timings.capture_us = std::chrono::duration_cast<std::chrono::duration<float, std::micro>>(
                             frame.read_time)
                             .count();

    std::vector<edgevision::Detection> detections;
    if (!detector.detect(frame.bgr, &detections, &timings, &error)) {
      LOG_ERROR("detection failed: %s", error.c_str());
      continue;
    }
    timings.detections = static_cast<int>(detections.size());

    const auto track_begin = edgevision::Clock::now();
    const std::vector<edgevision::TrackedObject> tracks = tracker->update(detections);
    timings.tracking_us = std::chrono::duration_cast<std::chrono::duration<float, std::micro>>(
                              edgevision::Clock::now() - track_begin)
                              .count();
    timings.tracks = static_cast<int>(tracks.size());

    const double end_to_end_ms =
        std::chrono::duration<double, std::milli>(edgevision::Clock::now() - frame.captured_at)
            .count();
    metrics.record_frame(timings, frame.id, capture.dropped_frames(), end_to_end_ms);
    if (!config.runtime.metrics_csv.empty()) {
      metrics.write_csv_row(timings, frame.id, capture.dropped_frames(), end_to_end_ms);
    }

    cv::Mat annotated = renderer.render(frame.bgr, detections, tracks);
    if (config.runtime.enable_recording) {
      if (!writer.isOpened() && !open_writer(&writer, config, annotated.size(), &error)) {
        LOG_ERROR("%s", error.c_str());
        config.runtime.enable_recording = false;
      }
      if (writer.isOpened()) {
        writer.write(annotated);
      }
    }
    if (display) {
      cv::imshow("edgevision", annotated);
      const int key = cv::waitKey(1) & 0xFF;
      if (key == 'q' || key == 27) {
        g_running.store(false);
      }
    }

    if (warmup_left > 0) {
      --warmup_left;
    } else if (++shown % 30 == 0) {
      LOG_INFO("%s", metrics.summary().c_str());
    }
  }

  capture.stop();
  detector.stop();
  metrics.close_csv();
  if (writer.isOpened()) {
    writer.release();
  }
  if (display) {
    cv::destroyAllWindows();
  }
  LOG_INFO("stopped after %llu frames, %zu dropped",
           static_cast<unsigned long long>(metrics.frames()), capture.dropped_frames());
  return 0;
}
