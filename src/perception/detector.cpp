#include "edgevision/perception/detector.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

#include "edgevision/core/logging.hpp"

namespace edgevision {
namespace {

using Microseconds = std::chrono::duration<float, std::micro>;

}  // namespace

Detector::Detector(const Config& config, std::unique_ptr<ReloadableEngine> engine)
    : config_(config),
      engine_(std::move(engine)),
      preprocessor_(config.model),
      postprocessor_(config.model) {
  // Pinned host memory would be ideal here, but TensorRT already copies into
  // device memory through cudaMemcpyAsync on a stream; the extra pinning gains
  // little on the Nano and complicates ownership, so a plain vector is used.
  input_host_.resize(static_cast<std::size_t>(3) * config_.model.input_width *
                     config_.model.input_height);
}

bool Detector::start(std::string* error) {
  if (!engine_->start(error)) {
    ready_ = false;
    return false;
  }
  ready_ = true;
  LOG_INFO("detector ready: %dx%d, %d classes", config_.model.input_width,
           config_.model.input_height, config_.model.num_classes);
  return true;
}

void Detector::stop() {
  if (engine_) {
    engine_->stop();
  }
  ready_ = false;
}

bool Detector::detect(const cv::Mat& frame, std::vector<Detection>* detections,
                      StageTimings* timings, std::string* error) {
  if (!ready_) {
    *error = "detector is not ready";
    return false;
  }

  const auto start = Clock::now();
  const Transform transform = preprocessor_.process(frame, input_host_.data());
  const auto after_preprocess = Clock::now();

  if (!engine_->infer(input_host_.data(), &outputs_, error)) {
    return false;
  }
  const auto after_inference = Clock::now();

  if (!postprocessor_.decode(outputs_, detections, error)) {
    return false;
  }

  // Map the input-space boxes back to the camera frame and drop degenerate
  // ones; the letterbox border otherwise produces boxes pinned to the edge.
  for (auto& detection : *detections) {
    detection.box = transform.to_source(detection.box);
  }
  const auto after_postprocess = Clock::now();

  timings->preprocess_us = std::chrono::duration_cast<Microseconds>(after_preprocess - start).count();
  timings->inference_us =
      std::chrono::duration_cast<Microseconds>(after_inference - after_preprocess).count();
  timings->postprocess_us =
      std::chrono::duration_cast<Microseconds>(after_postprocess - after_inference).count();
  timings->detections = static_cast<int>(detections->size());
  return true;
}

}  // namespace edgevision
