#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "edgevision/core/config.hpp"
#include "edgevision/core/types.hpp"
#include "edgevision/perception/postprocessor.hpp"
#include "edgevision/perception/preprocessor.hpp"
#include "edgevision/perception/trt_engine.hpp"

namespace edgevision {

/// Per stage wall clock measurements for one frame, in microseconds.
struct FrameTimings {
  float preprocess_us = 0.0F;
  float inference_us = 0.0F;
  float postprocess_us = 0.0F;
  int detections = 0;
};

/// End-to-end detector: camera frame in, detections in camera coordinates out.
///
/// Owns the TensorRT engine (through the reloadable wrapper), the letterbox
/// preprocessor and the output decoder. It is intentionally single threaded;
/// the capture thread and the display loop are the only concurrency in the
/// system, and keeping inference single threaded keeps the stage timings
/// meaningful.
class Detector {
 public:
  Detector(const Config& config, std::unique_ptr<ReloadableEngine> engine);

  /// Loads the engine and allocates the host input buffer. May be called again
  /// after a configuration change.
  bool start(std::string* error);
  void stop();

  /// Runs the full detection chain on one BGR frame.
  bool detect(const cv::Mat& frame, std::vector<Detection>* detections, FrameTimings* timings,
              std::string* error);

  bool ready() const { return ready_; }
  const ModelConfig& model_config() const { return config_.model; }

 private:
  Config config_;
  std::unique_ptr<ReloadableEngine> engine_;
  Preprocessor preprocessor_;
  Postprocessor postprocessor_;
  std::vector<float> input_host_;
  std::vector<std::vector<float>> outputs_;
  bool ready_ = false;
};

}  // namespace edgevision
