#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "edgevision/core/config.hpp"
#include "edgevision/core/types.hpp"

namespace edgevision {

/// Describes how a camera frame was mapped onto the fixed network input.
struct Transform {
  float scale = 1.0F;
  float offset_x = 0.0F;
  float offset_y = 0.0F;
  int input_width = 0;
  int input_height = 0;
  int original_width = 0;
  int original_height = 0;

  /// Maps a box in network input coordinates back to the camera frame.
  BoundingBox to_source(const BoundingBox& box) const;
};

/// Letterbox resize + normalisation into the NCHW buffer expected by TensorRT.
///
/// The resize keeps the aspect ratio and pads with a neutral grey (114), which
/// is what the YOLO-Fastest export was trained with. Padding the border instead
/// of stretching the image avoids a systematic scale error on wide objects.
class Preprocessor {
 public:
  explicit Preprocessor(const ModelConfig& config);

  /// Resizes `frame` into `buffer`, which must hold 3 * H * W floats. The
  /// returned transform maps detections back to the original resolution.
  Transform process(const cv::Mat& frame, float* buffer);

  int input_width() const { return config_.input_width; }
  int input_height() const { return config_.input_height; }

 private:
  ModelConfig config_;
  cv::Mat resized_;
  cv::Mat canvas_;
};

}  // namespace edgevision
