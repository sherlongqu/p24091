#include "edgevision/perception/preprocessor.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace edgevision {

BoundingBox Transform::to_source(const BoundingBox& box) const {
  BoundingBox mapped;
  mapped.x = (box.x - offset_x) / scale;
  mapped.y = (box.y - offset_y) / scale;
  mapped.width = box.width / scale;
  mapped.height = box.height / scale;

  const float max_width = static_cast<float>(original_width);
  const float max_height = static_cast<float>(original_height);
  mapped.x = std::min(std::max(mapped.x, 0.0F), max_width - 1.0F);
  mapped.y = std::min(std::max(mapped.y, 0.0F), max_height - 1.0F);
  mapped.width = std::min(mapped.width, max_width - mapped.x);
  mapped.height = std::min(mapped.height, max_height - mapped.y);
  return mapped;
}

Preprocessor::Preprocessor(const ModelConfig& config) : config_(config) {}

Transform Preprocessor::process(const cv::Mat& frame, float* buffer) {
  Transform transform;
  if (frame.empty() || buffer == nullptr) {
    return transform;
  }

  transform.input_width = config_.input_width;
  transform.input_height = config_.input_height;
  transform.original_width = frame.cols;
  transform.original_height = frame.rows;

  transform.scale = std::min(static_cast<float>(config_.input_width) / frame.cols,
                             static_cast<float>(config_.input_height) / frame.rows);
  const int resized_width = std::max(1, static_cast<int>(frame.cols * transform.scale));
  const int resized_height = std::max(1, static_cast<int>(frame.rows * transform.scale));
  transform.offset_x = (config_.input_width - resized_width) * 0.5F;
  transform.offset_y = (config_.input_height - resized_height) * 0.5F;

  cv::resize(frame, resized_, cv::Size(resized_width, resized_height), 0.0, 0.0,
             cv::INTER_AREA);

  // Padding value 114 is the YOLO convention for the letterbox border. The
  // canvas is reused between frames to avoid one allocation per frame.
  canvas_.create(config_.input_height, config_.input_width, CV_8UC3);
  canvas_.setTo(cv::Scalar(114, 114, 114));
  resized_.copyTo(canvas_(
      cv::Rect(static_cast<int>(transform.offset_x), static_cast<int>(transform.offset_y),
               resized_width, resized_height)));

  // HWC BGR uint8 -> CHW RGB float, no normalisation: the exported graph ends
  // with a Div node that scales by 1/255.
  const int plane = config_.input_width * config_.input_height;
  for (int y = 0; y < config_.input_height; ++y) {
    const std::uint8_t* row = canvas_.ptr<std::uint8_t>(y);
    for (int x = 0; x < config_.input_width; ++x) {
      const std::uint8_t* pixel = row + x * 3;
      const int index = y * config_.input_width + x;
      buffer[index] = static_cast<float>(pixel[2]);            // R
      buffer[plane + index] = static_cast<float>(pixel[1]);    // G
      buffer[2 * plane + index] = static_cast<float>(pixel[0]);  // B
    }
  }
  return transform;
}

}  // namespace edgevision
