#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "edgevision/core/config.hpp"
#include "edgevision/core/types.hpp"

namespace edgevision {

/// Decodes and filters the raw TensorRT outputs.
///
/// Two engine layouts are supported, because the team standardised on the
/// EfficientNMS plugin for the 80 class model but kept a raw, plugin free plan
/// for the single class gate detector:
///
///  * kEfficientNms: four output tensors (num_dets, boxes, scores, classes),
///    the boxes are already in input pixel coordinates;
///  * kRawYolo: one [1, N, 5 + num_classes] tensor with xywh in input pixels,
///    decoded grid free (the ONNX export contains the decode) and filtered
///    with a plain NMS here.
class Postprocessor {
 public:
  explicit Postprocessor(const ModelConfig& config);

  /// Converts engine outputs into detections in *input* coordinates. The caller
  /// maps them back to the camera frame through the Preprocessor transform.
  bool decode(const std::vector<std::vector<float>>& outputs, std::vector<Detection>* detections,
              std::string* error) const;

  /// Non maximum suppression on detections, applied by class. Exposed for the
  /// raw layout and for tests.
  static void nms(std::vector<Detection>* detections, float iou_threshold, int max_detections);

 private:
  bool decode_efficient_nms(const std::vector<std::vector<float>>& outputs,
                            std::vector<Detection>* detections, std::string* error) const;
  bool decode_raw_yolo(const std::vector<std::vector<float>>& outputs,
                       std::vector<Detection>* detections, std::string* error) const;

  ModelConfig config_;
};

}  // namespace edgevision
