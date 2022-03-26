#include "edgevision/perception/postprocessor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>

#include "edgevision/core/geometry.hpp"
#include "edgevision/core/logging.hpp"

namespace edgevision {
namespace {

BoundingBox to_box(const float* xyxy, int input_width, int input_height) {
  BoundingBox box;
  box.x = std::min(std::max(xyxy[0], 0.0F), static_cast<float>(input_width - 1));
  box.y = std::min(std::max(xyxy[1], 0.0F), static_cast<float>(input_height - 1));
  const float right = std::min(std::max(xyxy[2], 0.0F), static_cast<float>(input_width - 1));
  const float bottom = std::min(std::max(xyxy[3], 0.0F), static_cast<float>(input_height - 1));
  box.width = std::max(right - box.x, 0.0F);
  box.height = std::max(bottom - box.y, 0.0F);
  return box;
}

}  // namespace

Postprocessor::Postprocessor(const ModelConfig& config) : config_(config) {}

void Postprocessor::nms(std::vector<Detection>* detections, float iou_threshold,
                        int max_detections) {
  if (detections == nullptr) {
    return;
  }
  std::sort(detections->begin(), detections->end(),
            [](const Detection& a, const Detection& b) { return a.score > b.score; });

  std::vector<Detection> kept;
  kept.reserve(std::min<std::size_t>(detections->size(), 256));
  for (const auto& candidate : *detections) {
    bool suppressed = false;
    for (const auto& accepted : kept) {
      if (accepted.class_id != candidate.class_id) {
        continue;
      }
      if (iou(accepted.box, candidate.box) > iou_threshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push_back(candidate);
      if (max_detections > 0 && static_cast<int>(kept.size()) >= max_detections) {
        break;
      }
    }
  }
  *detections = std::move(kept);
}

bool Postprocessor::decode(const std::vector<std::vector<float>>& outputs,
                           std::vector<Detection>* detections, std::string* error) const {
  detections->clear();
  if (outputs.empty()) {
    *error = "model produced no outputs";
    return false;
  }

  switch (config_.layout) {
    case OutputLayout::kEfficientNms:
      return decode_efficient_nms(outputs, detections, error);
    case OutputLayout::kRawYolo:
      return decode_raw_yolo(outputs, detections, error);
  }
  *error = "unsupported output layout";
  return false;
}

bool Postprocessor::decode_efficient_nms(const std::vector<std::vector<float>>& outputs,
                                         std::vector<Detection>* detections,
                                         std::string* error) const {
  if (outputs.size() < 4) {
    *error = "efficient_nms expects 4 output tensors, got " + std::to_string(outputs.size());
    return false;
  }

  // Plugins emit a batch dimension, so the first element is the batch size.
  const std::vector<float>& num_dets = outputs[0];
  const std::vector<float>& boxes = outputs[1];
  const std::vector<float>& scores = outputs[2];
  const std::vector<float>& classes = outputs[3];

  const int count = static_cast<int>(num_dets.empty() ? 0.0F : num_dets.front());
  if (count < 0 || count > static_cast<int>(boxes.size() / 4) ||
      count > static_cast<int>(scores.size()) || count > static_cast<int>(classes.size())) {
    *error = "efficient_nms reported " + std::to_string(count) + " detections but the tensors hold " +
             std::to_string(boxes.size() / 4);
    return false;
  }

  for (int i = 0; i < count; ++i) {
    const float score = scores[static_cast<std::size_t>(i)];
    if (score < config_.score_threshold) {
      continue;
    }
    Detection detection;
    detection.box = to_box(&boxes[static_cast<std::size_t>(i * 4)], config_.input_width,
                           config_.input_height);
    detection.score = score;
    detection.class_id = static_cast<int>(classes[static_cast<std::size_t>(i)]);
    if (detection.box.width <= 0.0F || detection.box.height <= 0.0F) {
      continue;
    }
    detections->push_back(detection);
  }

  // The plugin already ran NMS, but a second pass is cheap insurance against a
  // plan built without the plugin's confidence pre-filter.
  nms(detections, config_.nms_iou_threshold, config_.max_detections);
  return true;
}

bool Postprocessor::decode_raw_yolo(const std::vector<std::vector<float>>& outputs,
                                    std::vector<Detection>* detections,
                                    std::string* error) const {
  const std::vector<float>& raw = outputs.front();
  if (raw.empty()) {
    *error = "raw_yolo output is empty";
    return false;
  }

  // The ONNX export contains the grid decode, so the tensor is either
  // [1, N, 5 + classes] (with objectness, YOLOv3/v5 heads) or [1, N, 4 + classes]
  // (objectness folded into the class score). The layout is inferred from the
  // element count rather than assumed.
  const std::size_t with_objectness = static_cast<std::size_t>(5 + config_.num_classes);
  const std::size_t without_objectness = static_cast<std::size_t>(4 + config_.num_classes);
  std::size_t attributes = 0;
  if (raw.size() % with_objectness == 0) {
    attributes = with_objectness;
  } else if (raw.size() % without_objectness == 0) {
    attributes = without_objectness;
  }
  if (attributes == 0) {
    *error = "raw_yolo tensor size " + std::to_string(raw.size()) +
             " is not a multiple of the attribute count";
    return false;
  }
  const bool has_objectness = attributes == with_objectness;
  const int candidates = static_cast<int>(raw.size() / attributes);
  const int first_class = static_cast<int>(attributes) - config_.num_classes;

  for (int i = 0; i < candidates; ++i) {
    const float* row = &raw[static_cast<std::size_t>(i) * attributes];
    const float objectness = has_objectness ? row[4] : 1.0F;
    if (objectness < config_.score_threshold) {
      continue;
    }

    float best_score = 0.0F;
    int best_class = -1;
    for (int c = 0; c < config_.num_classes; ++c) {
      const float score = row[first_class + c];
      if (score > best_score) {
        best_score = score;
        best_class = c;
      }
    }
    const float confidence = best_score * objectness;
    if (best_class < 0 || confidence < config_.score_threshold) {
      continue;
    }

    // xywh in input pixels, because the decode node in the graph already
    // multiplied by the stride and added the grid offset.
    const float cx = row[0];
    const float cy = row[1];
    const float w = row[2];
    const float h = row[3];
    const std::array<float, 4> xyxy = {cx - w * 0.5F, cy - h * 0.5F, cx + w * 0.5F,
                                       cy + h * 0.5F};
    Detection detection;
    detection.box = to_box(xyxy.data(), config_.input_width, config_.input_height);
    detection.score = confidence;
    detection.class_id = best_class;
    if (detection.box.width <= 0.0F || detection.box.height <= 0.0F) {
      continue;
    }
    detections->push_back(detection);
  }

  nms(detections, config_.nms_iou_threshold, config_.max_detections);
  return true;
}

}  // namespace edgevision
