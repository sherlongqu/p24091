#pragma once

#include <string>
#include <vector>

namespace edgevision {

/// Options for converting a YOLO-Fastest ONNX export into a TensorRT plan.
struct EngineBuildOptions {
  std::string onnx_path;
  std::string engine_path;
  int input_width = 320;
  int input_height = 320;
  int num_classes = 1;
  int max_detections = 100;
  float nms_iou_threshold = 0.45F;
  float score_threshold = 0.35F;
  int workspace_mb = 256;
  bool fp16 = true;
  /// Append the EfficientNMS plugin to the graph output. Disable when the
  /// export already contains the NMS node or when debugging raw heads.
  bool use_efficient_nms = true;
  /// Batch size is fixed to one: the Nano runs a single stream.
  int batch_size = 1;
};

struct EngineBuildResult {
  bool ok = false;
  std::string error;
  std::size_t engine_bytes = 0;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::string trt_version;
};

/// Builds a TensorRT engine from an ONNX file. Requires Protobuf at build time
/// and a CUDA capable device at run time (the plan is not portable across GPUs
/// or TensorRT major versions, so it is always rebuilt on the target).
EngineBuildResult build_engine_from_onnx(const EngineBuildOptions& options);

/// Convenience wrapper that derives the engine path from the ONNX path.
std::string default_engine_path(const std::string& onnx_path);

}  // namespace edgevision
