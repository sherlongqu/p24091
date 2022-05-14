#include "edgevision/perception/onnx_engine_builder.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "onnx.pb.h"
#include "edgevision/core/logging.hpp"

namespace edgevision {
namespace {

/// TensorRT redirects all of its diagnostics here. Build failures are usually
/// explained by a warning a few lines before the error, so both are logged.
class BuildLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    switch (severity) {
      case Severity::kINTERNAL_ERROR:
      case Severity::kERROR:
        LOG_ERROR("[build] %s", message);
        break;
      case Severity::kWARNING:
        LOG_WARN("[build] %s", message);
        break;
      case Severity::kINFO:
        LOG_INFO("[build] %s", message);
        break;
      case Severity::kVERBOSE:
        break;
    }
  }
};

BuildLogger& logger() {
  static BuildLogger instance;
  return instance;
}

struct DestroyDeleter {
  template <typename T>
  void operator()(T* object) const {
    if (object != nullptr) {
      object->destroy();
    }
  }
};

template <typename T>
using TrtPtr = std::unique_ptr<T, DestroyDeleter>;

std::vector<char> read_file(const std::string& path, std::string* error) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) {
    *error = "cannot open '" + path + "'";
    return {};
  }
  const std::streamsize size = stream.tellg();
  stream.seekg(0, std::ios::beg);
  std::vector<char> buffer(static_cast<std::size_t>(size));
  if (!stream.read(buffer.data(), size)) {
    *error = "cannot read '" + path + "'";
    return {};
  }
  return buffer;
}

nvinfer1::Dims to_dims(const std::vector<int64_t>& values, int batch_size) {
  nvinfer1::Dims dims;
  dims.nbDims = 0;
  if (values.empty()) {
    dims.d[0] = batch_size;
    dims.nbDims = 1;
    return dims;
  }
  int start = 0;
  if (values.front() < 0) {
    dims.d[dims.nbDims++] = batch_size;
    start = 1;
  }
  for (int i = start; i < static_cast<int>(values.size()) && dims.nbDims < nvinfer1::Dims::MAX_DIMS;
       ++i) {
    dims.d[dims.nbDims++] = static_cast<int>(values[static_cast<std::size_t>(i)]);
  }
  return dims;
}

}  // namespace

std::string default_engine_path(const std::string& onnx_path) {
  const std::size_t dot = onnx_path.find_last_of('.');
  if (dot == std::string::npos) {
    return onnx_path + ".engine";
  }
  return onnx_path.substr(0, dot) + ".engine";
}

EngineBuildResult build_engine_from_onnx(const EngineBuildOptions& options) {
  EngineBuildResult result;
  result.trt_version = std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR);

  const std::vector<char> blob = read_file(options.onnx_path, &result.error);
  if (blob.empty()) {
    return result;
  }

  edgevision::onnx::ModelProto model;
  if (!model.ParseFromArray(blob.data(), static_cast<int>(blob.size()))) {
    result.error = "cannot parse '" + options.onnx_path + "' as an ONNX model";
    return result;
  }
  if (!model.has_graph()) {
    result.error = "ONNX model has no graph";
    return result;
  }

  initLibNvInferPlugins(&logger(), "");

  TrtPtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger()));
  if (!builder) {
    result.error = "createInferBuilder failed";
    return result;
  }
  const std::uint32_t flags = 1U << static_cast<std::uint32_t>(
                                  nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  TrtPtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(flags));
  if (!network) {
    result.error = "createNetworkV2 failed";
    return result;
  }
  TrtPtr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  if (!config) {
    result.error = "createBuilderConfig failed";
    return result;
  }
  TrtPtr<nvinfer1::IParser> parser(nvonnxparser::createParser(*network, logger()));
  if (!parser) {
    result.error = "cannot create the ONNX parser";
    return result;
  }
  if (!parser->parse(blob.data(), blob.size())) {
    result.error = "ONNX parser failed";
    return result;
  }

  // The ONNX input carries a dynamic batch dimension; the engine is built for
  // the fixed resolution from the configuration.
  network->getInput(0)->setDimensions(
      nvinfer1::Dims4{options.batch_size, 3, options.input_height, options.input_width});

  config->setMaxWorkspaceSize(static_cast<std::size_t>(options.workspace_mb) * 1024U * 1024U);
  if (options.fp16 && builder->platformHasFastFp16()) {
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
  }

  // The EfficientNMS plugin has to be part of the ONNX export itself: it is a
  // TensorRT plugin node, so appending it here would require rebuilding the
  // graph and teaching the importer about the intermediate tensor. The builder
  // therefore only validates that the graph has the shape the runtime expects.
  if (network->getNbOutputs() == 0) {
    result.error = "network has no outputs";
    return result;
  }
  if (options.use_efficient_nms && network->getNbOutputs() != 4) {
    result.error = "efficient_nms layout expects 4 outputs (num_dets, boxes, scores, "
                   "classes), the graph has " +
                   std::to_string(network->getNbOutputs()) +
                   "; export with the NMS plugin or build with --layout raw_yolo";
    return result;
  }

  for (int i = 0; i < network->getNbOutputs(); ++i) {
    result.output_names.push_back(network->getOutput(i)->getName());
  }
  for (int i = 0; i < network->getNbInputs(); ++i) {
    result.input_names.push_back(network->getInput(i)->getName());
  }

  TrtPtr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  if (!plan) {
    result.error = "buildSerializedNetwork failed (see the TensorRT log above)";
    return result;
  }

  std::ofstream out(options.engine_path, std::ios::binary);
  if (!out) {
    result.error = "cannot write '" + options.engine_path + "'";
    return result;
  }
  out.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
  out.close();
  if (!out) {
    result.error = "short write to '" + options.engine_path + "'";
    return result;
  }

  result.engine_bytes = plan->size();
  result.ok = true;
  return result;
}

}  // namespace edgevision
