#include <cstdio>
#include <string>

#include "edgevision/app/command_line.hpp"
#include "edgevision/core/logging.hpp"
#include "edgevision/perception/onnx_engine_builder.hpp"

namespace {

constexpr const char* kUsage =
    "engine_builder - convert a YOLO-Fastest ONNX export into a TensorRT plan\n"
    "\n"
    "Usage: engine_builder --onnx PATH [options]\n"
    "  --onnx PATH         input model (required)\n"
    "  --out PATH          output plan (default: alongside the model, .engine)\n"
    "  --width N           network input width (default 320)\n"
    "  --height N          network input height (default 320)\n"
    "  --classes N         number of classes (default 1)\n"
    "  --fp16 / --fp32     precision (default fp16)\n"
    "  --workspace MB      builder workspace (default 256)\n"
    "  --layout LAYOUT     efficient_nms (default) or raw_yolo\n"
    "  --help              print this message\n";

}  // namespace

int main(int argc, char** argv) {
  edgevision::CommandLine cli(argc, argv, kUsage);
  std::string error;
  if (!cli.validate(&error)) {
    return 0;
  }
  const std::string unknown = cli.first_unknown(
      {"onnx", "out", "width", "height", "classes", "fp16", "fp32", "workspace", "layout",
       "help", "h"});
  if (!unknown.empty()) {
    std::fprintf(stderr, "unknown option '--%s'\n%s", unknown.c_str(), kUsage);
    return 1;
  }

  if (!cli.has("onnx")) {
    std::fprintf(stderr, "--onnx is required\n%s", kUsage);
    return 1;
  }

  edgevision::EngineBuildOptions options;
  options.onnx_path = cli.get("onnx");
  options.engine_path = cli.get("out", edgevision::default_engine_path(options.onnx_path));
  options.input_width = cli.get_int("width", 320);
  options.input_height = cli.get_int("height", 320);
  options.num_classes = cli.get_int("classes", 1);
  options.workspace_mb = cli.get_int("workspace", 256);
  options.fp16 = cli.get_bool("fp16", true) && !cli.has("fp32");
  if (cli.get("layout", "efficient_nms") == "raw_yolo") {
    options.use_efficient_nms = false;
  }

  edgevision::Logger::instance().set_level(edgevision::LogLevel::kInfo);
  LOG_INFO("building %s -> %s (%dx%d, %d classes, %s)", options.onnx_path.c_str(),
           options.engine_path.c_str(), options.input_width, options.input_height,
           options.num_classes, options.fp16 ? "fp16" : "fp32");

  const edgevision::EngineBuildResult result = edgevision::build_engine_from_onnx(options);
  if (!result.ok) {
    std::fprintf(stderr, "build failed: %s\n", result.error.c_str());
    return 1;
  }

  std::printf("engine written: %s (%.2f MB, TensorRT %s)\n", options.engine_path.c_str(),
              static_cast<double>(result.engine_bytes) / (1024.0 * 1024.0),
              result.trt_version.c_str());
  for (const auto& name : result.input_names) {
    std::printf("  input : %s\n", name.c_str());
  }
  for (const auto& name : result.output_names) {
    std::printf("  output: %s\n", name.c_str());
  }
  return 0;
}
