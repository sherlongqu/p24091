#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <NvInfer.h>

#include "edgevision/core/config.hpp"
#include "edgevision/core/types.hpp"

namespace edgevision {

/// One TensorRT binding: name, dimensions and element type.
struct BindingInfo {
  std::string name;
  std::vector<int> dims;
  bool is_input = false;
  std::size_t elements = 0;
  std::size_t bytes = 0;
};

/// RAII wrapper around a serialised TensorRT engine and one execution context.
///
/// A single context is used on purpose: the Nano's GPU can only realistically
/// run one 320x320 detection at a time, and a context per thread would just add
/// memory pressure and scheduling jitter.
class TrtEngine {
 public:
  TrtEngine();
  ~TrtEngine();

  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  /// Deserialises `engine_path` and allocates device buffers. Returns false and
  /// fills `error` on failure, leaving the object unusable.
  bool load(const ModelConfig& config, std::string* error);

  bool ready() const { return engine_ != nullptr; }

  const std::vector<BindingInfo>& bindings() const { return bindings_; }
  const BindingInfo* find(const std::string& name) const;

  /// Async host-to-device copy, enqueue, device-to-host copy for every output.
  /// The host input buffer must hold input elements as reported by bindings().
  bool infer(const float* input, std::vector<std::vector<float>>* outputs,
             std::string* error);

  /// GPU time of the last successful inference, measured with CUDA events.
  float last_gpu_milliseconds() const { return last_gpu_ms_; }

  /// Serialised engine file mtime, used by the hot reload watcher.
  static bool file_modified_time(const std::string& path, Clock::time_point* time);

 private:
  bool allocate(std::string* error);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  ModelConfig config_;
  nvinfer1::ICudaEngine* engine_ = nullptr;
  nvinfer1::IExecutionContext* context_ = nullptr;
  std::vector<BindingInfo> bindings_;
  float* input_device_ = nullptr;
  std::vector<void*> output_device_;
  std::vector<std::vector<float>> output_host_;
  float last_gpu_ms_ = 0.0F;
};

/// Loads an engine and watches the file for replacement.
///
/// `build_engine.sh` writes a new plan file while the service is running; the
/// watcher notices the new modification time, builds a second TrtEngine and
/// swaps it in while the inference thread keeps using the old one. If the new
/// file is corrupt the old engine stays active and the error is logged.
class ReloadableEngine {
 public:
  ReloadableEngine(ModelConfig config, std::chrono::milliseconds poll_interval,
                   bool enabled);
  ~ReloadableEngine();

  bool start(std::string* error);
  void stop();

  /// Runs inference on the active engine. Returns false when no engine is
  /// loaded (initial load failed) or the model produced no outputs.
  bool infer(const float* input, std::vector<std::vector<float>>* outputs, std::string* error);

  /// Number of successful hot swaps since start, exposed in the metrics line.
  std::uint64_t reload_count() const;

  const ModelConfig& config() const { return config_; }

 private:
  void watch();
  bool load_into(ModelConfig config, std::shared_ptr<TrtEngine>* engine, std::string* error);

  ModelConfig config_;
  std::chrono::milliseconds poll_interval_;
  bool enabled_ = false;
  std::mutex mutex_;
  std::shared_ptr<TrtEngine> active_;
  std::thread watcher_;
  std::atomic<bool> running_{false};
  std::atomic<std::uint64_t> reloads_{0};
  Clock::time_point engine_mtime_{};
};

}  // namespace edgevision
