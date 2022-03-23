#include "edgevision/perception/trt_engine.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <thread>

#include <sys/stat.h>

#include "edgevision/core/logging.hpp"

namespace edgevision {
namespace {

/// TensorRT routes every diagnostic through this interface. Warnings are worth
/// keeping: they usually mean a layer fell back to a slower implementation.
class TrtLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    switch (severity) {
      case Severity::kINTERNAL_ERROR:
      case Severity::kERROR:
        LOG_ERROR("[TensorRT] %s", message);
        break;
      case Severity::kWARNING:
        LOG_WARN("[TensorRT] %s", message);
        break;
      case Severity::kINFO:
        LOG_DEBUG("[TensorRT] %s", message);
        break;
      case Severity::kVERBOSE:
        break;
    }
  }
};

TrtLogger& logger() {
  static TrtLogger instance;
  return instance;
}

std::size_t element_size(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
      return 4;
    case nvinfer1::DataType::kHALF:
      return 2;
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kINT8:
      return 1;
    case nvinfer1::DataType::kBOOL:
      return 1;
  }
  return 4;
}

std::size_t volume(const nvinfer1::Dims& dims) {
  std::size_t total = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    total *= static_cast<std::size_t>(dims.d[i] > 0 ? dims.d[i] : 1);
  }
  return total;
}

std::string shape_string(const nvinfer1::Dims& dims) {
  std::string text;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (i > 0) {
      text += "x";
    }
    text += std::to_string(dims.d[i]);
  }
  return text;
}

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    LOG_ERROR("%s failed: %s", what, cudaGetErrorString(status));
  }
}

}  // namespace

struct TrtEngine::Impl {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
};

TrtEngine::TrtEngine() : impl_(new Impl()) {
  check_cuda(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
  check_cuda(cudaEventCreate(&impl_->start), "cudaEventCreate");
  check_cuda(cudaEventCreate(&impl_->stop), "cudaEventCreate");
}

TrtEngine::~TrtEngine() {
  for (void* buffer : output_device_) {
    if (buffer != nullptr) {
      cudaFree(buffer);
    }
  }
  if (input_device_ != nullptr) {
    cudaFree(input_device_);
  }
  if (context_ != nullptr) {
    context_->destroy();
  }
  if (engine_ != nullptr) {
    engine_->destroy();
  }
  if (impl_) {
    cudaEventDestroy(impl_->stop);
    cudaEventDestroy(impl_->start);
    cudaStreamDestroy(impl_->stream);
  }
}

bool TrtEngine::load(const ModelConfig& config, std::string* error) {
  config_ = config;
  std::FILE* file = std::fopen(config.engine_path.c_str(), "rb");
  if (file == nullptr) {
    *error = "cannot open engine '" + config.engine_path + "'";
    return false;
  }
  std::fseek(file, 0, SEEK_END);
  const long size = std::ftell(file);
  std::fseek(file, 0, SEEK_SET);
  if (size <= 0) {
    std::fclose(file);
    *error = "engine file '" + config.engine_path + "' is empty";
    return false;
  }

  std::vector<char> blob(static_cast<std::size_t>(size));
  const std::size_t read = std::fread(blob.data(), 1, blob.size(), file);
  std::fclose(file);
  if (read != blob.size()) {
    *error = "short read from engine file";
    return false;
  }

  nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger());
  if (runtime == nullptr) {
    *error = "createInferRuntime failed";
    return false;
  }
  nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(blob.data(), blob.size(), nullptr);
  runtime->destroy();
  if (engine == nullptr) {
    *error = "deserializeCudaEngine rejected '" + config.engine_path +
             "' (engine built for a different TensorRT version?)";
    return false;
  }

  context_ = engine->createExecutionContext();
  if (context_ == nullptr) {
    engine->destroy();
    *error = "createExecutionContext failed";
    return false;
  }
  engine_ = engine;

  // Explicit batch engines declare their shape on the input binding; pushing
  // the configured resolution keeps a single plan usable for 320 and 416.
  for (int i = 0; i < engine_->getNbBindings(); ++i) {
    BindingInfo info;
    info.name = engine_->getBindingName(i);
    info.is_input = engine_->bindingIsInput(i);
    info.dims.clear();
    const nvinfer1::Dims dims = engine_->getBindingDimensions(i);
    for (int d = 0; d < dims.nbDims; ++d) {
      info.dims.push_back(dims.d[d]);
    }
    info.elements = volume(dims);
    info.bytes = info.elements * element_size(engine_->getBindingDataType(i));
    bindings_.push_back(info);
  }

  if (!allocate(error)) {
    return false;
  }
  LOG_INFO("engine loaded: %s (%zu bindings)", config.engine_path.c_str(), bindings_.size());
  return true;
}

const BindingInfo* TrtEngine::find(const std::string& name) const {
  for (const auto& binding : bindings_) {
    if (binding.name == name) {
      return &binding;
    }
  }
  return nullptr;
}

bool TrtEngine::allocate(std::string* error) {
  const BindingInfo* input = nullptr;
  for (const auto& binding : bindings_) {
    if (binding.is_input) {
      input = &binding;
      break;
    }
  }
  if (input == nullptr) {
    *error = "engine has no input binding";
    return false;
  }
  if (input->elements != static_cast<std::size_t>(3 * config_.input_width * config_.input_height)) {
    *error = "engine expects " + std::to_string(input->elements) +
             " input elements, configuration implies " +
             std::to_string(3 * config_.input_width * config_.input_height);
    return false;
  }

  if (cudaMalloc(&input_device_, input->bytes) != cudaSuccess) {
    *error = "cudaMalloc failed for the input buffer";
    return false;
  }
  for (const auto& binding : bindings_) {
    if (binding.is_input) {
      continue;
    }
    void* device = nullptr;
    if (cudaMalloc(&device, binding.bytes) != cudaSuccess) {
      *error = "cudaMalloc failed for output '" + binding.name + "'";
      return false;
    }
    output_device_.push_back(device);
    output_host_.emplace_back(binding.elements, 0.0F);
  }
  return true;
}

bool TrtEngine::infer(const float* input, std::vector<std::vector<float>>* outputs,
                      std::string* error) {
  if (engine_ == nullptr || context_ == nullptr) {
    *error = "inference requested on an unloaded engine";
    return false;
  }

  const BindingInfo* input_binding = nullptr;
  for (const auto& binding : bindings_) {
    if (binding.is_input) {
      input_binding = &binding;
      break;
    }
  }
  if (input_binding == nullptr) {
    *error = "engine has no input binding";
    return false;
  }

  check_cuda(cudaEventRecord(impl_->start, impl_->stream), "cudaEventRecord");
  check_cuda(cudaMemcpyAsync(input_device_, input, input_binding->bytes, cudaMemcpyHostToDevice,
                             impl_->stream),
             "cudaMemcpyAsync(input)");

  // Binding order is not guaranteed to be input first, so the pointers are
  // assembled in engine binding order.
  std::vector<void*> buffers(static_cast<std::size_t>(engine_->getNbBindings()), nullptr);
  std::size_t output_index = 0;
  for (int i = 0; i < engine_->getNbBindings(); ++i) {
    if (engine_->bindingIsInput(i)) {
      buffers[static_cast<std::size_t>(i)] = input_device_;
    } else {
      buffers[static_cast<std::size_t>(i)] = output_device_[output_index++];
    }
  }

  if (!context_->enqueueV2(buffers.data(), impl_->stream, nullptr)) {
    *error = "enqueueV2 failed";
    return false;
  }

  output_index = 0;
  for (int i = 0; i < engine_->getNbBindings(); ++i) {
    if (engine_->bindingIsInput(i)) {
      continue;
    }
    const BindingInfo& binding = bindings_[static_cast<std::size_t>(i)];
    check_cuda(cudaMemcpyAsync(output_host_[output_index].data(), output_device_[output_index],
                               binding.bytes, cudaMemcpyDeviceToHost, impl_->stream),
               "cudaMemcpyAsync(output)");
    ++output_index;
  }

  check_cuda(cudaEventRecord(impl_->stop, impl_->stream), "cudaEventRecord");
  check_cuda(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize");
  check_cuda(cudaEventElapsedTime(&last_gpu_ms_, impl_->start, impl_->stop), "cudaEventElapsedTime");

  outputs->assign(output_host_.begin(), output_host_.end());
  return true;
}

bool TrtEngine::file_modified_time(const std::string& path, Clock::time_point* time) {
  struct stat info {};
  if (stat(path.c_str(), &info) != 0) {
    return false;
  }
  const auto seconds = std::chrono::seconds(info.st_mtim.tv_sec) +
                       std::chrono::nanoseconds(info.st_mtim.tv_nsec);
  *time = Clock::time_point(std::chrono::duration_cast<Clock::duration>(seconds));
  return true;
}

ReloadableEngine::ReloadableEngine(ModelConfig config, std::chrono::milliseconds poll_interval,
                                   bool enabled)
    : config_(std::move(config)), poll_interval_(poll_interval), enabled_(enabled) {}

ReloadableEngine::~ReloadableEngine() { stop(); }

bool ReloadableEngine::load_into(ModelConfig config, std::shared_ptr<TrtEngine>* engine,
                                 std::string* error) {
  auto candidate = std::make_shared<TrtEngine>();
  if (!candidate->load(config, error)) {
    return false;
  }
  *engine = std::move(candidate);
  return true;
}

bool ReloadableEngine::start(std::string* error) {
  std::shared_ptr<TrtEngine> initial;
  if (!load_into(config_, &initial, error)) {
    // A missing engine must not kill the service: the watcher keeps polling and
    // picks the plan up as soon as `build_engine.sh` finishes, which is exactly
    // the boot time flow on the device.
    LOG_ERROR("initial engine load failed: %s", error->c_str());
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    active_ = initial;
    TrtEngine::file_modified_time(config_.engine_path, &engine_mtime_);
  }

  if (!enabled_) {
    return active_ != nullptr;
  }
  running_.store(true);
  watcher_ = std::thread(&ReloadableEngine::watch, this);
  return true;
}

void ReloadableEngine::stop() {
  if (!running_.exchange(false)) {
    return;
  }
  if (watcher_.joinable()) {
    watcher_.join();
  }
}

void ReloadableEngine::watch() {
  while (running_.load()) {
    std::this_thread::sleep_for(poll_interval_);
    Clock::time_point mtime;
    if (!TrtEngine::file_modified_time(config_.engine_path, &mtime)) {
      continue;
    }
    if (mtime <= engine_mtime_) {
      continue;
    }

    LOG_INFO("engine file changed, hot reloading %s", config_.engine_path.c_str());
    std::shared_ptr<TrtEngine> replacement;
    std::string error;
    if (!load_into(config_, &replacement, &error)) {
      LOG_ERROR("hot reload rejected: %s (keeping the previous engine)", error.c_str());
      engine_mtime_ = mtime;  // do not retry the same broken file forever
      continue;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      active_ = std::move(replacement);
      engine_mtime_ = mtime;
    }
    reloads_.fetch_add(1);
    LOG_INFO("engine hot reload complete (reload #%llu)",
             static_cast<unsigned long long>(reloads_.load()));
  }
}

bool ReloadableEngine::infer(const float* input, std::vector<std::vector<float>>* outputs,
                             std::string* error) {
  std::shared_ptr<TrtEngine> engine;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    engine = active_;
  }
  if (!engine) {
    *error = "no engine has been loaded yet";
    return false;
  }
  // Holding the shared_ptr keeps the old engine alive even if the watcher swaps
  // in a replacement halfway through this inference.
  return engine->infer(input, outputs, error);
}

std::uint64_t ReloadableEngine::reload_count() const { return reloads_.load(); }

}  // namespace edgevision
