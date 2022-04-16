#include "edgevision/app/metrics.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>

namespace edgevision {
namespace {

double duration_ms(const Clock::duration& duration) {
  return std::chrono::duration<double, std::milli>(duration).count();
}

}  // namespace

MetricsCollector::MetricsCollector(std::size_t window) : window_capacity_(window == 0 ? 1 : window) {}

void MetricsCollector::record_frame(const StageTimings& timings, std::uint64_t /*frame_id*/,
                                    std::size_t /*dropped*/, double end_to_end_ms) {
  Sample sample;
  sample.preprocess_us = timings.preprocess_us;
  sample.inference_us = timings.inference_us;
  sample.postprocess_us = timings.postprocess_us;
  sample.tracking_us = timings.tracking_us;
  sample.end_to_end_ms = end_to_end_ms;
  window_.push_back(sample);
  while (window_.size() > window_capacity_) {
    window_.pop_front();
  }

  const Clock::time_point now = Clock::now();
  if (frames_ == 0) {
    first_frame_ = now;
  }
  last_frame_ = now;
  ++frames_;
}

double MetricsCollector::window_fps() const {
  if (window_.size() < 2) {
    return 0.0;
  }
  // The window stores samples, not timestamps; the lifetime average is a better
  // estimator of the true rate and is what the stress report quotes.
  return total_fps();
}

double MetricsCollector::total_fps() const {
  if (frames_ < 2 || last_frame_ <= first_frame_) {
    return 0.0;
  }
  const double seconds = duration_ms(last_frame_ - first_frame_) / 1000.0;
  if (seconds <= 0.0) {
    return 0.0;
  }
  return static_cast<double>(frames_ - 1) / seconds;
}

double MetricsCollector::mean_latency_ms(bool inference_only) const {
  if (window_.empty()) {
    return 0.0;
  }
  double sum = 0.0;
  for (const auto& sample : window_) {
    if (inference_only) {
      sum += sample.inference_us;
    } else {
      sum += sample.preprocess_us + sample.inference_us + sample.postprocess_us + sample.tracking_us;
    }
  }
  return sum / static_cast<double>(window_.size()) / 1000.0;
}

double MetricsCollector::percentile(double fraction, bool inference_only) const {
  if (window_.empty()) {
    return 0.0;
  }
  std::vector<double> values;
  values.reserve(window_.size());
  for (const auto& sample : window_) {
    if (inference_only) {
      values.push_back(sample.inference_us / 1000.0);
    } else {
      values.push_back(
          (sample.preprocess_us + sample.inference_us + sample.postprocess_us + sample.tracking_us) /
          1000.0);
    }
  }
  std::sort(values.begin(), values.end());
  const double clamped = std::min(std::max(fraction, 0.0), 1.0);
  const std::size_t index = static_cast<std::size_t>(clamped * static_cast<double>(values.size() - 1));
  return values[index];
}

std::string MetricsCollector::summary() const {
  char buffer[256];
  std::snprintf(buffer, sizeof(buffer),
                "fps=%.1f p50=%.1fms p95=%.1fms p99=%.1fms (infer mean=%.1fms) frames=%llu",
                total_fps(), percentile(0.50, false), percentile(0.95, false),
                percentile(0.99, false), mean_latency_ms(true),
                static_cast<unsigned long long>(frames_));
  return std::string(buffer);
}

bool MetricsCollector::open_csv(const std::string& path) {
  close_csv();
  csv_ = std::fopen(path.c_str(), "w");
  if (csv_ == nullptr) {
    return false;
  }
  std::fputs("frame_id,dropped,preprocess_us,inference_us,postprocess_us,tracking_us,fps\n", csv_);
  return true;
}

bool MetricsCollector::write_csv_row(const StageTimings& timings, std::uint64_t frame_id,
                                     std::size_t dropped, double end_to_end_ms) {
  if (csv_ == nullptr) {
    return false;
  }
  std::fprintf(csv_, "%llu,%zu,%.0f,%.0f,%.0f,%.0f,%.3f\n",
               static_cast<unsigned long long>(frame_id), dropped, timings.preprocess_us,
               timings.inference_us, timings.postprocess_us, timings.tracking_us,
               end_to_end_ms > 0.0 ? 1000.0 / end_to_end_ms : 0.0);
  return true;
}

void MetricsCollector::close_csv() {
  if (csv_ != nullptr) {
    std::fclose(csv_);
    csv_ = nullptr;
  }
}

}  // namespace edgevision
