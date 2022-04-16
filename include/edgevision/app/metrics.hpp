#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

#include "edgevision/core/types.hpp"

namespace edgevision {

/// Rolling statistics for the running pipeline.
///
/// The service prints one line per interval and optionally appends a row per
/// frame to a CSV file, which is what `scripts/analyze_stress_log.py` consumes
/// after a multi hour run.
class MetricsCollector {
 public:
  explicit MetricsCollector(std::size_t window = 120);

  void record_frame(const StageTimings& timings, std::uint64_t frame_id,
                    std::size_t dropped_frames, double end_to_end_ms);

  /// Average FPS over the rolling window and the lifetime of the process.
  double window_fps() const;
  double total_fps() const;

  /// Latency percentiles over the window, in milliseconds.
  double percentile(double fraction, bool inference_only) const;
  double mean_latency_ms(bool inference_only) const;

  std::uint64_t frames() const { return frames_; }
  std::size_t window_size() const { return window_.size(); }

  /// Formats the periodic status line.
  std::string summary() const;

  /// Appends the CSV header or one data row. Returns false when the file
  /// cannot be written.
  bool open_csv(const std::string& path);
  bool write_csv_row(const StageTimings& timings, std::uint64_t frame_id,
                     std::size_t dropped_frames, double end_to_end_ms);
  void close_csv();

 private:
  struct Sample {
    float preprocess_us = 0.0F;
    float inference_us = 0.0F;
    float postprocess_us = 0.0F;
    float tracking_us = 0.0F;
    double end_to_end_ms = 0.0;
  };

  std::size_t window_capacity_;
  std::deque<Sample> window_;
  std::uint64_t frames_ = 0;
  Clock::time_point first_frame_{};
  Clock::time_point last_frame_{};
  std::FILE* csv_ = nullptr;
};

}  // namespace edgevision
