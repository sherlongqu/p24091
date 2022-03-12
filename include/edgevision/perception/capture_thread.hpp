#pragma once

#include <atomic>
#include <cstddef>
#include <string>
#include <thread>

#include <opencv2/core.hpp>

#include "edgevision/core/config.hpp"
#include "edgevision/core/ring_buffer.hpp"
#include "edgevision/perception/camera_source.hpp"

namespace edgevision {

/// A frame copied out of the capture thread.
///
/// Only the three BGR channels are kept: the CSI pipeline hands out BGRx and
/// keeping the alpha plane would waste a quarter of the memory bandwidth on a
/// device where that bandwidth is shared with the GPU.
struct CapturedFrame {
  std::uint64_t id = 0;
  Clock::time_point captured_at{};
  cv::Mat bgr;
  Clock::duration read_time{};
};

/// Runs `FrameSource::next` on its own thread.
///
/// The camera thread is the only thread that touches the V4L2/GStreamer
/// handles. It pushes into a bounded queue and the consumer decides how much it
/// can keep up with; a full queue drops the oldest frame, which keeps the
/// end-to-end latency flat instead of letting it grow during CPU spikes.
class CaptureThread {
 public:
  CaptureThread(std::unique_ptr<FrameSource> source, std::size_t queue_capacity);
  ~CaptureThread();

  bool start(std::string* error);
  void stop();

  /// Pops one frame, waiting at most `timeout`. Returns false on timeout or
  /// when the source reported an unrecoverable error.
  bool fetch(CapturedFrame* frame, std::chrono::milliseconds timeout);

  std::size_t dropped_frames() const { return queue_.dropped(); }
  bool running() const { return running_.load(); }
  const FrameSource& source() const { return *source_; }
  const std::string& last_error() const { return last_error_; }

  /// Number of consecutive read failures tolerated before the device is
  /// reopened. One failure is not unusual right after a mode change.
  static constexpr int kMaxReadFailures = 5;

 private:
  void run();
  bool reopen_source();

  std::unique_ptr<FrameSource> source_;
  RingBuffer<CapturedFrame> queue_;
  std::thread worker_;
  std::atomic<bool> running_{false};
  std::string last_error_;
};

}  // namespace edgevision
