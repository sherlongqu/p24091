#include "edgevision/perception/capture_thread.hpp"

#include <opencv2/imgproc.hpp>

#include "edgevision/core/logging.hpp"

namespace edgevision {

CaptureThread::CaptureThread(std::unique_ptr<FrameSource> source, std::size_t queue_capacity)
    : source_(std::move(source)), queue_(queue_capacity) {}

CaptureThread::~CaptureThread() { stop(); }

bool CaptureThread::start(std::string* error) {
  if (running_.load()) {
    return true;
  }
  if (!source_->open(error)) {
    return false;
  }
  running_.store(true);
  worker_ = std::thread(&CaptureThread::run, this);
  return true;
}

void CaptureThread::stop() {
  if (!running_.exchange(false)) {
    return;
  }
  queue_.close();
  if (worker_.joinable()) {
    worker_.join();
  }
  source_->close();
}

bool CaptureThread::reopen_source() {
  for (int attempt = 1; attempt <= 2; ++attempt) {
    std::string error;
    if (source_->reopen(&error)) {
      LOG_INFO("capture device reopened on attempt %d", attempt);
      return true;
    }
    LOG_WARN("reopen attempt %d failed: %s", attempt, error.c_str());
  }
  return false;
}

void CaptureThread::run() {
  std::uint64_t next_id = 0;
  int consecutive_failures = 0;
  while (running_.load()) {
    const Clock::time_point begin = Clock::now();
    cv::Mat frame;
    std::string error;
    if (!source_->next(&frame, &error)) {
      ++consecutive_failures;
      last_error_ = error;
      if (consecutive_failures < kMaxReadFailures && reopen_source()) {
        consecutive_failures = 0;
        continue;
      }
      LOG_ERROR("capture stopped after %d failures: %s", consecutive_failures, error.c_str());
      running_.store(false);
      queue_.close();
      return;
    }
    consecutive_failures = 0;

    CapturedFrame captured;
    captured.id = next_id++;
    captured.captured_at = begin;
    captured.read_time = Clock::now() - begin;

    // Some backends hand out four channel frames (BGRx). Strip the alpha plane
    // once, here, so every later stage can assume CV_8UC3.
    if (frame.channels() == 4) {
      cv::cvtColor(frame, captured.bgr, cv::COLOR_BGRA2BGR);
    } else if (frame.channels() == 3) {
      captured.bgr = frame;
    } else {
      LOG_WARN("dropping frame with %d channels", frame.channels());
      continue;
    }

    queue_.push(std::move(captured));
  }
}

bool CaptureThread::fetch(CapturedFrame* frame, std::chrono::milliseconds timeout) {
  return queue_.pop(frame, timeout);
}

}  // namespace edgevision
