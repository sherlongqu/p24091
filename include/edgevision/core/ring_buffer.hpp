#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <utility>

namespace edgevision {

/// Bounded blocking queue used between the capture thread and the inference
/// thread.
///
/// Real-time behaviour is more important than completeness here: when the
/// consumer falls behind, the producer drops the oldest item instead of
/// growing an unbounded backlog. Every drop is counted so that the metrics
/// layer can report how much of the stream was skipped.
template <typename T>
class RingBuffer {
 public:
  explicit RingBuffer(std::size_t capacity) : capacity_(capacity == 0 ? 1 : capacity) {}

  /// Inserts an item. Returns false when the queue is full and the policy is
  /// kBlock; with kDropOldest the oldest item is evicted and the call succeeds.
  bool push(T item) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (items_.size() >= capacity_) {
      items_.pop_front();
      ++dropped_;
    }
    items_.push_back(std::move(item));
    lock.unlock();
    not_empty_.notify_one();
    return true;
  }

  /// Waits up to `timeout` for an item. Returns false on timeout or when the
  /// buffer is closed and drained.
  template <typename Rep, typename Period>
  bool pop(T* out, const std::chrono::duration<Rep, Period>& timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!not_empty_.wait_for(lock, timeout, [this] { return closed_ || !items_.empty(); })) {
      return false;
    }
    if (items_.empty()) {
      return false;  // closed and drained
    }
    *out = std::move(items_.front());
    items_.pop_front();
    return true;
  }

  /// Pops without blocking. Returns false when empty.
  bool try_pop(T* out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (items_.empty()) {
      return false;
    }
    *out = std::move(items_.front());
    items_.pop_front();
    return true;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    not_empty_.notify_all();
  }

  bool closed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_;
  }

  std::size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return items_.size();
  }

  std::size_t capacity() const { return capacity_; }
  std::size_t dropped() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_;
  }

 private:
  const std::size_t capacity_;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_;
  std::deque<T> items_;
  std::size_t dropped_ = 0;
  bool closed_ = false;
};

}  // namespace edgevision
