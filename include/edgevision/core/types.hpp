#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edgevision {

/// Monotonic clock used for every latency measurement in the pipeline.
using Clock = std::chrono::steady_clock;

/// Wall clock, used only where a human readable timestamp is required.
using WallClock = std::chrono::system_clock;

/// Axis aligned rectangle in pixel coordinates. `x`/`y` is the top-left corner,
/// `width`/`height` are positive extents. The struct is deliberately free of
/// OpenCV types so that the tracker can be unit tested on a workstation.
struct BoundingBox {
  float x = 0.0F;
  float y = 0.0F;
  float width = 0.0F;
  float height = 0.0F;

  float left() const { return x; }
  float top() const { return y; }
  float right() const { return x + width; }
  float bottom() const { return y + height; }
  float center_x() const { return x + width * 0.5F; }
  float center_y() const { return y + height * 0.5F; }
  float area() const { return width > 0.0F && height > 0.0F ? width * height : 0.0F; }
};

/// Normalised appearance descriptor attached to a detection. Empty when
/// appearance matching is disabled or the extractor failed on a tiny crop.
struct AppearanceFeature {
  std::vector<float> values;

  bool empty() const { return values.empty(); }
};

/// A single detected object in image coordinates.
struct Detection {
  BoundingBox box;
  float score = 0.0F;
  int class_id = 0;
  AppearanceFeature appearance;
};

/// Result of the association stage: a bounding box with a persistent identity.
struct TrackedObject {
  int track_id = 0;
  BoundingBox box;
  int class_id = 0;
  float score = 0.0F;
  /// True when this track was already confirmed before the current frame.
  bool confirmed = false;
};

/// Timing of one pipeline iteration, in microseconds. Shared between the
/// detector, the tracker and the metrics collector so that they do not each
/// define their own flavour of the same numbers.
struct StageTimings {
  float capture_us = 0.0F;
  float preprocess_us = 0.0F;
  float inference_us = 0.0F;
  float postprocess_us = 0.0F;
  float tracking_us = 0.0F;
  int detections = 0;
  int tracks = 0;
};

/// Camera frame passed through the pipeline. `image` is owned by the caller and
/// stays valid for the duration of a single stage.
struct Frame {
  std::uint64_t frame_id = 0;
  Clock::time_point captured_at{};
  std::vector<std::uint8_t> image;
};

}  // namespace edgevision
