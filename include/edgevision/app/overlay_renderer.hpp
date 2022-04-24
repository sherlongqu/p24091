#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "edgevision/core/types.hpp"

namespace edgevision {

/// Draws detections and track ids on a copy of the frame.
///
/// Kept separate from the pipeline so that recording and display can share the
/// same annotated image, and so that the drawing can be disabled entirely on a
/// headless deployment where the per frame copy is pure overhead.
class OverlayRenderer {
 public:
  struct Options {
    bool draw_detections = false;
    bool draw_tracks = true;
    bool draw_trajectories = true;
    float font_scale = 0.5F;
    int line_thickness = 2;
  };

  explicit OverlayRenderer(const Options& options);

  /// Returns a new image; the input is not modified.
  cv::Mat render(const cv::Mat& frame, const std::vector<Detection>& detections,
                 const std::vector<TrackedObject>& tracks) const;

  /// Colour for a given track id, stable across runs.
  static cv::Scalar color_for_id(int track_id);

 private:
  Options options_;
};

}  // namespace edgevision
