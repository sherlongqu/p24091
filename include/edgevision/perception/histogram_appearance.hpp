#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "edgevision/tracker/appearance.hpp"

namespace edgevision {

/// Cheap colour distribution descriptor.
///
/// A full re-identification network would be the DeepSORT default, but on the
/// Nano it costs more than the detector itself. A 4x4 spatially aware HSV
/// histogram is enough to tell two people apart in the scenes this system is
/// deployed in, and it costs well under a millisecond per box on the CPU.
class HistogramAppearanceExtractor final : public AppearanceExtractor {
 public:
  struct Options {
    int bins_hue = 12;
    int bins_saturation = 4;
    int grid = 4;
    int min_box_size = 12;
  };

  HistogramAppearanceExtractor();
  explicit HistogramAppearanceExtractor(const Options& options);

  AppearanceFeature extract(const std::vector<std::uint8_t>& image, int width, int height,
                            const BoundingBox& box) override;

  /// Extracts from an OpenCV frame directly; this is the path used by the app.
  AppearanceFeature extract(const cv::Mat& bgr, const BoundingBox& box);

 private:
  Options options_;
};

}  // namespace edgevision
