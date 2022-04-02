#include "edgevision/perception/histogram_appearance.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace edgevision {

HistogramAppearanceExtractor::HistogramAppearanceExtractor() = default;

HistogramAppearanceExtractor::HistogramAppearanceExtractor(const Options& options)
    : options_(options) {}

AppearanceFeature HistogramAppearanceExtractor::extract(const std::vector<std::uint8_t>& image,
                                                        int width, int height,
                                                        const BoundingBox& box) {
  if (image.empty() || width <= 0 || height <= 0) {
    return {};
  }
  cv::Mat view(height, width, CV_8UC3, const_cast<std::uint8_t*>(image.data()));
  return extract(view, box);
}

AppearanceFeature HistogramAppearanceExtractor::extract(const cv::Mat& bgr,
                                                        const BoundingBox& box) {
  if (bgr.empty()) {
    return {};
  }

  const int x = std::max(0, static_cast<int>(std::lround(box.x)));
  const int y = std::max(0, static_cast<int>(std::lround(box.y)));
  const int w = std::min(bgr.cols - x, static_cast<int>(std::lround(box.width)));
  const int h = std::min(bgr.rows - y, static_cast<int>(std::lround(box.height)));
  if (w < options_.min_box_size || h < options_.min_box_size) {
    return {};
  }

  cv::Mat roi = bgr(cv::Rect(x, y, w, h));
  cv::Mat hsv;
  cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);

  const int cells = std::max(1, options_.grid);
  const int cell_w = std::max(1, w / cells);
  const int cell_h = std::max(1, h / cells);
  const int bins_h = std::max(2, options_.bins_hue);
  const int bins_s = std::max(2, options_.bins_saturation);

  // One histogram per grid cell, concatenated. Spatial layout matters: a red
  // shirt above dark trousers must not hash to the same descriptor as the
  // reverse.
  AppearanceFeature feature;
  feature.values.reserve(static_cast<std::size_t>(cells * cells * bins_h * bins_s));

  const int channels[] = {0, 1};
  const int hist_size[] = {bins_h, bins_s};
  float hue_range[] = {0.0F, 180.0F};
  float saturation_range[] = {0.0F, 256.0F};
  const float* ranges[] = {hue_range, saturation_range};

  for (int row = 0; row < cells; ++row) {
    for (int col = 0; col < cells; ++col) {
      const int cx = col * cell_w;
      const int cy = row * cell_h;
      const int cw = (col == cells - 1) ? w - cx : cell_w;
      const int ch = (row == cells - 1) ? h - cy : cell_h;
      if (cw <= 0 || ch <= 0) {
        continue;
      }
      cv::Mat cell = hsv(cv::Rect(cx, cy, cw, ch));
      cv::MatND histogram;
      cv::calcHist(&cell, 1, channels, cv::Mat(), histogram, 2, hist_size, ranges, true, false);
      histogram = histogram.reshape(1, 1);
      // L1 normalisation makes the descriptor brightness and size invariant.
      const double sum = cv::sum(histogram)[0];
      if (sum <= 0.0) {
        continue;
      }
      for (int i = 0; i < histogram.cols; ++i) {
        feature.values.push_back(static_cast<float>(histogram.at<float>(0, i) / sum));
      }
    }
  }

  if (feature.values.empty()) {
    return {};
  }
  return feature;
}

}  // namespace edgevision
