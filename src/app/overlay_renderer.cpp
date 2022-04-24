#include "edgevision/app/overlay_renderer.hpp"

#include <algorithm>
#include <array>
#include <cstdio>

#include <opencv2/imgproc.hpp>

namespace edgevision {
namespace {

constexpr std::array<std::array<int, 3>, 10> kPalette = {{
    {255, 99, 71},   // tomato
    {60, 179, 113},  // medium sea green
    {30, 144, 255},  // dodger blue
    {255, 215, 0},   // gold
    {186, 85, 211},  // medium orchid
    {255, 140, 0},   // dark orange
    {0, 206, 209},   // dark turquoise
    {220, 20, 60},   // crimson
    {154, 205, 50},  // yellow green
    {123, 104, 238}, // medium slate blue
}};

}  // namespace

OverlayRenderer::OverlayRenderer(const Options& options) : options_(options) {}

cv::Scalar OverlayRenderer::color_for_id(int track_id) {
  const std::size_t index = static_cast<std::size_t>(std::max(track_id, 0)) % kPalette.size();
  const auto& rgb = kPalette[index];
  return cv::Scalar(rgb[2], rgb[1], rgb[0]);
}

cv::Mat OverlayRenderer::render(const cv::Mat& frame, const std::vector<Detection>& detections,
                                const std::vector<TrackedObject>& tracks) const {
  cv::Mat canvas;
  if (!options_.draw_tracks && !options_.draw_detections) {
    return frame.clone();
  }
  canvas = frame.clone();

  if (options_.draw_detections) {
    for (const auto& detection : detections) {
      const cv::Rect rect(static_cast<int>(detection.box.x), static_cast<int>(detection.box.y),
                          static_cast<int>(detection.box.width),
                          static_cast<int>(detection.box.height));
      cv::rectangle(canvas, rect, cv::Scalar(128, 128, 128), 1);
    }
  }

  for (const auto& track : tracks) {
    const cv::Scalar color = color_for_id(track.track_id);
    const cv::Rect rect(static_cast<int>(track.box.x), static_cast<int>(track.box.y),
                        static_cast<int>(track.box.width), static_cast<int>(track.box.height));
    cv::rectangle(canvas, rect, color, options_.line_thickness);

    char label[64];
    std::snprintf(label, sizeof(label), "id=%d %.2f", track.track_id, track.score);
    const int baseline = 0;
    const cv::Size text =
        cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, options_.font_scale, 1, &baseline);
    const int top = std::max(rect.y - text.height - 4, 0);
    cv::rectangle(canvas, cv::Rect(rect.x, top, text.width + 4, text.height + 4), color, cv::FILLED);
    cv::putText(canvas, label, cv::Point(rect.x + 2, top + text.height + 1),
                cv::FONT_HERSHEY_SIMPLEX, options_.font_scale, cv::Scalar(20, 20, 20), 1,
                cv::LINE_AA);
  }

  return canvas;
}

}  // namespace edgevision
