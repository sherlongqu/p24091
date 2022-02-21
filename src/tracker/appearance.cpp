#include "edgevision/tracker/appearance.hpp"

#include <algorithm>
#include <cmath>

namespace edgevision {

AppearanceFeature NullAppearanceExtractor::extract(const std::vector<std::uint8_t>& image, int width,
                                                   int height, const BoundingBox& box) {
  (void)image;
  (void)width;
  (void)height;
  (void)box;
  return {};
}

float appearance_distance(const AppearanceFeature& a, const AppearanceFeature& b) {
  if (a.empty() || b.empty() || a.values.size() != b.values.size()) {
    return 1.0F;
  }
  float dot = 0.0F;
  float norm_a = 0.0F;
  float norm_b = 0.0F;
  for (std::size_t i = 0; i < a.values.size(); ++i) {
    dot += a.values[i] * b.values[i];
    norm_a += a.values[i] * a.values[i];
    norm_b += b.values[i] * b.values[i];
  }
  if (norm_a <= 0.0F || norm_b <= 0.0F) {
    return 1.0F;
  }
  const float similarity = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
  return 1.0F - std::min(std::max(similarity, -1.0F), 1.0F);
}

}  // namespace edgevision
