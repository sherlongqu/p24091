#pragma once

#include <cstdint>
#include <vector>

#include "edgevision/core/types.hpp"

namespace edgevision {

/// Contract for appearance feature extractors. `image` is the raw frame, `box`
/// the region of interest in the same coordinate system.
class AppearanceExtractor {
 public:
  virtual ~AppearanceExtractor() = default;
  virtual AppearanceFeature extract(const std::vector<std::uint8_t>& image, int width, int height,
                                    const BoundingBox& box) = 0;
};

/// Returns an empty feature. Used when appearance matching is disabled, in
/// which case the tracker falls back to motion only association.
class NullAppearanceExtractor final : public AppearanceExtractor {
 public:
  AppearanceFeature extract(const std::vector<std::uint8_t>& image, int width, int height,
                            const BoundingBox& box) override;
};

/// Cosine distance in [0, 2]; 0 means identical. If either feature is empty the
/// distance is 1.0 (maximally dissimilar) so callers can treat missing
/// descriptors uniformly.
float appearance_distance(const AppearanceFeature& a, const AppearanceFeature& b);

}  // namespace edgevision
