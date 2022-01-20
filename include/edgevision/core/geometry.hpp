#pragma once

#include "edgevision/core/types.hpp"

namespace edgevision {

/// Intersection over union of two boxes. Returns 0 for degenerate input.
float iou(const BoundingBox& a, const BoundingBox& b);

/// Intersection over union computed on the same boxes, but with an optional
/// tolerance that shrinks each box before measuring. Used by the low score
/// association pass where boxes are noisy.
float iou_tolerant(const BoundingBox& a, const BoundingBox& b, float tolerance);

}  // namespace edgevision
