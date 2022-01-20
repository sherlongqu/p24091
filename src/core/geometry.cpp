#include "edgevision/core/geometry.hpp"

#include <algorithm>

#include "edgevision/core/types.hpp"

namespace edgevision {
namespace {

float intersection_area(const BoundingBox& a, const BoundingBox& b) {
  const float x1 = std::max(a.left(), b.left());
  const float y1 = std::max(a.top(), b.top());
  const float x2 = std::min(a.right(), b.right());
  const float y2 = std::min(a.bottom(), b.bottom());
  if (x2 <= x1 || y2 <= y1) {
    return 0.0F;
  }
  return (x2 - x1) * (y2 - y1);
}

BoundingBox shrink(const BoundingBox& box, float tolerance) {
  const float dx = box.width * tolerance * 0.5F;
  const float dy = box.height * tolerance * 0.5F;
  BoundingBox shrunk;
  shrunk.x = box.x + dx;
  shrunk.y = box.y + dy;
  shrunk.width = box.width - 2.0F * dx;
  shrunk.height = box.height - 2.0F * dy;
  return shrunk;
}

}  // namespace

float iou(const BoundingBox& a, const BoundingBox& b) {
  const float inter = intersection_area(a, b);
  if (inter <= 0.0F) {
    return 0.0F;
  }
  const float uni = a.area() + b.area() - inter;
  return uni > 0.0F ? inter / uni : 0.0F;
}

float iou_tolerant(const BoundingBox& a, const BoundingBox& b, float tolerance) {
  tolerance = std::min(std::max(tolerance, 0.0F), 0.9F);
  if (tolerance <= 0.0F) {
    return iou(a, b);
  }
  return iou(shrink(a, tolerance), shrink(b, tolerance));
}

}  // namespace edgevision
