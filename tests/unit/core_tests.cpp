#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "edgevision/core/geometry.hpp"
#include "edgevision/core/hungarian.hpp"
#include "edgevision/core/types.hpp"
#include "edgevision/tracker/deep_sort_tracker.hpp"
#include "edgevision/tracker/kalman_filter.hpp"
#include "tests/test_harness.hpp"

using namespace edgevision;

namespace {

BoundingBox make_box(float x, float y, float w, float h) {
  BoundingBox box;
  box.x = x;
  box.y = y;
  box.width = w;
  box.height = h;
  return box;
}

}  // namespace

EV_TEST(geometry, iou_identical_boxes) {
  const BoundingBox box = make_box(10.0F, 20.0F, 40.0F, 30.0F);
  EV_CHECK_NEAR(iou(box, box), 1.0, 1e-6);
}

EV_TEST(geometry, iou_disjoint_boxes) {
  EV_CHECK_NEAR(iou(make_box(0, 0, 10, 10), make_box(20, 20, 10, 10)), 0.0, 1e-6);
}

EV_TEST(geometry, iou_half_overlap) {
  // Two 10x10 boxes sharing half their area -> 50 / 150.
  EV_CHECK_NEAR(iou(make_box(0, 0, 10, 10), make_box(5, 0, 10, 10)), 1.0 / 3.0, 1e-5);
}

EV_TEST(geometry, iou_degenerate_box_is_zero) {
  EV_CHECK_NEAR(iou(make_box(0, 0, 0, 0), make_box(0, 0, 10, 10)), 0.0, 1e-6);
}

int main() {
  std::printf("[==========] edgevision unit tests\n");
  return test::run_all("edgevision") == 0 ? 0 : 1;
}
