#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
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

Detection make_detection(float x, float y, float w, float h, float score) {
  Detection detection;
  detection.box = make_box(x, y, w, h);
  detection.score = score;
  return detection;
}

/// Brute force minimum assignment over all permutations of columns. Only usable
/// for tiny matrices; it is the oracle for the Hungarian tests.
float brute_force_cost(const std::vector<std::vector<float>>& cost) {
  const int rows = static_cast<int>(cost.size());
  const int cols = static_cast<int>(cost.front().size());
  std::vector<int> perm(static_cast<std::size_t>(cols));
  for (int i = 0; i < cols; ++i) {
    perm[static_cast<std::size_t>(i)] = i;
  }
  float best = std::numeric_limits<float>::max();
  do {
    float total = 0.0F;
    for (int r = 0; r < rows; ++r) {
      total += cost[static_cast<std::size_t>(r)][static_cast<std::size_t>(perm[
          static_cast<std::size_t>(r)])];
    }
    best = std::min(best, total);
  } while (std::next_permutation(perm.begin(), perm.end()));
  return best;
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

EV_TEST(hungarian, identity_is_optimal) {
  const std::vector<std::vector<float>> cost = {{0.0F, 1.0F, 2.0F},
                                                {1.0F, 0.0F, 2.0F},
                                                {2.0F, 2.0F, 0.0F}};
  const auto pairs = solve_assignment(cost);
  EV_CHECK(pairs.size() == 3);
  float total = 0.0F;
  for (const auto& pair : pairs) {
    total += cost[static_cast<std::size_t>(pair.first)][static_cast<std::size_t>(pair.second)];
  }
  EV_CHECK_NEAR(total, 0.0, 1e-6);
}

EV_TEST(hungarian, rectangular_more_rows_than_columns) {
  const std::vector<std::vector<float>> cost = {{0.1F, 0.9F}, {0.8F, 0.2F}, {0.4F, 0.4F}};
  const auto pairs = solve_assignment(cost);
  EV_CHECK(pairs.size() == 2);
  float total = 0.0F;
  for (const auto& pair : pairs) {
    total += cost[static_cast<std::size_t>(pair.first)][static_cast<std::size_t>(pair.second)];
  }
  EV_CHECK_NEAR(total, 0.3, 1e-5);
}

EV_TEST(hungarian, matches_brute_force_on_random_matrices) {
  std::mt19937 rng(20240930U);
  std::uniform_real_distribution<float> cost_dist(0.0F, 1.0F);
  for (int trial = 0; trial < 50; ++trial) {
    const int rows = 1 + static_cast<int>(rng() % 5U);
    const int cols = rows + (static_cast<int>(rng() % 3U) == 0 ? 1 : 0);
    std::vector<std::vector<float>> cost(static_cast<std::size_t>(rows),
                                         std::vector<float>(static_cast<std::size_t>(cols)));
    for (auto& row : cost) {
      for (auto& value : row) {
        value = cost_dist(rng);
      }
    }
    const auto pairs = solve_assignment(cost);
    EV_CHECK(static_cast<int>(pairs.size()) == std::min(rows, cols));
    float total = 0.0F;
    for (const auto& pair : pairs) {
      total += cost[static_cast<std::size_t>(pair.first)][static_cast<std::size_t>(pair.second)];
    }
    EV_CHECK_NEAR(total, brute_force_cost(cost), 1e-4);
  }
}

EV_TEST(kalman, initiate_round_trips_box) {
  KalmanFilter filter;
  const BoundingBox box = make_box(100.0F, 50.0F, 40.0F, 80.0F);
  const BoundingBox restored = KalmanFilter::to_box(filter.initiate(box));
  EV_CHECK_NEAR(restored.x, box.x, 1e-3);
  EV_CHECK_NEAR(restored.y, box.y, 1e-3);
  EV_CHECK_NEAR(restored.width, box.width, 1e-3);
  EV_CHECK_NEAR(restored.height, box.height, 1e-3);
}

EV_TEST(kalman, prediction_follows_constant_velocity) {
  KalmanFilter filter;
  KalmanState state = filter.initiate(make_box(0.0F, 0.0F, 40.0F, 80.0F));
  // Feed a box moving 5 px per frame for 20 frames.
  for (int frame = 1; frame <= 20; ++frame) {
    filter.predict(&state);
    filter.update(&state, make_box(5.0F * frame, 0.0F, 40.0F, 80.0F));
  }
  filter.predict(&state);
  const BoundingBox predicted = KalmanFilter::to_box(state);
  // The next box should be near x = 105. The estimate lags the measurement
  // slightly because the filter starts with zero velocity.
  EV_CHECK_NEAR(predicted.x, 105.0, 5.0);
}

EV_TEST(kalman, gating_rejects_distant_measurement) {
  KalmanFilter filter;
  const KalmanState state = filter.initiate(make_box(0.0F, 0.0F, 40.0F, 80.0F));
  const float near_distance = filter.gating_distance(state, make_box(2.0F, 2.0F, 40.0F, 80.0F));
  const float far_distance = filter.gating_distance(state, make_box(400.0F, 0.0F, 40.0F, 80.0F));
  EV_CHECK(near_distance < KalmanFilter::kGatingThreshold);
  EV_CHECK(far_distance > KalmanFilter::kGatingThreshold);
}

EV_TEST(tracker, confirmed_after_n_init_detections) {
  TrackerConfig config;
  DeepSORTTracker tracker(config);
  std::vector<TrackedObject> tracks;
  for (int frame = 0; frame < config.n_init; ++frame) {
    tracks = tracker.update({make_detection(10.0F, 10.0F, 50.0F, 100.0F, 0.9F)});
  }
  // A track needs n_init consecutive hits; it is reported from the frame after
  // the last one, once it has been promoted to confirmed.
  EV_CHECK(tracks.empty());
  EV_CHECK(tracker.track_count() == 1);

  tracks = tracker.update({make_detection(10.0F, 10.0F, 50.0F, 100.0F, 0.9F)});
  EV_CHECK(tracks.size() == 1);
  EV_CHECK(tracks.front().track_id == 1);
}

EV_TEST(tracker, keeps_id_across_short_gap) {
  TrackerConfig config;
  config.max_age = 10;
  DeepSORTTracker tracker(config);
  std::vector<TrackedObject> tracks;
  for (int frame = 0; frame < 5; ++frame) {
    tracks = tracker.update({make_detection(10.0F, 10.0F, 50.0F, 100.0F, 0.9F)});
  }
  EV_CHECK(tracks.size() == 1);
  const int id = tracks.front().track_id;

  // Five frames without any detection: the track is kept but not reported.
  for (int frame = 0; frame < 5; ++frame) {
    tracks = tracker.update({});
  }
  EV_CHECK(tracks.empty());

  tracks = tracker.update({make_detection(12.0F, 10.0F, 50.0F, 100.0F, 0.9F)});
  EV_CHECK(tracks.size() == 1);
  EV_CHECK(tracks.front().track_id == id);
}

EV_TEST(tracker, separate_objects_get_separate_ids) {
  TrackerConfig config;
  DeepSORTTracker tracker(config);
  std::vector<TrackedObject> tracks;
  for (int frame = 0; frame < 5; ++frame) {
    tracks = tracker.update({make_detection(10.0F, 10.0F, 50.0F, 100.0F, 0.9F),
                             make_detection(400.0F, 10.0F, 50.0F, 100.0F, 0.9F)});
  }
  EV_CHECK(tracks.size() == 2);
  EV_CHECK(tracks[0].track_id != tracks[1].track_id);
}

EV_TEST(tracker, low_score_detection_does_not_create_track) {
  TrackerConfig config;
  DeepSORTTracker tracker(config);
  std::vector<TrackedObject> tracks;
  for (int frame = 0; frame < 3; ++frame) {
    tracks = tracker.update({make_detection(10.0F, 10.0F, 50.0F, 100.0F, 0.2F)});
  }
  EV_CHECK(tracks.empty());
  EV_CHECK(tracker.track_count() == 0);
}

EV_TEST(tracker, lost_track_is_removed_after_max_age) {
  TrackerConfig config;
  config.max_age = 3;
  DeepSORTTracker tracker(config);
  for (int frame = 0; frame < 5; ++frame) {
    tracker.update({make_detection(10.0F, 10.0F, 50.0F, 100.0F, 0.9F)});
  }
  EV_CHECK(tracker.track_count() == 1);
  // One miss short of max_age: the track is kept so that a re-detection can
  // restore the original id.
  for (int frame = 0; frame < config.max_age - 1; ++frame) {
    tracker.update({});
  }
  EV_CHECK(tracker.track_count() == 1);
  for (int frame = 0; frame < 2; ++frame) {
    tracker.update({});
  }
  EV_CHECK(tracker.track_count() == 0);
}

int main() {
  std::printf("[==========] edgevision unit tests\n");
  return test::run_all("edgevision") == 0 ? 0 : 1;
}
