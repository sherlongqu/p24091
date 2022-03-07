#include "edgevision/tracker/deep_sort_tracker.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "edgevision/core/geometry.hpp"
#include "edgevision/core/hungarian.hpp"
#include "edgevision/core/logging.hpp"

namespace edgevision {
namespace {

// Cost for an association that violates the IoU / appearance / motion gate.
// Large enough that the assignment avoids it whenever a feasible alternative
// exists, small enough to keep the solver numerically well behaved.
constexpr float kInfeasibleCost = 1e6F;

void erase_value(std::vector<int>* values, int value) {
  values->erase(std::remove(values->begin(), values->end(), value), values->end());
}

}  // namespace

Track::Track(int track_id, const BoundingBox& box, int class_id, float score,
             const AppearanceFeature& appearance)
    : id_(track_id), class_id_(class_id), score_(score), appearance_(appearance) {
  KalmanFilter init_filter;
  kalman_ = init_filter.initiate(box);
  predicted_box_ = KalmanFilter::to_box(kalman_);
  history_.push_back(box);
}

void Track::predict(const KalmanFilter& filter, float dt) {
  filter.predict(&kalman_, dt);
  predicted_box_ = KalmanFilter::to_box(kalman_);
  advance_age();
  time_since_update_ += 1;
}

void Track::update(const KalmanFilter& filter, const Detection& detection) {
  if (!filter.update(&kalman_, detection.box)) {
    // A singular innovation covariance can only come from a degenerate box.
    // Re-initialising is better than letting the state drift forever.
    kalman_ = filter.initiate(detection.box);
  }
  predicted_box_ = KalmanFilter::to_box(kalman_);
  score_ = detection.score;
  class_id_ = detection.class_id;
  if (!detection.appearance.empty()) {
    appearance_ = detection.appearance;
  }
  mark_hit();
}

void Track::push_history(std::size_t max_length) {
  history_.push_back(predicted_box_);
  while (history_.size() > max_length) {
    history_.pop_front();
  }
}

DeepSORTTracker::DeepSORTTracker(const TrackerConfig& config) : config_(config) {
  if (config_.max_age < 1) {
    config_.max_age = 1;
  }
  if (config_.n_init < 1) {
    config_.n_init = 1;
  }
}

void DeepSORTTracker::set_appearance_extractor(
    std::shared_ptr<AppearanceExtractor> extractor) {
  extractor_ = std::move(extractor);
}

void DeepSORTTracker::reset() {
  tracks_.clear();
  next_id_ = 1;
}

std::vector<TrackedObject> DeepSORTTracker::update(const std::vector<Detection>& detections) {
  // 1. Motion: every existing track is advanced by one frame.
  for (auto& track : tracks_) {
    track.predict(filter_);
  }

  std::vector<int> high_indices;
  high_indices.reserve(detections.size());
  for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
    const float score = detections[static_cast<std::size_t>(i)].score;
    if (score >= config_.high_score_threshold) {
      high_indices.push_back(i);
    }
  }

  std::vector<int> confirmed_indices;
  std::vector<int> tentative_indices;
  for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
    if (tracks_[static_cast<std::size_t>(i)].is_confirmed()) {
      confirmed_indices.push_back(i);
    } else {
      tentative_indices.push_back(i);
    }
  }

  std::vector<int> remaining_high = high_indices;
  std::vector<int> unmatched_confirmed;

  // 2. Confirmed tracks against high score detections.
  if (!confirmed_indices.empty() && !high_indices.empty()) {
    const Association assoc = associate(confirmed_indices, high_indices, detections,
                                        config_.match_iou_threshold, config_.enable_appearance);
    for (const auto& match : assoc.matches) {
      Track& track = tracks_[static_cast<std::size_t>(match.first)];
      track.update(filter_, detections[static_cast<std::size_t>(match.second)]);
      track.push_history(static_cast<std::size_t>(config_.max_trajectory_length));
      erase_value(&remaining_high, match.second);
    }
    unmatched_confirmed = assoc.unmatched_tracks;
  } else {
    unmatched_confirmed = confirmed_indices;
  }

  // 4. Tentative tracks against the high score detections that are left.
  if (!tentative_indices.empty() && !remaining_high.empty()) {
    const Association assoc = associate(tentative_indices, remaining_high, detections,
                                        config_.match_iou_threshold, config_.enable_appearance);
    for (const auto& match : assoc.matches) {
      Track& track = tracks_[static_cast<std::size_t>(match.first)];
      track.update(filter_, detections[static_cast<std::size_t>(match.second)]);
      track.push_history(static_cast<std::size_t>(config_.max_trajectory_length));
      erase_value(&remaining_high, match.second);
    }
  }

  // 5. Birth: brand new objects start as tentative tracks.
  for (int index : remaining_high) {
    const Detection& detection = detections[static_cast<std::size_t>(index)];
    if (detection.score < config_.new_track_threshold) {
      continue;
    }
    tracks_.emplace_back(next_id_++, detection.box, detection.class_id, detection.score,
                         detection.appearance);
    tracks_.back().push_history(static_cast<std::size_t>(config_.max_trajectory_length));
  }

  // 6. Age every track that was not observed on this frame.
  for (auto& track : tracks_) {
    if (track.time_since_update() > 0) {
      track.mark_missed();
    }
  }

  const std::vector<TrackedObject> output = collect_output();
  remove_deleted_tracks();
  return output;
}

DeepSORTTracker::Association DeepSORTTracker::associate(const std::vector<int>& track_indices,
                                                        const std::vector<int>& detection_indices,
                                                        const std::vector<Detection>& detections,
                                                        float iou_threshold,
                                                        bool use_appearance) const {
  Association result;
  if (track_indices.empty() || detection_indices.empty()) {
    result.unmatched_tracks = track_indices;
    result.unmatched_detections = detection_indices;
    return result;
  }

  const int num_tracks = static_cast<int>(track_indices.size());
  const int num_detections = static_cast<int>(detection_indices.size());
  std::vector<std::vector<float>> cost(
      static_cast<std::size_t>(num_tracks),
      std::vector<float>(static_cast<std::size_t>(num_detections), kInfeasibleCost));

  for (int r = 0; r < num_tracks; ++r) {
    const Track& track =
        tracks_[static_cast<std::size_t>(track_indices[static_cast<std::size_t>(r)])];
    const BoundingBox predicted = track.predicted_box();
    for (int c = 0; c < num_detections; ++c) {
      const Detection& detection = detections[static_cast<std::size_t>(
          detection_indices[static_cast<std::size_t>(c)])];

      const float overlap = iou(predicted, detection.box);
      if (overlap < iou_threshold) {
        continue;
      }
      if (use_appearance && !detection.appearance.empty() && !track.appearance().empty()) {
        const float appearance =
            appearance_distance(track.appearance(), detection.appearance);
        if (appearance > config_.appearance_threshold) {
          continue;
        }
        const float motion_cost = 1.0F - overlap;
        cost[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
            (1.0F - config_.appearance_weight) * motion_cost +
            config_.appearance_weight * appearance;
      } else {
        cost[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] = 1.0F - overlap;
      }
    }
  }

  const auto pairs = solve_assignment(cost);
  std::vector<char> row_used(static_cast<std::size_t>(num_tracks), 0);
  std::vector<char> col_used(static_cast<std::size_t>(num_detections), 0);
  for (const auto& pair : pairs) {
    const float value =
        cost[static_cast<std::size_t>(pair.first)][static_cast<std::size_t>(pair.second)];
    if (value >= kInfeasibleCost) {
      continue;
    }
    result.matches.emplace_back(track_indices[static_cast<std::size_t>(pair.first)],
                                detection_indices[static_cast<std::size_t>(pair.second)]);
    row_used[static_cast<std::size_t>(pair.first)] = 1;
    col_used[static_cast<std::size_t>(pair.second)] = 1;
  }

  for (int r = 0; r < num_tracks; ++r) {
    if (row_used[static_cast<std::size_t>(r)] == 0) {
      result.unmatched_tracks.push_back(track_indices[static_cast<std::size_t>(r)]);
    }
  }
  for (int c = 0; c < num_detections; ++c) {
    if (col_used[static_cast<std::size_t>(c)] == 0) {
      result.unmatched_detections.push_back(detection_indices[static_cast<std::size_t>(c)]);
    }
  }
  return result;
}

std::vector<TrackedObject> DeepSORTTracker::collect_output() {
  std::vector<TrackedObject> output;
  output.reserve(tracks_.size());
  for (auto& track : tracks_) {
    // Promotions and expirations are applied here, right before the output is
    // built: a track is confirmed on the frame of its n_init-th hit and a
    // confirmed track is retired as soon as it has been missing too long.
    if (track.state() == Track::State::kTentative && track.hit_streak() >= config_.n_init) {
      track.set_state(Track::State::kConfirmed);
    }
    if (track.is_confirmed() && track.missed_frames() >= config_.max_age) {
      track.set_state(Track::State::kDeleted);
      continue;
    }
    if (track.is_deleted()) {
      continue;
    }
    // A confirmed track that was not observed on this frame is coasting on the
    // motion model. It is kept alive internally for `max_age` frames so the id
    // survives short occlusions, but it is not reported as an observation.
    if (!track.is_confirmed() || track.time_since_update() > 0) {
      continue;
    }
    TrackedObject object;
    object.track_id = track.id();
    object.box = track.predicted_box();
    object.class_id = track.class_id();
    object.score = track.score();
    object.confirmed = true;
    output.push_back(object);
  }
  return output;
}

void DeepSORTTracker::remove_deleted_tracks() {
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                               [](const Track& track) { return track.is_deleted(); }),
                tracks_.end());
}

}  // namespace edgevision
