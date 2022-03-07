#pragma once

#include <cstddef>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

#include "edgevision/core/config.hpp"
#include "edgevision/core/types.hpp"
#include "edgevision/tracker/appearance.hpp"
#include "edgevision/tracker/kalman_filter.hpp"

namespace edgevision {

/// A single object hypothesis. Tracks move through
/// Tentative -> Confirmed -> Deleted; only confirmed tracks are reported to the
/// rest of the system, which is what suppresses flickering one-frame boxes.
class Track {
 public:
  enum class State { kTentative, kConfirmed, kDeleted };

  Track(int track_id, const BoundingBox& box, int class_id, float score,
        const AppearanceFeature& appearance);

  int id() const { return id_; }
  int class_id() const { return class_id_; }
  float score() const { return score_; }
  State state() const { return state_; }
  bool is_confirmed() const { return state_ == State::kConfirmed; }
  bool is_deleted() const { return state_ == State::kDeleted; }

  void set_state(State state) { state_ = state; }
  const AppearanceFeature& appearance() const { return appearance_; }

  /// Motion model for this track.
  const KalmanState& kalman_state() const { return kalman_; }

  /// Box predicted by the motion model for the current frame.
  BoundingBox predicted_box() const { return predicted_box_; }

  /// Runs the motion model forward by `dt` frames.
  void predict(const KalmanFilter& filter, float dt = 1.0F);

  /// Fuses a matched detection into the filter.
  void update(const KalmanFilter& filter, const Detection& detection);

  void mark_missed() { missed_frames_ += 1; }
  void mark_hit() {
    hit_streak_ += 1;
    missed_frames_ = 0;
    time_since_update_ = 0;
  }
  int missed_frames() const { return missed_frames_; }
  int hit_streak() const { return hit_streak_; }
  int age() const { return age_; }
  void advance_age() { age_ += 1; }
    /// Frames since the last detection was fused. Zero means the box was observed
  /// on this frame, which is what the caller uses to decide what to draw.
  int time_since_update() const { return time_since_update_; }

  /// Appends the current box to the trajectory buffer, keeping at most
  /// `max_length` points.
  void push_history(std::size_t max_length);
  const std::deque<BoundingBox>& history() const { return history_; }

 private:
  int id_;
  int class_id_;
  float score_;
  State state_ = State::kTentative;
  KalmanState kalman_{};
  BoundingBox predicted_box_;
  AppearanceFeature appearance_;
  int missed_frames_ = 0;
  int hit_streak_ = 0;
  int age_ = 0;
  int time_since_update_ = 0;

  std::deque<BoundingBox> history_;
};

/// DeepSORT style multi object tracker.
///
/// Association per frame:
///   1. every existing track is advanced with the motion model;
///   2. confirmed tracks are matched against detections above the high score
///      threshold, using (1 - IoU) as the cost;
///   3. unmatched tentative tracks are matched against the remaining
///      detections;
///   4. everything left becomes a new tentative track.
class DeepSORTTracker {
 public:
  explicit DeepSORTTracker(const TrackerConfig& config);

  /// Optional appearance extractor, owned by the tracker after this call.
  void set_appearance_extractor(std::shared_ptr<AppearanceExtractor> extractor);

  /// Advances all tracks by one frame and associates `detections`.
  std::vector<TrackedObject> update(const std::vector<Detection>& detections);

  /// Removes every track and resets the id counter. Used when a stream is
  /// restarted by the hot reload path.
  void reset();

  std::size_t track_count() const { return tracks_.size(); }

 private:
  struct Association {
    std::vector<std::pair<int, int>> matches;  // [track index, detection index]
    std::vector<int> unmatched_tracks;
    std::vector<int> unmatched_detections;
  };

  Association associate(const std::vector<int>& track_indices,
                        const std::vector<int>& detection_indices,
                        const std::vector<Detection>& detections, float iou_threshold,
                        bool use_appearance) const;

  std::vector<TrackedObject> collect_output();
  void remove_deleted_tracks();

  TrackerConfig config_;
  KalmanFilter filter_;
  std::vector<Track> tracks_;
  std::shared_ptr<AppearanceExtractor> extractor_;
  int next_id_ = 1;
};

}  // namespace edgevision
