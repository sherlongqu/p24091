#pragma once

#include <array>

#include "edgevision/core/types.hpp"

namespace edgevision {

/// State vector of the DeepSORT motion model, using the same parametrisation as
/// SORT so that the numbers in the filter are easy to reason about:
///
///   [ cx, cy, aspect_ratio, height, vcx, vcy, vaspect, vheight ]
///
/// The bounding box is recovered as
///   w = aspect * height, x = cx - w / 2, y = cy - height / 2.
struct KalmanState {
  std::array<float, 8> mean{};
  std::array<float, 64> covariance{};  // row major 8x8

  float& operator[](int index) { return mean[static_cast<std::size_t>(index)]; }
  float operator[](int index) const { return mean[static_cast<std::size_t>(index)]; }
  float& cov(int row, int col) { return covariance[static_cast<std::size_t>(row * 8 + col)]; }
  float cov(int row, int col) const { return covariance[static_cast<std::size_t>(row * 8 + col)]; }
};

/// Constant velocity Kalman filter operating on bounding boxes.
///
/// All matrices are small and fixed size, so the implementation keeps them on
/// the stack and inlines in the tracker loop. No heap allocation happens after
/// construction.
class KalmanFilter {
 public:
  KalmanFilter();
  explicit KalmanFilter(float process_noise);

  /// Builds a state from an observed box. The filter is initialised with zero
  /// velocity and a covariance proportional to the box extent.
  KalmanState initiate(const BoundingBox& box) const;

  /// Advances the state by one time step. `dt` is expressed in frames so the
  /// default of 1.0 matches the fixed camera rate.
  void predict(KalmanState* state, float dt = 1.0F) const;

  /// Corrects the state with a measured box. Returns false when the innovation
  /// is rejected (only used when `gate` is enabled).
  bool update(KalmanState* state, const BoundingBox& box) const;

  /// Squared Mahalanobis distance between the projected measurement and the
  /// given box. Used to reject implausible associations before assignment.
  float gating_distance(const KalmanState& state, const BoundingBox& box) const;

  static BoundingBox to_box(const KalmanState& state);

  /// Chi-square threshold for 4 degrees of freedom at 95% confidence. Boxes
  /// whose gating distance exceeds this value are considered impossible.
  static constexpr float kGatingThreshold = 9.4877F;

 private:
  float process_noise_;
};

}  // namespace edgevision
