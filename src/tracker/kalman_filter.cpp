#include "edgevision/tracker/kalman_filter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace edgevision {
namespace {

// Standard deviations from the original SORT configuration. Position is
// measured in units of the box height, velocity in units of box height per
// frame, which keeps the filter scale invariant across resolutions.
constexpr float kStdPosition = 1.0F / 20.0F;
constexpr float kStdVelocity = 1.0F / 160.0F;

constexpr int kDim = 8;
constexpr int kMeasDim = 4;

using Matrix8 = std::array<float, kDim * kDim>;
using Matrix4 = std::array<float, kMeasDim * kMeasDim>;
using Matrix48 = std::array<float, kMeasDim * kDim>;

/// Inverse of a 4x4 matrix via Gauss-Jordan elimination with partial pivoting.
/// Returns false for singular input; the caller treats that as a failed update.
bool invert4(const Matrix4& in, Matrix4* out) {
  std::array<float, kMeasDim * (2 * kMeasDim)> aug{};
  for (int r = 0; r < kMeasDim; ++r) {
    for (int c = 0; c < kMeasDim; ++c) {
      aug[static_cast<std::size_t>(r * 8 + c)] = in[static_cast<std::size_t>(r * kMeasDim + c)];
    }
    aug[static_cast<std::size_t>(r * 8 + kMeasDim + r)] = 1.0F;
  }

  for (int col = 0; col < kMeasDim; ++col) {
    int pivot = col;
    float best = std::fabs(aug[static_cast<std::size_t>(col * 8 + col)]);
    for (int r = col + 1; r < kMeasDim; ++r) {
      const float candidate = std::fabs(aug[static_cast<std::size_t>(r * 8 + col)]);
      if (candidate > best) {
        best = candidate;
        pivot = r;
      }
    }
    if (best < 1e-9F) {
      return false;
    }
    if (pivot != col) {
      for (int c = 0; c < 2 * kMeasDim; ++c) {
        std::swap(aug[static_cast<std::size_t>(col * 8 + c)],
                  aug[static_cast<std::size_t>(pivot * 8 + c)]);
      }
    }
    const float diag = aug[static_cast<std::size_t>(col * 8 + col)];
    for (int c = 0; c < 2 * kMeasDim; ++c) {
      aug[static_cast<std::size_t>(col * 8 + c)] /= diag;
    }
    for (int r = 0; r < kMeasDim; ++r) {
      if (r == col) {
        continue;
      }
      const float factor = aug[static_cast<std::size_t>(r * 8 + col)];
      if (factor == 0.0F) {
        continue;
      }
      for (int c = 0; c < 2 * kMeasDim; ++c) {
        aug[static_cast<std::size_t>(r * 8 + c)] -=
            factor * aug[static_cast<std::size_t>(col * 8 + c)];
      }
    }
  }

  for (int r = 0; r < kMeasDim; ++r) {
    for (int c = 0; c < kMeasDim; ++c) {
      (*out)[static_cast<std::size_t>(r * kMeasDim + c)] =
          aug[static_cast<std::size_t>(r * 8 + kMeasDim + c)];
    }
  }
  return true;
}

/// Symmetrises the covariance to keep it positive definite numerically; without
/// this, long runs slowly accumulate asymmetry from the rank-1 update.
void symmetrise(KalmanState* state) {
  for (int r = 0; r < kDim; ++r) {
    for (int c = r + 1; c < kDim; ++c) {
      const float avg = 0.5F * (state->cov(r, c) + state->cov(c, r));
      state->cov(r, c) = avg;
      state->cov(c, r) = avg;
    }
  }
}

}  // namespace

KalmanFilter::KalmanFilter() : KalmanFilter(0.0F) {}

KalmanFilter::KalmanFilter(float process_noise) : process_noise_(process_noise) {}

KalmanState KalmanFilter::initiate(const BoundingBox& box) const {
  KalmanState state;

  const float height = std::max(box.height, 1.0F);
  const float width = std::max(box.width, 1.0F);

  state[0] = box.center_x();
  state[1] = box.center_y();
  state[2] = width / height;
  state[3] = height;
  state[4] = 0.0F;
  state[5] = 0.0F;
  state[6] = 0.0F;
  state[7] = 0.0F;

  const std::array<float, 2 * kDim> std_dev = {
      kStdPosition * height, kStdPosition * height, 1e-2F, kStdPosition * height,
      kStdVelocity * height, kStdVelocity * height, 1e-5F, kStdVelocity * height};
  for (int i = 0; i < kDim; ++i) {
    state.cov(i, i) = std_dev[static_cast<std::size_t>(i)] *
                      std_dev[static_cast<std::size_t>(i)];
  }
  return state;
}

void KalmanFilter::predict(KalmanState* state, float dt) const {
  if (state == nullptr) {
    return;
  }

  // State transition: position += velocity * dt.
  for (int i = 0; i < 4; ++i) {
    state->mean[static_cast<std::size_t>(i)] +=
        dt * state->mean[static_cast<std::size_t>(i + 4)];
  }

  // F = I with F[i][i+4] = dt. Only the first four rows differ from identity.
  Matrix8 fp{};  // F * P
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < kDim; ++c) {
      fp[static_cast<std::size_t>(r * kDim + c)] =
          state->cov(r, c) + dt * state->cov(r + 4, c);
    }
  }
  for (int r = 4; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      fp[static_cast<std::size_t>(r * kDim + c)] = state->cov(r, c);
    }
  }

  Matrix8 fpf{};
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      float acc = fp[static_cast<std::size_t>(r * kDim + c)];
      if (c < 4) {
        acc += dt * fp[static_cast<std::size_t>(r * kDim + c + 4)];
      }
      fpf[static_cast<std::size_t>(r * kDim + c)] = acc;
    }
  }

  // Process noise, scaled by the current height once more to stay scale
  // invariant. The extra term keeps the filter from becoming overconfident
  // after a long occlusion.
  const float h = std::max(state->mean[3], 1.0F);
  const std::array<float, 2 * kDim> std_dev = {
      kStdPosition * h, kStdPosition * h, 1e-2F, kStdPosition * h,
      kStdVelocity * h, kStdVelocity * h, 1e-5F, kStdVelocity * h};
  const float base = 0.01F + process_noise_;
  for (int i = 0; i < kDim; ++i) {
    const float q = std_dev[static_cast<std::size_t>(i)] * std_dev[static_cast<std::size_t>(i)];
    fpf[static_cast<std::size_t>(i * kDim + i)] += base * q;
  }

  state->covariance = fpf;
  symmetrise(state);
}

bool KalmanFilter::update(KalmanState* state, const BoundingBox& box) const {
  if (state == nullptr) {
    return false;
  }

  const float height = std::max(box.height, 1.0F);
  const float width = std::max(box.width, 1.0F);
  const std::array<float, kMeasDim> measurement = {box.center_x(), box.center_y(), width / height,
                                                   height};

  // Innovation covariance S = H P H^T + R, with H selecting the first four rows.
  Matrix4 s{};
  const std::array<float, kMeasDim> meas_std = {kStdPosition * height, kStdPosition * height, 1e-1F,
                                                kStdPosition * height};
  for (int r = 0; r < kMeasDim; ++r) {
    for (int c = 0; c < kMeasDim; ++c) {
      s[static_cast<std::size_t>(r * kMeasDim + c)] = state->cov(r, c);
    }
    const float r_noise = meas_std[static_cast<std::size_t>(r)] *
                          meas_std[static_cast<std::size_t>(r)];
    s[static_cast<std::size_t>(r * kMeasDim + r)] += r_noise;
  }

  Matrix4 s_inv{};
  if (!invert4(s, &s_inv)) {
    return false;
  }

  // Kalman gain K = P H^T S^-1, where H^T is the 8x4 selector.
  std::array<float, kDim * kMeasDim> k{};
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kMeasDim; ++c) {
      float acc = 0.0F;
      for (int j = 0; j < kMeasDim; ++j) {
        acc += state->cov(r, j) * s_inv[static_cast<std::size_t>(j * kMeasDim + c)];
      }
      k[static_cast<std::size_t>(r * kMeasDim + c)] = acc;
    }
  }

  std::array<float, kMeasDim> innovation{};
  for (int i = 0; i < kMeasDim; ++i) {
    innovation[static_cast<std::size_t>(i)] =
        measurement[static_cast<std::size_t>(i)] - state->mean[static_cast<std::size_t>(i)];
  }

  for (int r = 0; r < kDim; ++r) {
    float acc = 0.0F;
    for (int c = 0; c < kMeasDim; ++c) {
      acc += k[static_cast<std::size_t>(r * kMeasDim + c)] *
             innovation[static_cast<std::size_t>(c)];
    }
    state->mean[static_cast<std::size_t>(r)] += acc;
  }

  // P = (I - K H) P. Written out explicitly to avoid a general matmul.
  Matrix8 updated{};
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      float acc = state->cov(r, c);
      for (int j = 0; j < kMeasDim; ++j) {
        acc -= k[static_cast<std::size_t>(r * kMeasDim + j)] * state->cov(j, c);
      }
      updated[static_cast<std::size_t>(r * kDim + c)] = acc;
    }
  }
  state->covariance = updated;
  symmetrise(state);
  return true;
}

float KalmanFilter::gating_distance(const KalmanState& state, const BoundingBox& box) const {
  const float height = std::max(box.height, 1.0F);
  const float width = std::max(box.width, 1.0F);
  const std::array<float, kMeasDim> measurement = {box.center_x(), box.center_y(), width / height,
                                                   height};

  Matrix4 s{};
  const std::array<float, kMeasDim> meas_std = {kStdPosition * height, kStdPosition * height, 1e-1F,
                                                kStdPosition * height};
  for (int r = 0; r < kMeasDim; ++r) {
    for (int c = 0; c < kMeasDim; ++c) {
      s[static_cast<std::size_t>(r * kMeasDim + c)] = state.cov(r, c);
    }
    s[static_cast<std::size_t>(r * kMeasDim + r)] +=
        meas_std[static_cast<std::size_t>(r)] * meas_std[static_cast<std::size_t>(r)];
  }

  Matrix4 s_inv{};
  if (!invert4(s, &s_inv)) {
    return std::numeric_limits<float>::max();
  }

  std::array<float, kMeasDim> d{};
  for (int i = 0; i < kMeasDim; ++i) {
    d[static_cast<std::size_t>(i)] =
        measurement[static_cast<std::size_t>(i)] - state.mean[static_cast<std::size_t>(i)];
  }

  float distance = 0.0F;
  for (int r = 0; r < kMeasDim; ++r) {
    float acc = 0.0F;
    for (int c = 0; c < kMeasDim; ++c) {
      acc += d[static_cast<std::size_t>(c)] * s_inv[static_cast<std::size_t>(c * kMeasDim + r)];
    }
    distance += acc * d[static_cast<std::size_t>(r)];
  }
  return distance;
}

BoundingBox KalmanFilter::to_box(const KalmanState& state) {
  const float height = std::max(state[3], 1.0F);
  const float aspect = std::max(state[2], 1e-3F);
  const float width = height * aspect;

  BoundingBox box;
  box.width = width;
  box.height = height;
  box.x = state[0] - width * 0.5F;
  box.y = state[1] - height * 0.5F;
  return box;
}

}  // namespace edgevision
