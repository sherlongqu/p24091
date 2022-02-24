#include "edgevision/core/hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace edgevision {
namespace {

// Substituted for non-finite costs so that a forbidden pair is avoided without
// poisoning the solver's arithmetic. A quarter of FLT_MAX is large enough to
// lose to any feasible assignment and small enough to stay finite in the sums.
constexpr float kInf = std::numeric_limits<float>::max() / 4.0F;

}  // namespace

std::vector<std::pair<int, int>> solve_assignment(const std::vector<std::vector<float>>& cost) {
  const int rows = static_cast<int>(cost.size());
  if (rows == 0) {
    return {};
  }
  const int cols = static_cast<int>(cost.front().size());
  if (cols == 0) {
    return {};
  }

  // The classic O(n^3) formulation needs a square matrix; pad with zero cost
  // dummy rows so that every real column can be matched without distortion.
  const int n = std::max(rows, cols);
  std::vector<std::vector<float>> a(n + 1, std::vector<float>(n + 1, 0.0F));
  for (int i = 1; i <= n; ++i) {
    for (int j = 1; j <= n; ++j) {
      if (i <= rows && j <= cols) {
        const float value = cost[i - 1][j - 1];
        // A non-finite entry means "forbidden"; give it a prohibitive but
        // finite cost so that the solver stays numerically well behaved.
        a[i][j] = std::isfinite(value) ? value : kInf;
      } else {
        a[i][j] = 0.0F;
      }
    }
  }

  std::vector<float> u(n + 1, 0.0F);
  std::vector<float> v(n + 1, 0.0F);
  std::vector<int> p(n + 1, 0);
  std::vector<int> way(n + 1, 0);

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<float> minv(n + 1, kInf);
    std::vector<char> used(n + 1, 0);

    do {
      used[j0] = 1;
      const int i0 = p[j0];
      float delta = kInf;
      int j1 = 0;
      for (int j = 1; j <= n; ++j) {
        if (used[j]) {
          continue;
        }
        const float cur = a[i0][j] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= n; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);

    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<std::pair<int, int>> pairs;
  pairs.reserve(std::min(rows, cols));
  for (int j = 1; j <= n; ++j) {
    const int i = p[j];
    if (i >= 1 && i <= rows && j <= cols) {
      pairs.emplace_back(i - 1, j - 1);
    }
  }
  return pairs;
}

}  // namespace edgevision
