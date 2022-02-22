#include "edgevision/core/hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace edgevision {

std::vector<std::pair<int, int>> solve_assignment(
    const std::vector<std::vector<float>>& cost) {
  // The full solver lands in the next commit; the interface is enough to build
  // the tracker while the assignment details are still being validated.
  const int rows = static_cast<int>(cost.size());
  if (rows == 0 || cost.front().empty()) {
    return {};
  }
  std::vector<std::pair<int, int>> pairs;
  const int columns = static_cast<int>(cost.front().size());
  for (int r = 0; r < rows && r < columns; ++r) {
    pairs.emplace_back(r, r);
  }
  return pairs;
}

}  // namespace edgevision
