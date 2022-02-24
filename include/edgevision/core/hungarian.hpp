#pragma once

#include <utility>
#include <vector>


namespace edgevision {

/// Minimum cost linear assignment (Hungarian / Kuhn-Munkres) on a rectangular
/// cost matrix. Every row is assigned to a distinct column; when there are more
/// rows than columns the surplus rows are left unassigned.
///
/// Returns pairs of (row, column). Complexity is O(n^2 * m) for an n x m input,
/// which is negligible for the few dozen tracks we see in a typical scene.
std::vector<std::pair<int, int>> solve_assignment(const std::vector<std::vector<float>>& cost);

}  // namespace edgevision
