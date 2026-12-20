#ifndef WORKS_GLEBBOT_LAB5_INCLUDE_SCAN_H_
#define WORKS_GLEBBOT_LAB5_INCLUDE_SCAN_H_

#include <cstddef>
#include <vector>

// Returns zero-based mismatch indices in ascending input order. Unequal input
// lengths throw std::invalid_argument. Empty inputs return an empty vector.
std::vector<std::size_t> ErrorIndices(const std::vector<int>& predictions,
                                      const std::vector<int>& labels);

// Returns zero-based indices of nonzero entries, also in input order.
std::vector<std::size_t> CompactMask(const std::vector<int>& mask);

#endif  // WORKS_GLEBBOT_LAB5_INCLUDE_SCAN_H_
