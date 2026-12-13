#pragma once

#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

#include "mpi/comm.hpp"

#include "../alltoall/default_init_allocator.hpp"

template <typename T>
using vec = std::vector<T, kamping::default_init_allocator<T>>;

// Splits `num_elements` into one message per PE at size - 1 cut points drawn
// uniformly at random from [0, num_elements).
inline std::vector<int> compute_send_counts_nonuniform(int size,
                                                       std::size_t num_elements,
                                                       std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(
      0.0, static_cast<double>(num_elements));

  std::vector<double> cuts(static_cast<std::size_t>(size) + 1);
  cuts.front() = 0.0;
  cuts.back() = static_cast<double>(num_elements);
  for (int i = 1; i < size; i++) {
    cuts[static_cast<std::size_t>(i)] = dist(rng);
  }
  std::sort(cuts.begin() + 1, cuts.end() - 1);

  std::vector<int> send_counts(size);
  long long prev = 0;
  for (int dest = 0; dest < size; dest++) {
    long long next =
        (dest + 1 == size)
            ? static_cast<long long>(num_elements)
            : std::llround(cuts[static_cast<std::size_t>(dest) + 1]);
    send_counts[dest] = static_cast<int>(next - prev);
    prev = next;
  }
  return send_counts;
}

inline auto generate_data(mpi::experimental::comm_view comm,
                          std::size_t num_elements_per_worker,
                          std::uint64_t seed = 42) {
  int rank = comm.rank();
  int size = comm.size();
  std::size_t num_elements = num_elements_per_worker;

  std::vector<int> send_counts = compute_send_counts_nonuniform(
      size, num_elements, seed + static_cast<std::uint64_t>(rank));

  std::vector<int> send_displs(size);
  std::exclusive_scan(send_counts.begin(), send_counts.end(),
                      send_displs.begin(), 0);

  vec<int> send_buf(num_elements);
  std::mt19937_64 rng(seed + static_cast<std::uint64_t>(rank));
  for (int dest = 0; dest < size; dest++) {
    for (int i = 0; i < send_counts[dest]; i++) {
      send_buf[static_cast<std::size_t>(send_displs[dest] + i)] =
          static_cast<int>(rng());
    }
  }

  return std::make_tuple(std::move(send_buf), std::move(send_counts),
                         std::move(send_displs));
}
