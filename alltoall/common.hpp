#pragma once

#include <mpi.h>
#include <vector>

#include "./default_init_allocator.hpp"

namespace a2a {

// Buffer that skips zero-initialization on resize.
template <typename T>
using buffer = std::vector<T, kamping::default_init_allocator<T>>;

// Scratch memory of the algorithms. It is kept across calls and only grows,
// so after the first (warm-up) call the timed exchanges neither allocate nor
// fault in fresh pages.
template <typename T>
struct workspace {
  buffer<T> a;
  buffer<T> b;
  buffer<T> c;
};

}  // namespace a2a
