#pragma once

#include <mpi.h>
#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include "./common.hpp"

namespace a2a {

// k-dimensional grid communicator with the conventions of dstl::grid_comm: a
// rank is a mixed-radix coordinate vector (c_0, ..., c_{k-1}) in row-major
// order, i.e. c_0 is the most significant digit (stride s_1 * ... * s_{k-1})
// and c_{k-1} has stride 1. Subcommunicator i groups the s_i ranks that share
// all coordinates except c_i, ordered by c_i. With consecutive ranks per node,
// dimension 0 thus connects the most remote ranks and the last dimension
// consecutive ones.
class grid_comm {
public:
  // Grid with the given dimension sizes, whose product must be the size of
  // `comm`.
  grid_comm(MPI_Comm comm, std::vector<int> dims)
      : comm_(comm), dims_(std::move(dims)) {
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    if (dims_.empty() ||
        std::reduce(dims_.begin(), dims_.end(), 1, std::multiplies<>{}) !=
            size) {
      throw std::invalid_argument(
          "grid_comm: the product of the dimensions must equal the number of "
          "PEs");
    }
    strides_.assign(dims_.size(), 1);
    for (std::size_t i = dims_.size() - 1; i > 0; --i) {
      strides_[i - 1] = strides_[i] * dims_[i];
    }
    subcomms_.resize(dims_.size(), MPI_COMM_NULL);
    for (std::size_t i = 0; i < dims_.size(); ++i) {
      int const coord = (rank / strides_[i]) % dims_[i];
      MPI_Comm_split(comm, rank - coord * strides_[i], coord, &subcomms_[i]);
    }
  }

  // Balanced grid with `num_dims` dimensions (MPI_Dims_create, as
  // dstl::dims_create), non-increasing sizes.
  static std::vector<int> balanced_dims(MPI_Comm comm, int num_dims) {
    int size = 0;
    MPI_Comm_size(comm, &size);
    std::vector<int> dims(static_cast<std::size_t>(num_dims), 0);
    MPI_Dims_create(size, num_dims, dims.data());
    return dims;
  }

  grid_comm(grid_comm const&) = delete;
  grid_comm& operator=(grid_comm const&) = delete;
  ~grid_comm() {
    for (MPI_Comm& subcomm : subcomms_) {
      MPI_Comm_free(&subcomm);
    }
  }

  [[nodiscard]] MPI_Comm comm() const { return comm_; }
  [[nodiscard]] std::size_t num_dims() const { return dims_.size(); }
  [[nodiscard]] std::vector<int> const& dims() const { return dims_; }
  [[nodiscard]] int dim_size(std::size_t i) const { return dims_[i]; }
  [[nodiscard]] MPI_Comm subcomm(std::size_t i) const { return subcomms_[i]; }

private:
  MPI_Comm comm_;
  std::vector<int> dims_;
  std::vector<int> strides_;
  std::vector<MPI_Comm> subcomms_;
};

// Grid (message-combining) all-to-all, the uniform counterpart of
// dstl::grid_alltoallv: k phases, routed remote-first (dimension 0 first).
// Phase i is one MPI_Alltoall within subcommunicator i, in which every PE
// sends the p/s_i messages whose destination has coordinate c_i = peer to
// that peer. This needs sum(s_i - 1) startups (instead of p - 1) at the cost
// of moving every element up to k times.
//
// Layout: before phase i, a PE holds the p messages indexed by the mixed-radix
// number [destination digits c_i, ..., c_{k-1}][source digits c_0, ...,
// c_{i-1}] (first digit most significant). All messages for one peer are then
// contiguous (digit c_i comes first), so they are sent without packing. The
// alltoall delivers them as [source digit c_i][rest]; a blocked transpose
// moves the new source digit to the end, giving the layout of the next phase.
// After the last phase, the index is the source rank, so the result is
// ordered by source without carrying source labels, and the last transpose
// writes directly to `recv`. Phase 0 sends directly from `send` (ordered by
// destination). Dimensions of size 1 are skipped.
//
// Interface as a2a::mpi_alltoall, with a grid_comm as communicator; the
// intermediate buffers live in `ws`.
template <typename T>
void grid_alltoall(grid_comm const& grid,
                   std::span<T const> send,
                   std::span<T> recv,
                   int count,
                   MPI_Datatype type,
                   workspace<T>& ws) {
  int size = 0;
  MPI_Comm_size(grid.comm(), &size);
  auto const p = static_cast<std::size_t>(size);
  auto const m = static_cast<std::size_t>(count);

  std::vector<std::size_t> phases;
  for (std::size_t i = 0; i < grid.num_dims(); ++i) {
    if (grid.dim_size(i) > 1) {
      phases.push_back(i);
    }
  }
  if (phases.empty()) {
    std::copy_n(send.data(), p * m, recv.data());
    return;
  }
  ws.a.resize(p * m);
  ws.b.resize(p * m);

  T const* in = send.data();
  for (std::size_t phase = 0; phase < phases.size(); ++phase) {
    std::size_t const dim = phases[phase];
    auto const s = static_cast<std::size_t>(grid.dim_size(dim));
    std::size_t const rest = p / s;  // messages per peer

    T* const exchanged = ws.a.data();
    int const block = static_cast<int>(rest * m);
    MPI_Alltoall(in, block, type, exchanged, block, type, grid.subcomm(dim));

    // [source digit][rest] -> [rest][source digit], in messages of m.
    T* const out = phase + 1 == phases.size() ? recv.data() : ws.b.data();
    for (std::size_t r = 0; r < rest; ++r) {
      for (std::size_t a = 0; a < s; ++a) {
        std::copy_n(exchanged + (a * rest + r) * m, m, out + (r * s + a) * m);
      }
    }
    in = out;
  }
}

}  // namespace a2a
