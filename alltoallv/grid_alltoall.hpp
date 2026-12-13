#pragma once

#include <mpi.h>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>


#include "dstl/grid_alltoallv.hpp"
#include "dstl/grid_comm.hpp"
#include "dstl/tags.hpp"
#include "kamping/v2/views.hpp"
#include "mpi/comm.hpp"

namespace a2a {

struct node_aware_dims {
  std::size_t levels = 2;

  std::vector<std::size_t> operator()(
      mpi::experimental::comm_view global) const {
    MPI_Comm const comm = global.mpi_handle();
    int const rank = global.rank();
    MPI_Comm shared = MPI_COMM_NULL;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared);
    int node_size = 0;
    MPI_Comm_size(shared, &node_size);
    int node_first = 0;
    MPI_Allreduce(&rank, &node_first, 1, MPI_INT, MPI_MIN, shared);
    MPI_Comm_free(&shared);
    int max_node_size = 0;
    MPI_Allreduce(&node_size, &max_node_size, 1, MPI_INT, MPI_MAX, comm);
    int valid = node_size == max_node_size && node_first % node_size == 0 &&
                rank - node_first < node_size;
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_LAND, comm);
    if (!valid) {
      throw std::runtime_error(
          "node_aware_dims: the nodes must hold the same number of "
          "consecutive ranks");
    }
    std::vector<int> node_dims(levels - 1, 0);
    MPI_Dims_create(global.size() / node_size, static_cast<int>(levels - 1),
                    node_dims.data());
    std::vector<std::size_t> dims(node_dims.begin(), node_dims.end());
    dims.push_back(static_cast<std::size_t>(node_size));
    return dims;
  }
};

// k-dimensional grid (message-combining) all-to-all from kamping-v2 dSTL
// (dstl::grid_alltoallv with dstl::layout::unordered): k phases, each an
// MPI_Alltoallv within one of the grid's subcommunicators. The grid's
// dimensions are fixed by `grid`. The result holds the received elements
// grouped by routing path (see to_source_order).
template <typename Alloc, std::ranges::contiguous_range SendBuf, typename Exec,
          typename T = std::ranges::range_value_t<SendBuf>>
std::vector<T, Alloc> grid_alltoallv_unordered(
    dstl::grid_comm<Exec> const& grid,
    SendBuf const& send_buf,
    std::span<int const> send_counts,
    std::span<int const> send_displs,
    MPI_Datatype type) {
  namespace views = kamping::v2::views;
  std::vector<T, Alloc> recv_buf;
  dstl::grid_alltoallv(send_buf | views::with_type(type) |
                           views::with_counts(send_counts) |
                           views::with_displs(send_displs),
                       recv_buf | views::with_type(type) | views::resize, grid,
                       dstl::layout::unordered{});
  return recv_buf;
}

// NOTE: This depends on an implementation detail of dstl::grid_alltoallv: the
// unordered layout holds one contiguous block per source rank, ordered by the
// source's grid coordinates with dimension 0 varying fastest.
template <typename Alloc, typename T, typename Exec>
std::vector<T, Alloc> to_source_order(std::span<T const> recv,
                                      std::span<int const> recv_counts,
                                      dstl::grid_comm<Exec> const& grid) {
  std::vector<int> out_displs(recv_counts.size());
  std::exclusive_scan(recv_counts.begin(), recv_counts.end(),
                      out_displs.begin(), 0);
  if (recv_counts.size() != static_cast<std::size_t>(grid.size()) ||
      (!recv_counts.empty() &&
       static_cast<std::size_t>(out_displs.back() + recv_counts.back()) !=
           recv.size())) {
    throw std::logic_error(
        "to_source_order: recv counts do not match the received elements");
  }

  std::vector<T, Alloc> ordered(recv.size());
  std::vector<std::size_t> coord(grid.num_dims(), 0);
  auto in = recv.begin();
  for (std::size_t slot = 0; slot < recv_counts.size(); ++slot) {
    auto const src = static_cast<std::size_t>(grid.rank_of(coord));
    std::copy_n(in, recv_counts[src], ordered.begin() + out_displs[src]);
    in += recv_counts[src];
    for (std::size_t i = 0; i < coord.size() && ++coord[i] == grid.dim_size(i);
         ++i) {
      coord[i] = 0;
    }
  }
  return ordered;
}

// Grid all-to-all ordered by source rank: grid_alltoallv_unordered, then the
// received blocks are reordered locally with the recv counts. Interface
// (including `recv_counts`) and result layout as a2a::mpi_alltoallv, with a
// dstl::grid_comm as communicator.
template <typename Allocator = void,
          std::ranges::contiguous_range SendBuf,
          typename Exec,
          typename T = std::ranges::range_value_t<SendBuf>,
          typename Alloc = std::conditional_t<std::is_void_v<Allocator>,
                                              std::allocator<T>,
                                              Allocator>>
std::vector<T, Alloc> grid_alltoallv_known_counts(
    dstl::grid_comm<Exec> const& grid,
    SendBuf const& send_buf,
    std::span<int const> send_counts,
    std::span<int const> send_displs,
    MPI_Datatype type,
    std::span<int const> recv_counts) {
  auto const recv = grid_alltoallv_unordered<Alloc>(grid, send_buf, send_counts,
                                                    send_displs, type);
  return to_source_order<Alloc>(std::span<T const>{recv}, recv_counts, grid);
}

}  // namespace a2a
