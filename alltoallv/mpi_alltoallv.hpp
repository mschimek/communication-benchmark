#pragma once

#include <mpi.h>
#include <cstddef>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

#include <kamping/communicator.hpp>

namespace a2a {

// Direct delivery: MPI_Alltoallv.
//
// Common interface of all a2a::*_alltoallv variants: `send_displs` locate each
// destination's block of `send_counts[d]` elements in `send_buf`; the result
// holds the received elements ordered by source rank (recv_displs = exclusive
// prefix sum of the recv counts), exactly as MPI_Alltoallv. `type` must
// describe one element of T (i.e. its extent must be sizeof(T)); it defaults
// to the datatype kamping derives for T. `Allocator` selects the allocator of
// the returned buffer.
//
// Variants that need the recv counts up front additionally take
// `recv_counts`: the number of elements received from each PE (as
// MPI_Alltoallv requires), exchanged by the caller beforehand.
template <typename Allocator = void,
          std::ranges::contiguous_range SendBuf,
          typename Communicator,
          typename T = std::ranges::range_value_t<SendBuf>,
          typename Alloc = std::conditional_t<std::is_void_v<Allocator>,
                                              std::allocator<T>,
                                              Allocator>>
std::vector<T, Alloc> mpi_alltoallv(
    Communicator const& comm,
    SendBuf const& send_buf,
    std::span<int const> send_counts,
    std::span<int const> send_displs,
    MPI_Datatype type,
    std::span<int const> recv_counts) {
  std::vector<int> recv_displs(recv_counts.size());
  std::exclusive_scan(recv_counts.begin(), recv_counts.end(),
                      recv_displs.begin(), 0);

  std::vector<T, Alloc> recv_buf(
      recv_counts.empty()
          ? 0
          : static_cast<std::size_t>(recv_displs.back() + recv_counts.back()));
  MPI_Alltoallv(std::ranges::data(send_buf), send_counts.data(),
                send_displs.data(), type, recv_buf.data(), recv_counts.data(),
                recv_displs.data(), type, comm.mpi_communicator());
  return recv_buf;
}

}  // namespace a2a
