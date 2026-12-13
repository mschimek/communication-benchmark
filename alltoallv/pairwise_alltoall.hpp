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
#include <kamping/named_parameters.hpp>
#include <kamping/p2p/irecv.hpp>
#include <kamping/p2p/send.hpp>
#include <kamping/request.hpp>

namespace a2a {

// Pairwise exchange, a reimplementation of Open MPI's
// ompi_coll_base_alltoallv_intra_pairwise. At step `s` every PE sends to
// (rank + s) and receives from (rank - s).
//
// Interface (including `recv_counts`) and result layout as
// a2a::mpi_alltoallv.
template <typename Allocator = void,
          std::ranges::contiguous_range SendBuf,
          typename Communicator,
          typename T = std::ranges::range_value_t<SendBuf>,
          typename Alloc = std::conditional_t<std::is_void_v<Allocator>,
                                              std::allocator<T>,
                                              Allocator>>
std::vector<T, Alloc> pairwise_alltoallv(
    Communicator const& comm,
    SendBuf const& send_buf,
    std::span<int const> send_counts,
    std::span<int const> send_displs,
    MPI_Datatype type,
    std::span<int const> recv_counts) {
  namespace kmp = kamping;

  int const size = comm.size_signed();
  int const rank = comm.rank_signed();
  auto const p = static_cast<std::size_t>(size);

  std::vector<std::size_t> recv_displs(p);
  std::exclusive_scan(recv_counts.begin(), recv_counts.end(),
                      recv_displs.begin(), std::size_t{0});
  std::vector<T, Alloc> recv_buf(
      p == 0
          ? 0
          : recv_displs.back() + static_cast<std::size_t>(recv_counts.back()));

  T const* const send_data = std::ranges::data(send_buf);
  static constexpr int msg_tag = 24228;

  for (int step = 0; step < size; ++step) {
    int const send_to = (rank + step) % size;
    int const recv_from = (rank + size - step) % size;
    int const send_count = send_counts[send_to];
    int const recv_count = recv_counts[recv_from];

    // Post the receive before the blocking send; this also makes the step-0
    // self-exchange safe, since the matching receive is already in place.
    kmp::Request request;
    if (recv_count > 0) {
      std::span<T> rbuf{recv_buf.data() + recv_displs[recv_from],
                        static_cast<std::size_t>(recv_count)};
      comm.irecv(kmp::recv_buf(rbuf), kmp::recv_count(recv_count),
                 kmp::recv_type(type), kmp::source(recv_from),
                 kmp::tag(msg_tag), kmp::request(request));
    }
    if (send_count > 0) {
      std::span<T const> sbuf{send_data + send_displs[send_to],
                              static_cast<std::size_t>(send_count)};
      comm.send(kmp::send_buf(sbuf), kmp::send_count(send_count),
                kmp::send_type(type), kmp::destination(send_to),
                kmp::tag(msg_tag));
    }
    if (recv_count > 0) {
      request.wait();
    }
  }

  return recv_buf;
}

}  // namespace a2a
