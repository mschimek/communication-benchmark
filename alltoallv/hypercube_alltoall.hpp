#pragma once

#include <mpi.h>
#include <algorithm>
#include <bit>
#include <cstddef>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <kamping/communicator.hpp>
#include <kamping/mpi_datatype.hpp>
#include <kamping/named_parameters.hpp>
#include <kamping/p2p/irecv.hpp>
#include <kamping/p2p/send.hpp>
#include <kamping/request.hpp>

namespace a2a {

// Classical (single-threaded) hypercube all-to-all, generalized to irregular
// message sizes and arbitrary element types.
//
// Every PE maintains a set M of messages m_ij it still has to deliver. In
// iteration k = d-1, ..., 0 (with p = 2^d) PE i sends all messages whose
// destination j differs from i in bit k to its partner i XOR 2^k and receives
// the partner's corresponding messages. After iteration k, all messages
// destined for a k-dimensional subcube reside somewhere in that subcube, so
// after the last iteration every PE holds exactly the messages addressed to it.
// This needs O(log p) startups (instead of p - 1 for direct delivery) at the
// cost of moving each element log(p)/2 times on average.
//
// Message layout: every PE always holds exactly p (possibly empty) messages,
// p/2 of which are exchanged per round. Before the round on bit k, PE i holds
// the messages with
//   src = (any bits above k, i's bits k..0)   -> 2^(d-k-1) choices, index a
//   dst = (i's bits above k, any bits k..0)   -> 2^(k+1) choices, index b
// in slot b * A + a (A = 2^(d-k-1)), where b = dst mod 2^(k+1) and a
// collects the already-processed source bits in the order they were added.
// The messages leaving in this round (bit k of b differs from i's) thus form
// one contiguous half of the slots, and both partners agree on the order of
// the exchanged slots. Only the element counts of these p/2 messages have to
// be sent along with the payload -- source and destination are implicit. Each
// round therefore performs two exchanges (counts, then payload of known
// size). After the last round, a is the bit-reversed source rank. As in
// a2a::pairwise_alltoallv, each exchange posts the receive before a blocking
// send and then waits for the receive.
//
// The counts (metadata) are sent dense: the p/2 counts of the outgoing slots,
// i.e. p/2 ints per round, independent of how many slots are empty.
//
// Messages are not moved locally except for sending: a slot is a descriptor
// (pointer, count) into the input buffer or into the receive buffer of some
// round, so a round only packs its p/2 outgoing messages into the send buffer
// and permutes the p descriptors. The receive buffers are kept until the end,
// so the internal buffers hold about log(p)/2 times the local input size.
//
// Requires a power-of-two number of PEs. Interface and result layout as
// a2a::mpi_alltoallv (`Allocator` is also used for the internal buffers).
template <typename Allocator = void,
          std::ranges::contiguous_range SendBuf,
          typename Communicator,
          typename T = std::ranges::range_value_t<SendBuf>,
          typename Alloc = std::conditional_t<std::is_void_v<Allocator>,
                                              std::allocator<T>,
                                              Allocator>>
std::vector<T, Alloc> hypercube_alltoallv(
    Communicator const& comm,
    SendBuf const& send_buf,
    std::span<int const> send_counts,
    std::span<int const> send_displs,
    MPI_Datatype type = kamping::mpi_datatype<T>()) {
  static_assert(std::is_trivially_copyable_v<T>,
                "hypercube_alltoallv requires trivially copyable elements");
  namespace kmp = kamping;
  using diff_t = std::ptrdiff_t;

  std::size_t const p = comm.size();
  std::size_t const rank = comm.rank();
  if ((p & (p - 1)) != 0) {
    throw std::invalid_argument(
        "hypercube alltoall requires a power-of-two number of PEs");
  }
  std::size_t const half = p / 2;

  // Initial message set: slot = destination rank (A = 1), pointing into the
  // input buffer.
  T const* const send_data = std::ranges::data(send_buf);
  std::vector<T const*> ptrs(p);
  std::vector<int> counts(send_counts.begin(), send_counts.end());
  for (std::size_t dest = 0; dest < p; dest++) {
    ptrs[dest] = send_data + send_displs[dest];
  }

  std::vector<std::vector<T, Alloc>> recv_buffers;
  recv_buffers.reserve(static_cast<std::size_t>(std::countr_zero(p)));
  std::vector<T, Alloc> pack_buf;
  std::vector<int> recv_counts(half);
  static constexpr int msg_tag = 24229;
  std::vector<T const*> recv_ptrs(half);
  std::vector<T const*> new_ptrs(p);
  std::vector<int> new_counts(p);
  std::size_t src_slots = 1;  // A
  for (std::size_t bit = half; bit > 0; bit >>= 1) {
    int const partner = static_cast<int>(rank ^ bit);
    bool const my_bit = (rank & bit) != 0;
    // `bit` is the top bit of b, i.e. it selects the half of the slots.
    std::size_t const send_lo = my_bit ? 0 : half;
    std::size_t const keep_lo = my_bit ? half : 0;

    std::size_t const send_size = std::reduce(
        counts.begin() + static_cast<diff_t>(send_lo),
        counts.begin() + static_cast<diff_t>(send_lo + half), std::size_t{0});
    pack_buf.resize(send_size);
    auto pack_out = pack_buf.begin();
    for (std::size_t slot = send_lo; slot < send_lo + half; slot++) {
      pack_out = std::copy_n(ptrs[slot], counts[slot], pack_out);
    }

    // send(i XOR 2^k, M_s) || receive(i XOR 2^k, M_r): first the counts,
    // then the payload, whose size is then known.
    {
      kmp::Request request;
      comm.irecv(kmp::recv_buf(std::span<int>(recv_counts)),
                 kmp::recv_count(static_cast<int>(half)),
                 kmp::source(partner), kmp::tag(msg_tag),
                 kmp::request(request));
      comm.send(
          kmp::send_buf(std::span<int const>(counts).subspan(send_lo, half)),
          kmp::destination(partner), kmp::tag(msg_tag));
      request.wait();
    }

    std::size_t const recv_size =
        std::reduce(recv_counts.begin(), recv_counts.end(), std::size_t{0});
    auto& recv_data = recv_buffers.emplace_back(recv_size);
    {
      // Both partners know both payload sizes, so empty payloads are
      // skipped on both sides.
      kmp::Request request;
      if (recv_size > 0) {
        comm.irecv(kmp::recv_buf(std::span<T>(recv_data)),
                   kmp::recv_count(static_cast<int>(recv_size)),
                   kmp::recv_type(type), kmp::source(partner),
                   kmp::tag(msg_tag), kmp::request(request));
      }
      if (send_size > 0) {
        comm.send(kmp::send_buf(std::span<T const>(pack_buf)),
                  kmp::send_count(static_cast<int>(send_size)),
                  kmp::send_type(type), kmp::destination(partner),
                  kmp::tag(msg_tag));
      }
      if (recv_size > 0) {
        request.wait();
      }
    }

    T const* recv_ptr = recv_data.data();

    // M := M_r ∪ M \ M_s. For each remaining destination group b', the new
    // source index is a' = srcbit * A + a, i.e. the kept slots (srcbit = my
    // bit) and the received slots (srcbit = partner's bit) of group b' are
    // concatenated in the order of their source bit.
    for (std::size_t slot = 0; slot < half; slot++) {
      recv_ptrs[slot] = recv_ptr;
      recv_ptr += recv_counts[slot];
    }
    auto ptrs_out = new_ptrs.begin();
    auto counts_out = new_counts.begin();
    auto const append = [&](std::vector<T const*> const& from_ptrs,
                            std::vector<int> const& from_counts,
                            std::size_t first_slot) {
      auto const first = static_cast<diff_t>(first_slot);
      ptrs_out = std::copy_n(from_ptrs.begin() + first, src_slots, ptrs_out);
      counts_out =
          std::copy_n(from_counts.begin() + first, src_slots, counts_out);
    };
    for (std::size_t group = 0; group < bit; group++) {
      std::size_t const slot = group * src_slots;
      if (my_bit) {
        append(recv_ptrs, recv_counts, slot);
        append(ptrs, counts, keep_lo + slot);
      } else {
        append(ptrs, counts, keep_lo + slot);
        append(recv_ptrs, recv_counts, slot);
      }
    }
    std::swap(ptrs, new_ptrs);
    std::swap(counts, new_counts);
    src_slots *= 2;
  }

  // All p messages are addressed to this PE; slot a holds the message from
  // the source whose rank is a bit-reversed. Lay them out by source rank.
  int const num_bits = std::countr_zero(p);
  auto const source_of = [&](std::size_t slot) {
    std::size_t source = 0;
    for (int b = 0; b < num_bits; b++) {
      source |= ((slot >> b) & 1) << (num_bits - 1 - b);
    }
    return source;
  };
  std::vector<std::size_t> recv_displs(p);
  for (std::size_t slot = 0; slot < p; slot++) {
    recv_displs[source_of(slot)] = static_cast<std::size_t>(counts[slot]);
  }
  std::exclusive_scan(recv_displs.begin(), recv_displs.end(),
                      recv_displs.begin(), std::size_t{0});
  std::vector<T, Alloc> recv_buf(
      std::reduce(counts.begin(), counts.end(), std::size_t{0}));
  for (std::size_t slot = 0; slot < p; slot++) {
    std::copy_n(
        ptrs[slot], counts[slot],
        recv_buf.begin() + static_cast<diff_t>(recv_displs[source_of(slot)]));
  }
  return recv_buf;
}

}  // namespace a2a
