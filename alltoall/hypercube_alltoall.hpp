#pragma once

#include <mpi.h>
#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>

#include "./common.hpp"

namespace a2a {

// Hypercube all-to-all for p = 2^d PEs: d rounds, one per bit k of the rank
// (highest bit first). In the round on bit k, PE i sends the p/2 messages
// whose destination differs from i in bit k to its partner i XOR 2^k (as one
// message, with MPI_Sendrecv) and receives the partner's corresponding p/2
// messages. This needs log p startups (instead of p - 1 for direct delivery)
// at the cost of moving every element log(p)/2 times on average.
//
// Message slots: PE i holds p messages in slots j = 0, ..., p-1. Before the
// round on bit k, slot j holds the message from source i XOR (the bits of j
// above k) to destination i XOR (the bits of j at or below k). Initially slot
// j holds the input message for destination i XOR j. In the round on bit k,
// exactly the slots with bit k set leave, and the partner's message of the
// same slot j takes their place, which maintains the invariant. After the
// last round, slot j holds the message from source i XOR j. Both partners
// send their slots in increasing order, so no metadata is needed.
//
// Local copies: per round, the outgoing slots are packed into one buffer and
// the incoming ones unpacked into the slots. The first round reads the slots
// directly from `send` and the last round writes them directly to `recv`
// (ordered by source), so the kept slots are copied only in these two rounds.
//
// Interface as a2a::mpi_alltoall; the slots and the message buffers live in
// `ws`.
template <typename T>
void hypercube_alltoall(MPI_Comm comm,
                        std::span<T const> send,
                        std::span<T> recv,
                        int count,
                        MPI_Datatype type,
                        workspace<T>& ws) {
  int rank_signed = 0;
  int size_signed = 0;
  MPI_Comm_rank(comm, &rank_signed);
  MPI_Comm_size(comm, &size_signed);
  auto const rank = static_cast<std::size_t>(rank_signed);
  auto const p = static_cast<std::size_t>(size_signed);
  if ((p & (p - 1)) != 0) {
    throw std::invalid_argument(
        "hypercube alltoall requires a power-of-two number of PEs");
  }
  auto const m = static_cast<std::size_t>(count);
  if (p == 1) {
    std::copy_n(send.data(), m, recv.data());
    return;
  }
  std::size_t const half = p / 2;
  int const half_count = static_cast<int>(half * m);
  static constexpr int tag = 22003;

  ws.a.resize(p * m);
  ws.b.resize(half * m);
  ws.c.resize(half * m);
  T* const slots = ws.a.data();
  T* const outgoing = ws.b.data();
  T* const incoming = ws.c.data();

  for (std::size_t bit = half; bit > 0; bit >>= 1) {
    bool const first = bit == half;
    bool const last = bit == 1;
    auto const source = [&](std::size_t slot) -> T const* {
      return first ? send.data() + (rank ^ slot) * m : slots + slot * m;
    };
    auto const target = [&](std::size_t slot) -> T* {
      return last ? recv.data() + (rank ^ slot) * m : slots + slot * m;
    };
    // The slots with `bit` set form runs of `bit` consecutive slots.
    T* out = outgoing;
    for (std::size_t run = 0; run < p; run += 2 * bit) {
      for (std::size_t slot = run + bit; slot < run + 2 * bit; ++slot) {
        out = std::copy_n(source(slot), m, out);
      }
      if (first || last) {
        for (std::size_t slot = run; slot < run + bit; ++slot) {
          std::copy_n(source(slot), m, target(slot));
        }
      }
    }

    int const partner = static_cast<int>(rank ^ bit);
    MPI_Sendrecv(outgoing, half_count, type, partner, tag, incoming,
                 half_count, type, partner, tag, comm, MPI_STATUS_IGNORE);

    T const* in = incoming;
    for (std::size_t run = 0; run < p; run += 2 * bit) {
      for (std::size_t slot = run + bit; slot < run + 2 * bit; ++slot) {
        std::copy_n(in, m, target(slot));
        in += m;
      }
    }
  }
}

}  // namespace a2a
