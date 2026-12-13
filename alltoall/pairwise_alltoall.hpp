#pragma once

#include <mpi.h>
#include <algorithm>
#include <cstddef>
#include <span>

namespace a2a {

// Pairwise exchange: in step s = 1, ..., p-1 every PE sends its message to
// rank + s and receives the message of rank - s with one MPI_Sendrecv, so
// every PE has exactly one message in flight. The own message is copied
// locally. Interface as a2a::mpi_alltoall.
template <typename T>
void pairwise_alltoall(MPI_Comm comm,
                       std::span<T const> send,
                       std::span<T> recv,
                       int count,
                       MPI_Datatype type) {
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  auto const m = static_cast<std::size_t>(count);
  static constexpr int tag = 22001;

  std::copy_n(send.data() + static_cast<std::size_t>(rank) * m, m,
              recv.data() + static_cast<std::size_t>(rank) * m);
  for (int step = 1; step < size; ++step) {
    int const dest = (rank + step) % size;
    int const source = (rank + size - step) % size;
    MPI_Sendrecv(send.data() + static_cast<std::size_t>(dest) * m, count, type,
                 dest, tag, recv.data() + static_cast<std::size_t>(source) * m,
                 count, type, source, tag, comm, MPI_STATUS_IGNORE);
  }
}

}  // namespace a2a
