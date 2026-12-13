#pragma once

#include <mpi.h>
#include <span>

namespace a2a {

// Baseline: the MPI library's MPI_Alltoall. `send` holds the p messages of
// `count` elements each, ordered by destination; `recv` receives the p
// messages ordered by source. All algorithms share this interface.
template <typename T>
void mpi_alltoall(MPI_Comm comm,
                  std::span<T const> send,
                  std::span<T> recv,
                  int count,
                  MPI_Datatype type) {
  MPI_Alltoall(send.data(), count, type, recv.data(), count, type, comm);
}

}  // namespace a2a
