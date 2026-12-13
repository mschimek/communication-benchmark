#pragma once

#include <mpi.h>
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

template <typename T>
std::vector<T> reference_alltoallv(MPI_Comm comm,
                                   T const* send_buf,
                                   std::vector<int> const& send_counts,
                                   std::vector<int> const& send_displs,
                                   MPI_Datatype type) {
  int size = 0;
  MPI_Comm_size(comm, &size);

  std::vector<int> recv_counts(static_cast<std::size_t>(size));
  std::vector<int> recv_displs(static_cast<std::size_t>(size));
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT,
               comm);
  std::exclusive_scan(recv_counts.begin(), recv_counts.end(),
                      recv_displs.begin(), 0);

  std::vector<T> recv_buf(
      static_cast<std::size_t>(recv_displs.back() + recv_counts.back()));
  MPI_Alltoallv(send_buf, send_counts.data(), send_displs.data(), type,
                recv_buf.data(), recv_counts.data(), recv_displs.data(), type,
                comm);
  return recv_buf;
}

template <typename Result, typename T>
bool matches_reference(Result const& result, std::vector<T> const& reference) {
  return std::equal(result.begin(), result.end(), reference.begin(),
                    reference.end());
}
