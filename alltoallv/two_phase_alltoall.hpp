#pragma once

#include <mpi.h>
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <kamping/communicator.hpp>
#include <kamping/mpi_datatype.hpp>

namespace a2a {

namespace two_phase_internal {

using header_t = std::int32_t;
inline constexpr std::size_t count_bytes = sizeof(header_t);
inline constexpr std::size_t entry_bytes = 2 * sizeof(header_t);

inline int to_int(std::size_t value) {
  if (value > static_cast<std::size_t>(INT_MAX)) {
    throw std::overflow_error(
        "two-phase alltoall: block size or displacement exceeds INT_MAX");
  }
  return static_cast<int>(value);
}

inline header_t read_header(std::byte const* pos) {
  header_t value;
  std::memcpy(&value, pos, sizeof(value));
  return value;
}

template <typename T>
std::byte* as_bytes(T* data) {
  return reinterpret_cast<std::byte*>(data);
}

template <typename T>
std::byte const* as_bytes(T const* data) {
  return reinterpret_cast<std::byte const*>(data);
}

inline void write_header(std::byte* pos, std::size_t value) {
  auto const v = static_cast<header_t>(value);
  std::memcpy(pos, &v, sizeof(v));
}

// Calls f(k, offset, size) for every non-empty piece of a message of `count`
// elements, in increasing order of the intermediate k; `offset` is the
// position of the piece within the message. The pieces with one extra element
// are those with (k - cursor) mod p < count mod p.
template <typename F>
void for_each_piece(std::size_t p,
                    std::size_t count,
                    std::size_t cursor,
                    F&& f) {
  std::size_t const q = count / p;
  std::size_t const r = count % p;
  std::size_t offset = 0;
  if (q > 0) {
    for (std::size_t k = 0; k < p; k++) {
      std::size_t const size = q + ((k + p - cursor) % p < r);
      f(k, offset, size);
      offset += size;
    }
    return;
  }
  // Only the r pieces with an extra element are non-empty: k in
  // [cursor, cursor + r) mod p, i.e. [0, wrap) followed by
  // [cursor, min(cursor + r, p)).
  std::size_t const wrap = cursor + r > p ? cursor + r - p : 0;
  for (std::size_t k = 0; k < wrap; k++) {
    f(k, offset++, std::size_t{1});
  }
  for (std::size_t k = cursor; k < std::min(cursor + r, p); k++) {
    f(k, offset++, std::size_t{1});
  }
}

// Layout of the p outgoing blocks of one phase, in elements. A block is
// [#entries][(id, size) per entry][padding to a whole element][payload], with
// the header (#entries and entries) stored as raw bytes in the element buffer.
struct BlockLayout {
  std::size_t elem_bytes;
  std::vector<std::size_t> entries;  // non-empty pieces per block
  std::vector<std::size_t> payload;  // payload elements per block
  std::vector<std::size_t> offset;   // start of each block
  std::size_t block_size = 0;  // common (padded) size
  std::size_t total = 0;

  BlockLayout(std::size_t p, std::size_t elem_bytes)
      : elem_bytes(elem_bytes), entries(p, 0), payload(p, 0), offset(p, 0) {}

  static std::size_t header_size(std::size_t num_entries,
                                 std::size_t elem_bytes) {
    std::size_t const bytes = count_bytes + num_entries * entry_bytes;
    return (bytes + elem_bytes - 1) / elem_bytes;
  }
  std::size_t header_size(std::size_t k) const {
    return header_size(entries[k], elem_bytes);
  }
  std::size_t size_of(std::size_t k) const {
    return header_size(k) + payload[k];
  }

  // Every block is padded to the global maximum block size.
  void make_padded(MPI_Comm comm) {
    std::uint64_t max_size = 0;
    for (std::size_t k = 0; k < entries.size(); k++) {
      max_size = std::max<std::uint64_t>(max_size, size_of(k));
    }
    MPI_Allreduce(MPI_IN_PLACE, &max_size, 1, MPI_UINT64_T, MPI_MAX, comm);
    block_size = static_cast<std::size_t>(max_size);
    for (std::size_t k = 0; k < entries.size(); k++) {
      offset[k] = k * block_size;
    }
    total = entries.size() * block_size;
  }
};

// Write cursors into the blocks of a BlockLayout: writes the entry counts and
// then appends (id, size) entries and their payload to the blocks.
class BlockWriter {
public:
  BlockWriter(BlockLayout const& layout, std::byte* buf)
      : buf_(buf),
        elem_bytes_(layout.elem_bytes),
        entry_pos_(layout.offset.size()),
        payload_pos_(layout.offset.size()) {
    for (std::size_t k = 0; k < layout.offset.size(); k++) {
      std::size_t const start = layout.offset[k] * elem_bytes_;
      write_header(buf_ + start, layout.entries[k]);
      entry_pos_[k] = start + count_bytes;
      payload_pos_[k] = start + layout.header_size(k) * elem_bytes_;
    }
  }

  void append(std::size_t block,
              std::size_t id,
              std::size_t size,
              std::byte const* payload) {
    write_header(buf_ + entry_pos_[block], id);
    write_header(buf_ + entry_pos_[block] + sizeof(header_t), size);
    entry_pos_[block] += entry_bytes;
    std::memcpy(buf_ + payload_pos_[block], payload, size * elem_bytes_);
    payload_pos_[block] += size * elem_bytes_;
  }

private:
  std::byte* buf_;
  std::size_t elem_bytes_;
  std::vector<std::size_t> entry_pos_;
  std::vector<std::size_t> payload_pos_;
};

// Calls f(id, size, payload) for every entry of the block starting at
// `block`, in order; returns the end of the block's payload.
template <typename F>
std::byte const* for_each_entry(std::byte const* block,
                                std::size_t elem_bytes,
                                F&& f) {
  auto const n = static_cast<std::size_t>(read_header(block));
  std::byte const* entry = block + count_bytes;
  std::byte const* payload =
      block + BlockLayout::header_size(n, elem_bytes) * elem_bytes;
  for (std::size_t e = 0; e < n; e++, entry += entry_bytes) {
    auto const id = static_cast<std::size_t>(read_header(entry));
    auto const size =
        static_cast<std::size_t>(read_header(entry + sizeof(header_t)));
    f(id, size, payload);
    payload += size * elem_bytes;
  }
  return payload;
}

// Exchanges the padded blocks of `layout` stored in `send` with MPI_Alltoall.
template <typename Alloc, typename Communicator, typename T>
std::vector<T, Alloc> exchange_blocks(Communicator const& comm,
                                      std::vector<T, Alloc> const& send,
                                      BlockLayout const& layout,
                                      MPI_Datatype type) {
  std::vector<T, Alloc> recv(layout.total);
  int const block = to_int(layout.block_size);
  MPI_Alltoall(send.data(), block, type, recv.data(), block, type,
               comm.mpi_communicator());
  return recv;
}

}  // namespace two_phase_internal

// All-to-all with nonuniform message sizes by reduction to two (almost)
// uniform exchanges (Sanders et al., "Sequential and Parallel Algorithms and
// Data Structures", Sec. 13.6.3).
//
// Every message m_ij (PE i -> PE j) is chopped into p pieces m_ijk of size
// floor(|m_ij|/p) or ceil(|m_ij|/p); piece m_ijk travels from PE i to PE j via
// PE k. Which pieces get the extra element is decided by a per-sender cursor
// that starts at i and advances by |m_ij| mod p after each message, so the
// extra elements of consecutive messages are dealt round-robin over the
// intermediates and every phase-1 block of PE i carries floor(N_i/p) or
// ceil(N_i/p) elements, N_i = sum_j |m_ij|. Within a message, the pieces are
// contiguous segments in the order of k, so PE j reassembles m_ij by
// concatenating the pieces it receives from k = 0, ..., p-1.
//
//   phase 1: PE i sends to PE k the block {m_ijk : j}
//   phase 2: PE k sends to PE j the block {m_ijk : i}
//
// The blocks carry a sparse header: the number of entries and an (id, size)
// pair per non-empty piece (id = destination j in phase 1, source i in phase
// 2), padded to a whole element. The header volume is thus bounded by the
// number of non-empty pieces, min(p^2, N_i + p) entries per PE, instead of p^2
// for the dense header of the book. As the blocks are self-describing, no
// recv counts are needed up front.
//
// Both phases pad all blocks to the global maximum block size (one
// MPI_Allreduce each), so each is a uniform exchange of p blocks with
// MPI_Alltoall, called with `type`.
//
// Header and payload are copied as raw bytes into element buffers, so `type`
// must be contiguous (size == extent == sizeof(T)). Interface and result
// layout as a2a::mpi_alltoallv (`Allocator` is also used for the internal
// buffers).
template <typename Allocator = void,
          std::ranges::contiguous_range SendBuf,
          typename Communicator,
          typename T = std::ranges::range_value_t<SendBuf>,
          typename Alloc = std::conditional_t<std::is_void_v<Allocator>,
                                              std::allocator<T>,
                                              Allocator>>
std::vector<T, Alloc> two_phase_alltoallv(
    Communicator const& comm,
    SendBuf const& send_buf,
    std::span<int const> send_counts,
    std::span<int const> send_displs,
    MPI_Datatype type = kamping::mpi_datatype<T>()) {
  static_assert(std::is_trivially_copyable_v<T>,
                "two_phase_alltoallv requires trivially copyable elements");
  using namespace two_phase_internal;
  int type_size = 0;
  MPI_Type_size(type, &type_size);
  if (static_cast<std::size_t>(type_size) != sizeof(T)) {
    throw std::invalid_argument(
        "two_phase_alltoallv requires a contiguous datatype of sizeof(T) "
        "bytes");
  }
  std::size_t const p = comm.size();
  std::size_t const rank = comm.rank();
  MPI_Comm const mpi_comm = comm.mpi_communicator();
  std::size_t constexpr elem_bytes = sizeof(T);
  std::byte const* const send_data = as_bytes(std::ranges::data(send_buf));
  auto const count_of = [&](std::size_t j) {
    return static_cast<std::size_t>(send_counts[j]);
  };

  // Phase-1 packing: block k gets the pieces m_ijk, j = 0, ..., p-1.
  BlockLayout layout1(p, elem_bytes);
  for (std::size_t j = 0, cursor = rank; j < p; j++) {
    for_each_piece(p, count_of(j), cursor,
                   [&](std::size_t k, std::size_t, std::size_t size) {
                     layout1.entries[k]++;
                     layout1.payload[k] += size;
                   });
    cursor = (cursor + count_of(j)) % p;
  }
  layout1.make_padded(mpi_comm);
  std::vector<T, Alloc> send1(layout1.total);
  {
    BlockWriter writer(layout1, as_bytes(send1.data()));
    for (std::size_t j = 0, cursor = rank; j < p; j++) {
      std::byte const* message =
          send_data + static_cast<std::size_t>(send_displs[j]) * elem_bytes;
      for_each_piece(p, count_of(j), cursor,
                     [&](std::size_t k, std::size_t offset, std::size_t size) {
                       writer.append(k, j, size, message + offset * elem_bytes);
                     });
      cursor = (cursor + count_of(j)) % p;
    }
  }

  std::vector<T, Alloc> recv1 = exchange_blocks(comm, send1, layout1, type);
  send1 = std::vector<T, Alloc>{};

  // Repacking: the pieces m_ijk received from PE i are regrouped by their
  // destination j; block j of phase 2 lists them in the order of i.
  std::byte const* const recv1_data = as_bytes(recv1.data());
  auto const phase1_block = [&](std::size_t i) {
    return recv1_data + i * layout1.block_size * elem_bytes;
  };
  BlockLayout layout2(p, elem_bytes);
  for (std::size_t i = 0; i < p; i++) {
    for_each_entry(phase1_block(i), elem_bytes,
                   [&](std::size_t j, std::size_t size, std::byte const*) {
                     layout2.entries[j]++;
                     layout2.payload[j] += size;
                   });
  }
  layout2.make_padded(mpi_comm);
  std::vector<T, Alloc> send2(layout2.total);
  {
    BlockWriter writer(layout2, as_bytes(send2.data()));
    for (std::size_t i = 0; i < p; i++) {
      for_each_entry(
          phase1_block(i), elem_bytes,
          [&](std::size_t j, std::size_t size, std::byte const* payload) {
            writer.append(j, i, size, payload);
          });
    }
  }
  recv1 = std::vector<T, Alloc>{};

  std::vector<T, Alloc> recv2 = exchange_blocks(comm, send2, layout2, type);
  send2 = std::vector<T, Alloc>{};

  // Unpacking: m_ij is the concatenation of the pieces m_ijk, k = 0, ..., p-1.
  std::byte const* const recv2_data = as_bytes(recv2.data());
  std::vector<std::byte const*> block_start(p);
  std::vector<std::size_t> recv_counts(p, 0);
  for (std::size_t k = 0; k < p; k++) {
    block_start[k] = recv2_data + k * layout2.block_size * elem_bytes;
    for_each_entry(block_start[k], elem_bytes,
                   [&](std::size_t i, std::size_t size, std::byte const*) {
                     recv_counts[i] += size;
                   });
  }
  std::vector<std::size_t> fill(p);
  std::exclusive_scan(recv_counts.begin(), recv_counts.end(), fill.begin(),
                      std::size_t{0});
  std::vector<T, Alloc> recv_buf(fill.back() + recv_counts.back());
  std::byte* const out = as_bytes(recv_buf.data());
  for (std::size_t k = 0; k < p; k++) {
    for_each_entry(
        block_start[k], elem_bytes,
        [&](std::size_t i, std::size_t size, std::byte const* payload) {
          std::memcpy(out + fill[i] * elem_bytes, payload, size * elem_bytes);
          fill[i] += size;
        });
  }
  return recv_buf;
}

}  // namespace a2a
