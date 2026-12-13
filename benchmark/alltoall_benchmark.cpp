#include <fmt/format.h>
#include <fmt/ranges.h>
#include <mpi.h>
#include <CLI/CLI.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <kamping/environment.hpp>
#include <kamping/measurements/timer.hpp>

#include "../alltoall/common.hpp"
#include "../alltoall/grid_alltoall.hpp"
#include "../alltoall/hypercube_alltoall.hpp"
#include "../alltoall/mpi_alltoall.hpp"
#include "../alltoall/pairwise_alltoall.hpp"
#include "./reporting.hpp"

enum class Algorithm { alltoall, pairwise, hypercube, grid };

// Element `index` of the message from `source` to `dest`: a hash, so that any
// misplaced, duplicated or stale element is detected by the check.
int message_value(int source, int dest, std::size_t index) {
  std::uint64_t x = (static_cast<std::uint64_t>(source) << 42) ^
                    (static_cast<std::uint64_t>(dest) << 21) ^ index;
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return static_cast<int>(static_cast<std::uint32_t>(x));
}

// Message sizes (MPI_INTs per message): 1..10, 20..100, 200..1000.
std::vector<int> message_sizes_swept() {
  std::vector<int> sizes;
  for (int step = 1; step <= 100; step *= 10) {
    for (int m = step == 1 ? 1 : 2 * step; m <= 10 * step; m += step) {
      sizes.push_back(m);
    }
  }
  return sizes;
}

int main(int argc, char* argv[]) {
  CLI::App app{"Uniform all-to-all benchmark"};
  std::map<std::string, Algorithm> const algorithms{
      {"alltoall", Algorithm::alltoall},
      {"pairwise", Algorithm::pairwise},
      {"hypercube", Algorithm::hypercube},
      {"grid", Algorithm::grid}};
  std::string algorithm_name = "alltoall";
  app.add_option("-a,--algorithm", algorithm_name,
                 "alltoall (MPI_Alltoall) | pairwise (MPI_Sendrecv with rank "
                 "+/- s in step s) | hypercube (requires a power-of-two "
                 "number of ranks) | grid (k-dimensional grid, see "
                 "--grid-dims)")
      ->check(CLI::IsMember(algorithms));
  int grid_dims = 2;
  app.add_option("--grid-dims", grid_dims,
                 "grid: number of dimensions k (balanced via MPI_Dims_create)")
      ->check(CLI::PositiveNumber);
  std::size_t iterations = 20;
  app.add_option("-i,--iterations", iterations,
                 "Timed iterations per message size");
  std::size_t warmup = 2;
  app.add_option("--warmup", warmup,
                 "Untimed iterations per message size before the timed ones");
  std::string output_file = "stdout";
  app.add_option("--output-file", output_file,
                 "Write the report JSON here ('stdout'/'stderr' or a path; a "
                 "'.json' extension is added to file paths)");
  CLI11_PARSE(app, argc, argv);
  Algorithm const algorithm = algorithms.at(algorithm_name);
  std::vector<int> const message_sizes = message_sizes_swept();

  kamping::Environment<> env(argc, argv);
  MPI_Comm const comm = MPI_COMM_WORLD;
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (algorithm == Algorithm::hypercube && (size & (size - 1)) != 0) {
    if (rank == 0) {
      std::cerr << "hypercube requires a power-of-two number of ranks\n";
    }
    return 1;
  }

  nlohmann::ordered_json config;
  config["algorithm"] = algorithm_name;
  config["message_sizes"] = message_sizes;
  config["element_bytes"] = sizeof(int);
  config["iterations"] = iterations;
  config["warmup"] = warmup;
  // Intel MPI collective algorithm selection of the MPI_Alltoall calls
  // (alltoall, and the phases of grid).
  config["i_mpi_adjust_alltoall"] = getenv_or_empty("I_MPI_ADJUST_ALLTOALL");

  Report report;
  // Create the grid communicator once (reused by all iterations) and time it.
  std::optional<a2a::grid_comm> grid;
  kamping::measurements::timer().synchronize_and_start("communicator_creation");
  if (algorithm == Algorithm::grid) {
    grid.emplace(comm, a2a::grid_comm::balanced_dims(comm, grid_dims));
  }
  kamping::measurements::timer().stop_and_append();
  report.step_setup();
  if (grid.has_value()) {
    config["grid_dims"] = grid->dims();
  }

  MPI_Datatype const type = MPI_INT;
  a2a::workspace<int> ws;
  auto const run_exchange = [&](std::span<int const> send, std::span<int> recv,
                                int count) {
    switch (algorithm) {
      case Algorithm::alltoall:
        a2a::mpi_alltoall(comm, send, recv, count, type);
        break;
      case Algorithm::pairwise:
        a2a::pairwise_alltoall(comm, send, recv, count, type);
        break;
      case Algorithm::hypercube:
        a2a::hypercube_alltoall(comm, send, recv, count, type, ws);
        break;
      case Algorithm::grid:
        a2a::grid_alltoall(*grid, send, recv, count, type, ws);
        break;
    }
  };

  auto const p = static_cast<std::size_t>(size);
  a2a::buffer<int> send;
  a2a::buffer<int> recv;
  a2a::buffer<int> expected;
  for (int const count : message_sizes) {
    auto const m = static_cast<std::size_t>(count);
    send.resize(p * m);
    recv.resize(p * m);
    expected.resize(p * m);
    for (std::size_t peer = 0; peer < p; ++peer) {
      for (std::size_t i = 0; i < m; ++i) {
        send[peer * m + i] = message_value(rank, static_cast<int>(peer), i);
        expected[peer * m + i] = message_value(static_cast<int>(peer), rank, i);
      }
    }

    int invalid_runs = 0;
    for (std::size_t iteration = 0; iteration < warmup + iterations;
         ++iteration) {
      // Poison the result so that unwritten elements are detected.
      std::fill(recv.begin(), recv.end(), -1);
      kamping::measurements::timer().synchronize_and_start(algorithm_name);
      run_exchange(send, recv, count);
      kamping::measurements::timer().stop_and_append();
      if (!std::equal(recv.begin(), recv.end(), expected.begin())) {
        ++invalid_runs;
      }
      if (iteration < warmup) {
        report.discard();
      } else {
        report.step_iteration();
      }
    }

    MPI_Allreduce(MPI_IN_PLACE, &invalid_runs, 1, MPI_INT, MPI_SUM, comm);
    if (rank == 0 && invalid_runs > 0) {
      std::cerr << fmt::format(
          "Invalid result! {} invalid runs (summed over ranks) for {} ints "
          "per message\n",
          invalid_runs, count);
    }
    report.finish_result({{"message_ints", count},
                          {"message_bytes", m * sizeof(int)},
                          {"invalid_runs", invalid_runs}});
  }

  if (rank == 0) {
    auto out = make_output_stream(output_file);
    report.push_config(config);
    report.print(*out);
  }
  return 0;
}
