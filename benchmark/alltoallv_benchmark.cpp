#include <fmt/base.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <mpi.h>
#include <CLI/CLI.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>

#include "dstl/factoring.hpp"
#include "dstl/grid_comm.hpp"
#include "dstl/tags.hpp"
#include "kamping/v2/collectives/allreduce.hpp"
#include "kamping/v2/sentinels.hpp"
#include "kamping/v2/views.hpp"
#include "mpi/collectives/barrier.hpp"
#include "mpi/comm.hpp"
#include "mpi/environment.hpp"

#include "../alltoallv/grid_alltoall.hpp"
#include "../alltoallv/hypercube_alltoall.hpp"
#include "../alltoallv/mpi_alltoallv.hpp"
#include "../alltoallv/pairwise_alltoall.hpp"
#include "../alltoallv/two_phase_alltoall.hpp"
#include "./alltoallv_check.hpp"
#include "./alltoallv_data.hpp"
#include "./reporting.hpp"

enum class Algorithm {
  alltoallv,
  pairwise,
  grid2d,
  grid3d,
  hypercube,
  two_phase
};

int main(int argc, char* argv[]) {
  CLI::App app;
  std::size_t num_elements_per_worker = 32000;
  app.add_option("-n,--num-elements-per-worker", num_elements_per_worker);
  std::size_t iterations = 10;
  app.add_option("-i,--iterations", iterations);
  std::uint64_t seed = 42;
  app.add_option("--seed", seed);
  std::map<std::string, Algorithm> const algorithms{
      {"alltoallv", Algorithm::alltoallv},
      {"pairwise", Algorithm::pairwise},
      {"grid2d", Algorithm::grid2d},
      {"grid3d", Algorithm::grid3d},
      {"hypercube", Algorithm::hypercube},
      {"two_phase", Algorithm::two_phase}};
  std::string algorithm_name = "alltoallv";
  app.add_option("-a,--algorithm", algorithm_name,
                 "alltoallv (direct delivery via MPI_Alltoallv) | pairwise "
                 "(direct delivery via pairwise exchange) | grid2d | "
                 "grid3d (dstl grid alltoallv, reordered by source with the "
                 "recv counts) | hypercube (requires a power-of-two number of "
                 "ranks) | two_phase (reduction to two uniform exchanges, "
                 "Sanders et al. Sec. 13.6.3)")
      ->check(CLI::IsMember(algorithms));
  bool grid_topology_aware = false;
  app.add_flag("--grid-topology-aware", grid_topology_aware,
               "grid2d/grid3d: make the last, innermost grid dimension the "
               "ranks of one compute node and split the nodes into the "
               "remaining dimensions, instead of a balanced grid (requires "
               "block placement with the same number of ranks per node)");
  std::string output_file = "stdout";
  app.add_option("--output-file", output_file,
                 "Write the report JSON here ('stdout'/'stderr' or a path; a "
                 "'.json' extension is added to file paths)");
  CLI11_PARSE(app, argc, argv);
  Algorithm const algorithm = algorithms.at(algorithm_name);

  mpi::experimental::environment env(argc, argv,
                                     mpi::experimental::ThreadLevel::single);

  mpi::experimental::comm_view world{MPI_COMM_WORLD};

  mpi::experimental::barrier(world);
  if (world.rank() == 0) {
    fmt::println(
        "thread level provided {}",
        static_cast<int>(mpi::experimental::environment::thread_level()));
  }

  nlohmann::ordered_json config;
  config["algorithm"] = algorithm_name;
  config["comm_size"] = world.size();
  config["elements_per_worker"] = num_elements_per_worker;
  config["iterations"] = iterations;
  config["seed"] = seed;
  config["i_mpi_adjust_alltoall"] = getenv_or_empty("I_MPI_ADJUST_ALLTOALL");
  config["i_mpi_adjust_alltoallv"] = getenv_or_empty("I_MPI_ADJUST_ALLTOALLV");
  config["element_bytes"] = sizeof(int);

  auto [send_buf, send_counts, send_displs] =
      generate_data(world, num_elements_per_worker, seed);
  std::size_t total_buffer_size = send_buf.size();
  kamping::v2::allreduce(kamping::v2::inplace,
                         kamping::v2::views::ref_single(total_buffer_size),
                         std::plus<>{}, world);
  mpi::experimental::barrier(world);

  if (world.rank() == 0) {
    fmt::println(
        "Finished data generation with {} elements per worker and {} elements "
        "in total",
        send_buf.size(), total_buffer_size);
  }

  std::vector<int> recv_counts(send_counts.size());
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT,
               MPI_COMM_WORLD);

  MPI_Datatype const type = MPI_INT;
  std::vector<int> expected = reference_alltoallv(
      MPI_COMM_WORLD, send_buf.data(), send_counts, send_displs, type);

  Report report;
  report.push_stats("total_elements", total_buffer_size);

  std::optional<kamping::Communicator<>> kamping_world;
  std::optional<dstl::grid_comm<dstl::execution_policy::seq>> grid;
  kamping::measurements::timer().synchronize_and_start("communicator_creation");
  if (algorithm == Algorithm::grid2d || algorithm == Algorithm::grid3d) {
    unsigned const dims = algorithm == Algorithm::grid2d ? 2u : 3u;
    if (grid_topology_aware) {
      grid.emplace(world, a2a::node_aware_dims{dims});
    } else {
      grid.emplace(world, dstl::dims_create{dims});
    }
  } else {
    kamping_world.emplace(MPI_COMM_WORLD);
  }
  kamping::measurements::timer().stop_and_append();
  report.step_setup();
  if (grid.has_value()) {
    std::vector<std::size_t> dims(grid->num_dims());
    std::vector<int> sizes(grid->num_dims());
    for (std::size_t i = 0; i < dims.size(); i++) {
      dims[i] = grid->dim_size(i);
      sizes[i] = grid->subcomm(i).size();
    }
    config["grid_dims"] = dims;
    config["grid_comm_sizes"] = sizes;
    config["grid_topology_aware"] = grid_topology_aware;
  }

  using Allocator = kamping::default_init_allocator<int>;
  auto const run_exchange = [&]() -> vec<int> {
    switch (algorithm) {
      case Algorithm::alltoallv:
        return a2a::mpi_alltoallv<Allocator>(*kamping_world, send_buf,
                                             send_counts, send_displs, type,
                                             recv_counts);
      case Algorithm::pairwise:
        return a2a::pairwise_alltoallv<Allocator>(*kamping_world, send_buf,
                                                  send_counts, send_displs,
                                                  type, recv_counts);
      case Algorithm::hypercube:
        return a2a::hypercube_alltoallv<Allocator>(
            *kamping_world, send_buf, send_counts, send_displs, type);
      case Algorithm::two_phase:
        return a2a::two_phase_alltoallv<Allocator>(
            *kamping_world, send_buf, send_counts, send_displs, type);
      case Algorithm::grid2d:
      case Algorithm::grid3d:
        return a2a::grid_alltoallv_known_counts<Allocator>(
            *grid, send_buf, send_counts, send_displs, type, recv_counts);
    }
    return {};
  };

  for (std::size_t iteration = 0; iteration < iterations; iteration++) {
    kamping::measurements::timer().synchronize_and_start(algorithm_name);
    auto recv_buf = run_exchange();
    kamping::measurements::timer().stop_and_append();
    if (!matches_reference(recv_buf, expected)) {
      std::cerr << "Invalid result!\n";
    }
    report.step_iteration();
  }

  if (world.rank() == 0) {
    auto out = make_output_stream(output_file);
    report.push_config(config);
    report.print(*out);
  }

  return 0;
}
