
#include <mpi.h>
#include <CLI/CLI.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include <nlohmann/json.hpp>

#include "./reporting.hpp"

namespace {

struct Config {
  std::size_t min_size = 0;
  std::size_t max_size = std::size_t{1} << 22;
  std::size_t iterations = 10000;
  std::size_t iterations_large = 1000;
  std::size_t warmup = 100;
  std::size_t warmup_large = 10;
  std::size_t large_threshold = 8192;
  int sender = 0;
  int receiver = 1;
  std::string output_file = "stdout";
};

struct SizeResult {
  std::size_t bytes = 0;
  std::size_t iterations = 0;
  std::vector<double> round_trips_us;
  bool valid = true;
};

std::string processor_name() {
  std::array<char, MPI_MAX_PROCESSOR_NAME> name{};
  int length = 0;
  MPI_Get_processor_name(name.data(), &length);
  return {name.data(), static_cast<std::size_t>(length)};
}

using Buffer = std::unique_ptr<char, decltype(&std::free)>;

Buffer page_aligned_buffer(std::size_t bytes) {
  auto const page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  std::size_t const rounded =
      std::max((bytes + page - 1) / page, std::size_t{1}) * page;
  auto* const data = static_cast<char*>(std::aligned_alloc(page, rounded));
  if (data == nullptr) {
    throw std::bad_alloc();
  }
  return {data, &std::free};
}

std::vector<SizeResult> run_benchmark(Config const& config,
                                      MPI_Comm pair_comm,
                                      bool is_sender) {
  std::vector<std::size_t> sizes;
  if (config.min_size == 0) {
    sizes.push_back(0);
  }
  for (std::size_t bytes = std::max<std::size_t>(config.min_size, 1);
       bytes <= config.max_size; bytes *= 2) {
    sizes.push_back(bytes);
  }

  Buffer const send_buf = page_aligned_buffer(config.max_size);
  Buffer const recv_buf = page_aligned_buffer(config.max_size);
  for (std::size_t i = 0; i < config.max_size; i++) {
    send_buf.get()[i] = static_cast<char>(i * 31 + 7);
  }
  std::fill(recv_buf.get(), recv_buf.get() + config.max_size, char{0});

  int const peer = is_sender ? 1 : 0;
  std::vector<SizeResult> results;
  for (std::size_t const bytes : sizes) {
    bool const large = bytes > config.large_threshold;
    std::size_t const timed =
        large ? config.iterations_large : config.iterations;
    std::size_t const warmup = large ? config.warmup_large : config.warmup;
    int const count = static_cast<int>(bytes);
    auto round_trip = [&] {
      if (is_sender) {
        MPI_Send(send_buf.get(), count, MPI_CHAR, peer, 1, pair_comm);
        MPI_Recv(recv_buf.get(), count, MPI_CHAR, peer, 1, pair_comm,
                 MPI_STATUS_IGNORE);
      } else {
        MPI_Recv(recv_buf.get(), count, MPI_CHAR, peer, 1, pair_comm,
                 MPI_STATUS_IGNORE);
        MPI_Send(recv_buf.get(), count, MPI_CHAR, peer, 1, pair_comm);
      }
    };

    MPI_Barrier(pair_comm);
    for (std::size_t i = 0; i < warmup; i++) {
      round_trip();
    }
    SizeResult result;
    result.bytes = bytes;
    result.iterations = timed;
    result.round_trips_us.resize(timed);
    for (std::size_t i = 0; i < timed; i++) {
      auto const start = std::chrono::steady_clock::now();
      round_trip();
      std::chrono::duration<double, std::micro> const elapsed =
          std::chrono::steady_clock::now() - start;
      result.round_trips_us[i] = elapsed.count();
    }
    if (is_sender) {
      result.valid =
          std::equal(send_buf.get(), send_buf.get() + count, recv_buf.get());
      if (!result.valid) {
        std::cerr << "Invalid result for " << bytes << " bytes!\n";
      }
    }
    results.push_back(std::move(result));
    std::fill(recv_buf.get(), recv_buf.get() + count, char{0});
  }
  return results;
}

void wait_for_sender(int sender) {
  MPI_Request request = MPI_REQUEST_NULL;
  MPI_Irecv(nullptr, 0, MPI_CHAR, sender, 2, MPI_COMM_WORLD, &request);
  int done = 0;
  MPI_Test(&request, &done, MPI_STATUS_IGNORE);
  while (done == 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MPI_Test(&request, &done, MPI_STATUS_IGNORE);
  }
}

void release_others(int sender, int receiver, int num_ranks) {
  for (int other = 0; other < num_ranks; other++) {
    if (other != sender && other != receiver) {
      MPI_Send(nullptr, 0, MPI_CHAR, other, 2, MPI_COMM_WORLD);
    }
  }
}

void report(Config const& config,
            int num_ranks,
            std::string const& sender_node,
            std::string const& receiver_node,
            std::vector<SizeResult> const& results) {
  nlohmann::ordered_json results_json = nlohmann::ordered_json::array();
  for (SizeResult const& size_result : results) {
    std::vector<double> sorted = size_result.round_trips_us;
    std::sort(sorted.begin(), sorted.end());
    std::size_t const mid = sorted.size() / 2;
    double const median = sorted.size() % 2 == 1
                              ? sorted[mid]
                              : (sorted[mid - 1] + sorted[mid]) / 2;
    double const mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) /
                        static_cast<double>(sorted.size());
    nlohmann::ordered_json result;
    result["bytes"] = size_result.bytes;
    result["iterations"] = size_result.iterations;
    result["round_trip_min_us"] = sorted.front();
    result["round_trip_median_us"] = median;
    result["round_trip_mean_us"] = mean;
    result["round_trip_max_us"] = sorted.back();
    result["latency_us"] = median / 2;
    result["round_trips_us"] = size_result.round_trips_us;
    result["valid"] = size_result.valid;
    results_json.push_back(result);
    std::cerr << size_result.bytes << " B: round trip min " << sorted.front()
              << " us, median " << median << " us, max " << sorted.back()
              << " us, latency " << median / 2 << " us\n";
  }

  nlohmann::ordered_json config_json;
  config_json["benchmark"] = "pingpong";
  config_json["num_ranks"] = num_ranks;
  config_json["sender"] = config.sender;
  config_json["receiver"] = config.receiver;
  config_json["sender_node"] = sender_node;
  config_json["receiver_node"] = receiver_node;
  config_json["min_size"] = config.min_size;
  config_json["max_size"] = config.max_size;
  config_json["iterations"] = config.iterations;
  config_json["iterations_large"] = config.iterations_large;
  config_json["warmup"] = config.warmup;
  config_json["warmup_large"] = config.warmup_large;
  char const* const rndv_thresh = std::getenv("PSM2_MQ_RNDV_HFI_THRESH");
  config_json["psm2_mq_rndv_hfi_thresh"] =
      rndv_thresh != nullptr ? nlohmann::ordered_json(rndv_thresh) : nullptr;
  config_json["large_threshold"] = config.large_threshold;

  nlohmann::ordered_json json;
  json["config"] = config_json;
  json["results"] = results_json;
  auto out = make_output_stream(config.output_file);
  *out << json.dump(2) << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
  CLI::App app{"MPI ping-pong (round-trip) latency benchmark, as osu_latency"};
  Config config;
  app.add_option("--min-size", config.min_size,
                 "Smallest message size in bytes");
  app.add_option("--max-size", config.max_size,
                 "Largest message size in bytes; sizes double from "
                 "max(min-size, 1) on. At most INT_MAX, as it is passed to "
                 "MPI as an int count")
      ->check(CLI::Range(std::size_t{0}, static_cast<std::size_t>(
                                             std::numeric_limits<int>::max())));
  app.add_option("-i,--iterations", config.iterations,
                 "Timed round trips per size up to --large-threshold")
      ->check(
          CLI::Range(std::size_t{1}, std::numeric_limits<std::size_t>::max()));
  app.add_option("--iterations-large", config.iterations_large,
                 "Timed round trips per size above --large-threshold")
      ->check(
          CLI::Range(std::size_t{1}, std::numeric_limits<std::size_t>::max()));
  app.add_option("--warmup", config.warmup,
                 "Untimed warm-up round trips per size up to "
                 "--large-threshold");
  app.add_option("--warmup-large", config.warmup_large,
                 "Untimed warm-up round trips per size above "
                 "--large-threshold");
  app.add_option("--large-threshold", config.large_threshold,
                 "Message size in bytes above which the *-large iteration "
                 "counts apply");
  app.add_option("--sender", config.sender, "Rank that starts each round trip");
  app.add_option("--receiver", config.receiver,
                 "Rank that echoes the messages (-1: the last rank)");
  app.add_option("--output-file", config.output_file,
                 "Write the report JSON here ('stdout'/'stderr' or a path; a "
                 "'.json' extension is added to file paths)");
  CLI11_PARSE(app, argc, argv);

  MPI_Init(&argc, &argv);
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (config.receiver < 0) {
    config.receiver = size - 1;
  }
  int const sender = config.sender;
  int const receiver = config.receiver;
  if (sender < 0 || sender >= size || receiver < 0 || receiver >= size ||
      sender == receiver) {
    if (rank == 0) {
      std::cerr << "--sender and --receiver must be two distinct ranks in [0, "
                << size << ")\n";
    }
    MPI_Finalize();
    return 1;
  }

  std::string const local_name = processor_name();
  std::array<char, MPI_MAX_PROCESSOR_NAME> receiver_name{};
  if (rank == receiver) {
    MPI_Send(local_name.c_str(), static_cast<int>(local_name.size()) + 1,
             MPI_CHAR, sender, 0, MPI_COMM_WORLD);
  } else if (rank == sender) {
    MPI_Recv(receiver_name.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, receiver,
             0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  }

  bool const in_pair = rank == sender || rank == receiver;
  MPI_Comm pair_comm = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD, in_pair ? 0 : MPI_UNDEFINED,
                 rank == sender ? 0 : 1, &pair_comm);
  std::vector<SizeResult> results;
  if (in_pair) {
    results = run_benchmark(config, pair_comm, rank == sender);
    MPI_Comm_free(&pair_comm);
  } else {
    wait_for_sender(sender);
  }
  if (rank == sender) {
    release_others(sender, receiver, size);
  }

  bool const all_valid =
      std::all_of(results.begin(), results.end(),
                  [](SizeResult const& result) { return result.valid; });
  if (rank == sender) {
    report(config, size, local_name, std::string{receiver_name.data()},
           results);
  }

  MPI_Finalize();
  return all_valid ? 0 : 1;
}
