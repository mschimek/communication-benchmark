#pragma once

#include <concepts>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

// Open the report's output stream: "stdout"/"stderr" map to the standard
// streams, anything else is a file path (a ".json" extension is appended if
// missing). Mirrors the kascade reporting approach.
auto make_output_stream(std::string const& output_file)
    -> std::unique_ptr<std::ostream>;

// Value of an environment variable, or the empty string if it is unset (e.g.
// to record Intel MPI's I_MPI_ADJUST_* algorithm selection in the config).
std::string getenv_or_empty(char const* name);

// Collects per-iteration timer (and counter) measurements together with a
// config/stats header and prints them as one structured JSON document. Mirrors
// kascade's Report class: the iterations are reported as "timer" and
// "counters". Optionally, the iterations can be grouped into result blocks
// (e.g. one per message size): the iterations collected since the last
// finish_result() form one entry of "results", which then replaces the
// top-level "timer" and "counters".
class Report {
public:
  // Collects the measurements taken since the last step as one iteration.
  void step_iteration();
  // Drops the measurements taken since the last step (e.g. warm-up runs).
  void discard();
  // Collects the measurements taken so far as the (one-time) setup phase,
  // reported separately from the iterations.
  void step_setup();
  // Closes the current result block: `header` (e.g. the message size) with the
  // iterations collected since the last call.
  void finish_result(nlohmann::ordered_json header);
  void print(std::ostream& out);

  void push_stats(std::string const& key, std::invocable auto&& compute_stats) {
    if (stats_.contains(key)) {
      return;
    }
    stats_[key] = compute_stats();
  }

  template <typename T>
  void push_stats(std::string const& key, T const& stats) {
    push_stats(key, [&]() { return stats; });
  }

  template <typename T>
  void push_config(T const& config) {
    config_ = config;
  }

private:
  nlohmann::ordered_json config_;
  nlohmann::ordered_json stats_;
  nlohmann::ordered_json setup_;
  std::vector<nlohmann::ordered_json> results_;
  std::vector<nlohmann::ordered_json> times_;
  std::vector<nlohmann::ordered_json> counters_;
};
