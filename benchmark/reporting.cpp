#include "reporting.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <kamping/communicator.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>
#include <kamping/nlohmann_json_adapter/printer.hpp>

auto make_output_stream(std::string const& output_file)
    -> std::unique_ptr<std::ostream> {
  if (output_file == "stdout") {
    return std::make_unique<std::ostream>(std::cout.rdbuf());
  }
  if (output_file == "stderr") {
    return std::make_unique<std::ostream>(std::cerr.rdbuf());
  }
  auto path = std::filesystem::path(output_file);
  if (path.extension() != ".json") {
    path.replace_extension(".json");
  }
  auto file_stream = std::make_unique<std::ofstream>(path);
  if (!file_stream->is_open()) {
    throw std::runtime_error("Failed to open output file: " + path.string());
  }
  return file_stream;
}

std::string getenv_or_empty(char const* name) {
  char const* val = std::getenv(name);
  return val == nullptr ? std::string{} : std::string{val};
}

void Report::step_setup() {
  kamping::measurements::NLohmannJsonPrinter time_printer;
  kamping::measurements::timer().aggregate_and_print(time_printer);
  if (kamping::comm_world().is_root()) {
    setup_ = time_printer.json();
  }
  kamping::measurements::timer().clear();
}

void Report::step_iteration() {
  kamping::measurements::NLohmannJsonPrinter time_printer;
  kamping::measurements::timer().aggregate_and_print(time_printer);
  if (kamping::comm_world().is_root()) {
    times_.emplace_back(time_printer.json());
  }
  kamping::measurements::timer().clear();

  using counter_type = typename std::remove_reference_t<
      decltype(kamping::measurements::counter())>::DataType;
  kamping::measurements::NLohmannJsonPrinter<counter_type> counter_printer;
  kamping::measurements::counter().aggregate_and_print(counter_printer);
  if (kamping::comm_world().is_root()) {
    counters_.emplace_back(counter_printer.json());
  }
  kamping::measurements::counter().clear();
}

void Report::discard() {
  kamping::measurements::timer().clear();
  kamping::measurements::counter().clear();
}

void Report::finish_result(nlohmann::ordered_json header) {
  if (kamping::comm_world().is_root()) {
    header["timer"] = std::move(times_);
    header["counters"] = std::move(counters_);
    results_.push_back(std::move(header));
  }
  times_.clear();
  counters_.clear();
}

void Report::print(std::ostream& out) {
  if (kamping::comm_world().is_root()) {
    nlohmann::ordered_json json;
    json["config"] = config_;
    json["stats"] = stats_;
    json["setup"] = setup_;
    if (results_.empty()) {
      json["timer"] = times_;
      json["counters"] = counters_;
    } else {
      json["results"] = results_;
    }
    out << json.dump(2) << '\n';
  }
}
