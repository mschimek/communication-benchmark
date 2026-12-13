cmake_minimum_required(VERSION 3.14)

project(alltoall-benchmark CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()

find_package(MPI REQUIRED)

include(FetchContent)
FetchContent_Declare(
  CLI11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11
  GIT_TAG v2.5.0
  EXCLUDE_FROM_ALL SYSTEM)
FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt
  GIT_TAG 11.2.0
  EXCLUDE_FROM_ALL SYSTEM)
FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping
  GIT_TAG 001f21510a7edef33248a9d4063073a7b05b5696
  EXCLUDE_FROM_ALL SYSTEM)
# Declared here so that the bootstrap of kamping v2 (which would fetch it from
# kamping's main branch) uses the same kamping commit.
FetchContent_Declare(
  kamping_types
  GIT_REPOSITORY https://github.com/kamping-site/kamping
  GIT_TAG 001f21510a7edef33248a9d4063073a7b05b5696
  SOURCE_SUBDIR kamping-types)
# kamping v2 + dSTL (grid alltoallv). Only the dstl component is needed: fetch
# the kamping-v2 monorepo and use its dstl/ subdirectory as entry point; dstl
# bootstraps kamping::v2 (and mpi::core) from the sibling directories. kamping
# v1 and v2 coexist.
FetchContent_Declare(
  dstl
  GIT_REPOSITORY https://github.com/kamping-site/kamping-v2
  GIT_TAG 202d78f4639f753b23c148083fcc79f31ccc14a9
  SOURCE_SUBDIR dstl
  EXCLUDE_FROM_ALL SYSTEM)
FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json
  GIT_TAG v3.12.0
  GIT_SHALLOW ON
  EXCLUDE_FROM_ALL SYSTEM)
FetchContent_Declare(
  kamping-nlohmann-json-adapter
  GIT_REPOSITORY https://github.com/kamping-site/kamping-nlohmann-json-adaptor
  GIT_TAG 678a15d62d90c880938262395a0fd57b411cf7ef)

FetchContent_Declare(
  kaval
  GIT_REPOSITORY https://github.com/niklas-uhl/kaval.git
  GIT_TAG main
  SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/kaval)
FetchContent_MakeAvailable(kaval)


# Make v1 available first so its kamping::types target is reused by v2's
# bootstrap rather than defined a second time.
FetchContent_MakeAvailable(CLI11 fmt kamping dstl nlohmann_json
                           kamping-nlohmann-json-adapter)

get_target_property(_mpi_core_defs mpi_core INTERFACE_COMPILE_DEFINITIONS)
list(FILTER _mpi_core_defs EXCLUDE REGEX "KAMPING_ASSERT_ASSERTION_LEVEL")
if(KAMPING_ASSERTION_LEVEL STREQUAL "none")
  list(FILTER _mpi_core_defs EXCLUDE REGEX "KAMPING_V2_ASSERT_ASSERTION_LEVEL")
  list(APPEND _mpi_core_defs KAMPING_V2_ASSERT_ASSERTION_LEVEL=0)
endif()
set_target_properties(mpi_core PROPERTIES INTERFACE_COMPILE_DEFINITIONS
                                          "${_mpi_core_defs}")

add_library(reporting STATIC benchmark/reporting.cpp)
target_link_libraries(
  reporting PUBLIC MPI::MPI_CXX kamping::kamping nlohmann_json::nlohmann_json
                   kamping::nlohmann-json-adapter)
target_compile_features(reporting PUBLIC cxx_std_20)

# Uniform all-to-all (MPI_Alltoall, pairwise, hypercube, grid).
add_executable(alltoall_benchmark benchmark/alltoall_benchmark.cpp)
target_link_libraries(alltoall_benchmark PRIVATE reporting CLI11::CLI11
                                                 fmt::fmt)

# Irregular all-to-all (MPI_Alltoallv, pairwise, grid, hypercube, two-phase).
add_executable(alltoallv_benchmark benchmark/alltoallv_benchmark.cpp)
target_link_libraries(alltoallv_benchmark PRIVATE reporting CLI11::CLI11
                                                  fmt::fmt dstl::dstl)

# Point-to-point ping-pong (round-trip) latency, as osu_latency.
add_executable(pingpong_benchmark benchmark/pingpong_benchmark.cpp)
target_link_libraries(pingpong_benchmark PRIVATE reporting CLI11::CLI11)
