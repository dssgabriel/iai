# Build and integration

Iai is header-only and requires a C++26 compiler (GCC or Clang) and CMake >= 3.30.

## Install and `find_package`

Install the headers and CMake package config:

```bash
cmake -B build
cmake --install build --prefix /path/to/prefix
```

Then link either the full library (`iai::iai`, which transitively links `layout_tiled::layout_tiled`) or the tiled layouts standalone:

```cmake
find_package(layout-tiled CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE iai::iai)
# or layouts only:
# target_link_libraries(my_app PRIVATE layout_tiled::layout_tiled)
```

## `FetchContent`

To pull Iai directly from CMake without a separate install step:

```cmake
include(FetchContent)
FetchContent_Declare(
  iai
  GIT_REPOSITORY https://github.com/dssgabriel/iai.git
  GIT_TAG main
)
FetchContent_MakeAvailable(iai)

target_link_libraries(my_app PRIVATE iai::iai)
```

## Enabling OpenMP parallelism

Iai algorithms parallelize across independent output regions automatically when compiled with OpenMP. Link `OpenMP::OpenMP_CXX` (or pass `-fopenmp`) in your consuming target:

```cmake
find_package(OpenMP REQUIRED)
target_link_libraries(my_app PRIVATE iai::iai OpenMP::OpenMP_CXX)
```

## CMake options

This section lists the available options to customize your Iai installation.

### `mdspan` options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_ENABLE_KOKKOS_MDSPAN` | `ON` | Use Kokkos `mdspan` (`OFF` uses standard-library C++26 `<mdspan>` with automatic `std::submdspan` detection) |
| `IAI_ENABLE_DEVICE_OFFLOAD` | `OFF` | Enable optional CUDA/HIP support (requires Kokkos `mdspan`) |

### General options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_BUILD_TESTS` | `OFF` | Build unit tests |
| `IAI_BUILD_BENCHMARKS` | `OFF` | Build microbenchmarks |

### Benchmark options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_BENCH_ENABLE_CHECKS` | `OFF` | Run numerical correctness checks instead of timing in benchmarks |
| `IAI_BENCH_ENABLE_OMP` | `OFF` | Enable OpenMP in benchmarks |
| `IAI_BENCH_ENABLE_BLAS` | `OFF` | Enable BLAS baseline in `gemm` / `gemv` benchmarks |
