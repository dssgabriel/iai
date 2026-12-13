# Build and integration

Iai is header-only and requires a C++26 compiler (GCC or Clang) and CMake >= 4.5.

## Install and `find_package`

Install the headers and Common Package Specification (CPS) files into a clean prefix.

```bash
cmake -B build
cmake --install build --prefix /path/to/prefix
```

Configure your application with `-DCMAKE_PREFIX_PATH=/path/to/prefix`.
For the full library, add these lines to your application's `CMakeLists.txt`.

```cmake
find_package(iai CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE iai::iai)
```

`iai::iai` brings in both layouts and tuning. To use either independently,
choose the corresponding package and target below.

| Package lookup | Target | Requirements |
| :--- | :--- | :--- |
| `find_package(layout_tiled CONFIG REQUIRED)` | `layout_tiled::layout_tiled` | C++26 and the selected mdspan provider |
| `find_package(iai CONFIG REQUIRED)` | `iai::tuning` | C++23 for `<iai/tuning/storage.hpp>` |

Keep the installation together when relocating it. The default installation
includes Kokkos mdspan and its compatibility headers. With
`IAI_ENABLE_KOKKOS_MDSPAN=OFF`, consumers must supply a standard library with
`<mdspan>`. The tuning target itself has no mdspan dependency.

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
find_package(OpenMP REQUIRED COMPONENTS CXX)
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
