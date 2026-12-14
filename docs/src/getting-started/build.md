# Build and integration

Iai is header-only and requires a C++26 compiler (GCC or Clang) and CMake >= 4.5.

Choose one of the following three ways to use Iai in your CMake project.
Link `iai::iai` for layouts, execution primitives and experimental tuning,
or `iai::layouts` for tiled layouts alone.

## System installation

Install the headers and Common Package Specification (CPS) metadata from the Iai source directory.

```sh
cmake -B build
cmake --install build --prefix <INSTALL_PATH>
```

In your application's `CMakeLists.txt`, load Iai and link the full library.

```cmake
find_package(iai REQUIRED)
target_link_libraries(my_app PRIVATE iai::iai)
```

For layouts alone, use the `layouts` component.

```cmake
find_package(iai REQUIRED COMPONENTS layouts)
target_link_libraries(my_app PRIVATE iai::layouts)
```

## `add_subdirectory`

If your project already contains the Iai sources, add their directory directly.

```cmake
add_subdirectory(external/iai)
target_link_libraries(my_app PRIVATE iai::iai)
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

Configure Iai with `-DIAI_ENABLE_OPENMP=ON` to enable parallel execution.
For an embedded build, set this option before adding Iai to the project.
The `iai::iai` target supplies the compiler and linker options.
The `iai::layouts` target stays independent of OpenMP.

With the default setting, Iai runs serially even if your application uses OpenMP.

## CMake options

This section lists the available options to customize your Iai installation.

### General options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_BUILD_TESTS` | `OFF` | Build unit tests with [Catch2 v3](../project/contributing.md#test-requirements) (fetched if missing) |
| `IAI_BUILD_BENCHMARKS` | `OFF` | Build microbenchmarks |

### `mdspan` options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_ENABLE_KOKKOS_MDSPAN` | `ON` | Use Kokkos `mdspan` (`OFF` uses standard-library C++26 `<mdspan>` with automatic `std::submdspan` detection) |
| `IAI_ENABLE_DEVICE_OFFLOAD` | `OFF` | Enable optional CUDA/HIP support (requires Kokkos `mdspan`) |

### Backend options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_ENABLE_OPENMP` | `OFF` | Enable the OpenMP backend for Iai |

### Benchmark options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_BENCH_ENABLE_CHECKS` | `OFF` | Run numerical correctness checks instead of timing in benchmarks |
| `IAI_BENCH_ENABLE_BLAS` | `OFF` | Enable BLAS baseline in `gemm` / `gemv` benchmarks |
