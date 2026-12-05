# Build and project integration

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

## CMake options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_ENABLE_KOKKOS_MDSPAN` | `ON` | Use Kokkos `mdspan` (`OFF` uses C++26 `<mdspan>`) |
| `IAI_ENABLE_DEVICE_OFFLOAD` | `OFF` | Enable optional CUDA/HIP support |
| `IAI_BUILD_TESTS` | `OFF` | Build unit tests |
| `IAI_BUILD_BENCHMARKS` | `OFF` | Build microbenchmarks |
| `IAI_BENCH_ENABLE_OMP` | `OFF` | Enable OpenMP in benchmarks (and parallel stencil tests) |
| `IAI_BENCH_ENABLE_CHECKS` | `OFF` | Run numerical correctness checks instead of timing in benchmarks |
| `IAI_BENCH_ENABLE_BLAS` | `OFF` | Enable BLAS baseline in `gemm` / `gemv` benchmarks |
