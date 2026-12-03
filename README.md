<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/iai-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/iai-logo-light.svg">
    <img alt="Iai logo" src="docs/assets/iai-logo-light.svg" width="220">
  </picture>
</p>

<h1 align="center">Iai</h1>

> [!WARNING]
> This repository is under active research and development; public APIs may still evolve.

**Iai** is a header-only C++26 library providing:

1. **`layout_tiled`** — Generic, arbitrary-rank physical tiled layouts for `std::mdspan` (`layout_rtr`, `layout_rtl`, `layout_ltr`, `layout_ltl`), with full `std::submdspan` integration (`layout_tiled_strided`, `submdspan_mapping`).
2. **`iai`** — Layout-aware execution primitives (`iai::md_reduce`, `iai::stencil`) and compile-time storage tuning (`iai::tuning`) that derive cache blocking, traversal order, SIMD direction, and OpenMP work distribution directly from `mdspan` layout types and operand bindings.

## Motivation

As highlighted in the original `std::mdspan` proposal ([P0009](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2022/p0009r18.html#why-custom-memory-layouts)):

> More complex layouts can improve performance significantly for some algorithms. For instance, tiling [...] can improve data locality for many computations relevant to linear algebra and the discretization of partial differential equations. Tiled layouts can also improve vectorization.

Standard `mdspan` layouts (`layout_right`, `layout_left`, `layout_stride`) cannot express blocked/tiled memory organization directly in the view type. By encoding physical tiling into the `mdspan` layout mapping (`layout_tiled`) and coordinating execution with that layout (`iai`), kernels can achieve cache/TLB locality and vectorization portably across CPU architectures (x86-64 and AArch64) without sacrificing standard `mdspan` semantics.

## Features

### Tiled `std::mdspan` Layouts (`include/layout_tiled/`)

Arbitrary-rank compile-time tiled layout policies (building on the [Kokkos `mdspan` tiled layout example](https://github.com/kokkos/mdspan/blob/stable/examples/tiled_layout/simple_tiled_layout.cpp)):

| Layout policy | Short alias | Outer (tile) order | Inner (element) order |
| :--- | :--- | :--- | :--- |
| `layout_right_tiled_right<Ts...>` | `layout_rtr<Ts...>` | Row-major (`layout_right`) | Row-major (`layout_right`) |
| `layout_right_tiled_left<Ts...>` | `layout_rtl<Ts...>` | Row-major (`layout_right`) | Column-major (`layout_left`) |
| `layout_left_tiled_right<Ts...>` | `layout_ltr<Ts...>` | Column-major (`layout_left`) | Row-major (`layout_right`) |
| `layout_left_tiled_left<Ts...>` | `layout_ltl<Ts...>` | Column-major (`layout_left`) | Column-major (`layout_left`) |

- **`std::submdspan` support:** `submdspan_mapping` and `layout_tiled_strided` are enabled automatically whenever the selected `<mdspan>` provider supports C++26 `submdspan`.

### Layout-Aware Execution (`include/iai/`)

- **`iai::md_reduce`** — Projected multidimensional reductions (GEMM, GEMV, tensor contractions) over tiled `mdspan` views using lazy axis bindings (`iai::in`, `iai::out`, `iai::inout`).
- **`iai::stencil`** — Layout-aware stencil execution over both standard (`layout_right`, `layout_left`, `layout_stride`) and tiled `mdspan` views, with compile-time halo/interior splitting and pattern helpers (`iai::cross`, `iai::star`, `iai::box`, `iai::neighborhood`).
- **`iai::tuning`** — Compile-time storage layout recommendations for reduction workloads.

## Quick Example

```cpp
#include <cstddef>
#include <mdspan>

#include <iai/md_reduce.hpp>
#include <iai/stencil.hpp>
#include <layout_tiled/layout_rtr.hpp>

using tile_layout = layout_tiled::layout_rtr<32, 32>;
using tile_view   = std::mdspan<double, std::dextents<std::size_t, 2>, tile_layout>;

enum : std::size_t { I, J, K };

void examples(tile_view C, tile_view A, tile_view B, tile_view next, tile_view curr) {
  // Layout-aware GEMM: C[i, j] = sum_k A[i, k] * B[k, j]
  iai::md_reduce<K>(
    iai::out<I, J>(C, 0.0),
    iai::in<I, K>(A),
    iai::in<K, J>(B),
    [](auto& acc, auto a, auto b) { acc += a * b; }
  );

  // Layout-aware 2D 5-point stencil
  constexpr auto cross = iai::cross<2, 1>;
  iai::stencil<I, J>(next, curr, cross, [](auto& out, auto pts) {
    auto [north, west, center, east, south] = pts;
    out = center + 0.25 * (north + west + east + south);
  });
}
```

## Documentation

- **User API guides:** [docs/README.md](docs/README.md)
  - [Tiled layouts](docs/layout-tiled.md)
  - [Projected reductions (`iai::md_reduce`)](docs/md-reduce.md)
  - [Stencil execution (`iai::stencil`)](docs/stencil.md) & [patterns](docs/stencil-patterns.md)
  - [Storage tuning (`iai::tuning`)](docs/tuning.md)
- **Architecture & computational model:** [design/README.md](design/README.md)
- **Empirical performance reports:** [benchmarks/reports/README.md](benchmarks/reports/README.md)

## Usage

### Prerequisites

- A C++26 compiler (**GCC** or **Clang**, Linux or macOS)
- **CMake** ≥ 3.30
- **Ninja** (recommended; used by `CMakePresets.json`)

By default, CMake fetches [Kokkos' reference `mdspan`](https://github.com/kokkos/mdspan). Set `-DIAI_ENABLE_KOKKOS_MDSPAN=OFF` to use the compiler's C++26 standard library `<mdspan>` (with automatic `std::submdspan` detection).

### Consuming with CMake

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

### Key CMake Options

| Option | Default | Description |
| :--- | :---: | :--- |
| `IAI_ENABLE_KOKKOS_MDSPAN` | `ON` | Use Kokkos `mdspan` (`OFF` uses C++26 `<mdspan>`) |
| `IAI_ENABLE_DEVICE_OFFLOAD` | `OFF` | Enable optional CUDA/HIP support |
| `IAI_BUILD_TESTS` | `OFF` | Build unit tests |
| `IAI_BUILD_EXAMPLES` | `OFF` | Build layout examples |
| `IAI_BUILD_BENCHMARKS` | `OFF` | Build microbenchmarks |
| `IAI_BENCH_ENABLE_OMP` | `OFF` | Enable OpenMP in benchmarks (and parallel stencil tests) |
| `IAI_BENCH_ENABLE_CHECKS` | `OFF` | Run numerical correctness checks instead of timing in benchmarks |
| `IAI_BENCH_ENABLE_BLAS` | `OFF` | Enable BLAS baseline in `gemm` / `gemv` benchmarks |

### Building, Testing, and Benchmarking

Use the compiler-agnostic workflow presets in [CMakePresets.json](CMakePresets.json) (compiler is selected via `CXX`, a Spack environment, or a gitignored `CMakeUserPresets.json`):

```bash
cmake --list-presets=all

# Unit tests with standard library C++26 <mdspan> (Debug or Release)
CXX=g++ cmake --workflow --preset std-debug
CXX=g++ cmake --workflow --preset std-release

# Unit tests with Kokkos reference mdspan
CXX=clang++ cmake --workflow --preset kokkos-release

# Debug sanitizers (ASan+UBSan and TSan+OpenMP)
CXX=clang++ cmake --workflow --preset asan-ubsan
CXX=clang++ cmake --workflow --preset tsan

# Benchmarks (gemm, gemv, tensor_contraction, stencil_2d, stencil_3d)
CXX=g++ cmake --workflow --preset bench
./build/bench/benchmarks/Release/layout_tiled.benchmarks.<BENCHMARK>

# Benchmark correctness checks
CXX=g++ cmake --workflow --preset bench-checks
```

### Examples

One standalone example is provided per tiled layout (`examples/layout_{rtr,rtl,ltr,ltl}.cpp`):

```bash
cmake -G "Ninja Multi-Config" -B build -DIAI_BUILD_EXAMPLES=ON
cmake --build build --config Release
./build/examples/Release/layout_tiled.examples.layout_rtr
```

## Contributing

Contributions are welcome via [pull requests](https://github.com/dssgabriel/iai/pulls), and bug reports or proposals via the [issue tracker](https://github.com/dssgabriel/iai/issues).

- Follow [Conventional Commits](https://www.conventionalcommits.org/) and include a DCO `Signed-off-by:` trailer (`git commit -s`).
- Run `pre-commit run --all-files` before opening a PR (checks whitespace, EOF newlines, `clang-format`, and `gersemi`).
- Verify changes with both GCC and Clang in Debug and Release modes.

## Citation

If you use Iai or its tiled `std::mdspan` layouts in academic work, please cite our COMPAS 2025 paper (also available via GitHub's *Cite this repository* button via [CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{dossantos:hal-05477545,
  title       = {{Generic tiled layouts for high-performance multidimensional data structures}},
  author      = {Dos Santos, Gabriel and Chevalier, C{\'e}dric and Taboada, Hugo and P{\'e}rache, Marc},
  booktitle   = {{COMPAS 2025 - Conf{\'e}rence francophone d'informatique en Parall{\'e}lisme, Architecture et Syst{\`e}me}},
  address     = {Bordeaux, France},
  year        = {2025},
  month       = jun,
  url         = {https://hal.science/hal-05477545},
  hal_id      = {hal-05477545}
}
```

## License

Copyright (C) 2024–2026 CEA

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE) or https://www.apache.org/licenses/LICENSE-2.0).

The [SPDX](https://spdx.dev) license identifier for this project is `Apache-2.0`.
