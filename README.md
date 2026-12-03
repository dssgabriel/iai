# Tiled layouts for C++26's `std::mdspan`

> [!WARNING]
> This repository is a Work In Progress (WIP).

## Introduction

This project implements tiled layouts for C++26's `std::mdspan`.
Tiled layouts aim to increase the performance of computationally intensive algorithms by improving both spatial and temporal data locality.

## Motivation and scope

As stated in the original MDSPAN paper, [P0009](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2022/p0009r18.html#why-custom-memory-layouts):
> More complex layouts can improve performance significantly for some algorithms. For instance, tiling [...] can improve data locality for many computations relevant to linear algebra and the discretization of partial differential equations. Tiled layouts can also improve vectorization.

When launching a kernel on a GPU, it is mandatory to express the dimensions of blocks of threads ("tiles") that will be scheduled together and are able to leverage a small but fast, shared memory. With `mdspan` standard layouts (`layout_right{_padded}`, `layout_left{_padded}`, and `layout_stride`), it is not possible to express tiling as it exists at the hardware level. This leads to more expensive reads from global memory in order to bring the relevant data into the shared memory of a thread block.
Tiled layouts also allow for better and more intuitive cache-blocking on CPU, as the data layout is naturally "cache oblivious".

## Overview & Design decisions

We propose four tiled layouts:
1. `layout_right_tiled_right`: tiles are stored in *Layout Right* w.r.t each other, and elements are stored in *Layout Right* within tiles;
2. `layout_right_tiled_left`: tiles are stored in *Layout Right* w.r.t each other, and elements are stored in *Layout Left* within tiles;
3. `layout_left_tiled_right`: tiles are stored in *Layout Left* w.r.t each other, and elements are stored in *Layout Right* within tiles;
4. `layout_left_tiled_left`: tiles are stored in *Layout Left* w.r.t each other, and elements are stored in *Layout Left* within tiles.

The proposed layouts are based on [kokkos/mdspan tiled layout example](https://github.com/kokkos/mdspan/blob/stable/examples/tiled_layout/simple_tiled_layout.cpp), and extended to support an arbitrary number of dimensions. Tile extents are only supported as compile-time parameters.


## Usage

### Pre-requisites

Ensure you have the following software installed on your system:
- C++26 conforming compiler;
- `cmake` v3.30+;
- `make` or `ninja`.

By default, this project automatically fetches [Kokkos' `mdspan` reference implementation](https://github.com/kokkos/mdspan).
Configure with `-DIAI_ENABLE_KOKKOS_MDSPAN=OFF` to use the C++ standard library's `<mdspan>` implementation instead.

`std::submdspan` integration (`submdspan_mapping` and `layout_tiled_strided`) is enabled automatically whenever the selected `mdspan` provider supports C++26 `submdspan` (`std::subextents` / `std::extent_slice`).

### Build

```bash
cmake -B <BUILDDIR>
cmake --build <BUILDDIR>
```

### Install

```bash
cmake -B <BUILDDIR>
[sudo] cmake --install <BUILDDIR>
```

### Run the examples

There is one example per layout:
- `examples/layout_right_tiled_right`;
- `examples/layout_right_tiled_left`;
- `examples/layout_left_tiled_right`;
- `examples/layout_left_tiled_left`;

```bash
cmake -B <BUILDDIR> -DIAI_BUILD_EXAMPLES=ON
cmake --build <BUILDDIR> --target <EXAMPLE>
./<BUILDDIR>/examples/<EXAMPLE>
```

## Contributing

Contributions are welcome and accepted as [pull requests](https://github.com/dssgabriel/layout-tiled/pulls).
You may also ask questions or file bug reports on the [issue tracker](https://github.com/dssgabriel/layout-tiled/issues).

### Testing

**Using CMake workflow presets (`CMakePresets.json`):**
Presets are compiler-agnostic and pick up `CXX` (or a Spack environment / gitignored `CMakeUserPresets.json`):

```bash
cmake --list-presets=all

# Standard library C++26 <mdspan> (Debug or Release)
CXX=g++ cmake --workflow --preset std-debug
CXX=g++ cmake --workflow --preset std-release

# Kokkos reference mdspan
CXX=clang++ cmake --workflow --preset kokkos-release

# Debug sanitizers (ASan+UBSan and TSan+OpenMP)
CXX=clang++ cmake --workflow --preset asan-ubsan
CXX=clang++ cmake --workflow --preset tsan
```

**Or manually:**
```bash
cmake -B <BUILDDIR> -DIAI_BUILD_TESTS=ON
cmake --build <BUILDDIR>
ctest --test-dir <BUILDDIR>
```

### Benchmarking

Available benchmarks: `gemm`, `gemv`, `tensor_contraction`, `stencil_2d`, and `stencil_3d`.

```bash
# Timed Release benchmarks with OpenMP (or use bench-checks for validation)
CXX=g++ cmake --workflow --preset bench
./build/bench/benchmarks/Release/layout_tiled.benchmarks.<BENCHMARK>
```

## License

Copyright (C) 2024-2025 CEA

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE) or https://www.apache.org/licenses/LICENSE-2.0)

The [SPDX](https://spdx.dev) license identifier for this project is `Apache-2.0`.

Unless required by applicable law or agreed to in writing, software distributed under the Apache-2.0 License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
