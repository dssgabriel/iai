# Stencils, subdomains, and OpenMP parallelism

This tutorial applies a 2D five-point stencil over tiled storage, shows how `iai::stencil` operates directly on unaligned `std::submdspan` subdomains, and explains how to build and run Iai kernels in parallel with OpenMP.

## 1. Five-point stencil over tiled storage

Include `<iai/stencil.hpp>`.
Pass disjoint output and input views, a neighborhood descriptor (`iai::cross<2, 1>`), and an updater callable that writes through its reference parameter `auto& value`:

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:stencil"
```

With every input element set to `2`, the four interior outputs of the $4 \times 4$ grid become `10`.
Boundary elements—where any neighbor in `cross<2, 1>` would fall outside the input—are left untouched.

## 2. Execute a stencil on a `std::submdspan` tiled subdomain

Scientific grids commonly store ghost cells around an active subdomain.
With C++26 `std::submdspan`, slice the interior region directly into a `layout_tiled_strided` view and pass it straight to `iai::stencil` without copying:

```cpp
--8<-- "doc_examples.test.cpp:tutorial_submdspan_stencil"
```

Here `dst_sub` and `src_sub` select `[1, 7) × [1, 7)` inside an $8 \times 8$ `layout_rtr<4, 4>` grid—unaligned with the $4 \times 4$ tile boundaries on both axes.
`iai::stencil` updates only the admitted interior of that slice (`[2, 6) × [2, 6)` in the parent grid) and leaves both the halo and the outer cells untouched.

## 3. Enabling OpenMP parallelism

Every `iai` algorithm (`md_map`, `md_copy`, `md_reduce`, and `stencil`) automatically partitions independent output work across OpenMP threads when OpenMP is enabled at compile time—no code changes are required in your algorithm calls, provided your updater callable is safe for concurrent invocation.

In your `CMakeLists.txt`:

```cmake
find_package(layout-tiled CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(my_stencil main.cpp)
target_link_libraries(my_stencil PRIVATE iai::iai OpenMP::OpenMP_CXX)
```

At runtime, control thread count and placement using standard OpenMP environment variables:

```bash
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores ./my_stencil
```

See the [Stencils and neighborhoods](../api/stencil.md) API reference and [Build and integration](../getting-started/build.md) for full details.
