# Quick start

This guide is intended to jump start new Iai users (and beginners, in particular).

## Requirements

To use Iai, you will need:

- A compatible operating system (Linux or macOS)
- A compatible C++ compiler that supports C++26 (GCC or Clang)
- CMake (>= 3.30) and a compatible build tool for building the project
  - Ninja recommended and used in our preset workflows

See [Build and integration](build.md) for CMake options and project integration details.

## Create a tiled view

Create a 4×4 view backed by 2×2 physical tiles.
The `layout_rtr` policy uses right order at both levels, so the last dimension varies fastest across tiles and within each tile.

```cpp
--8<-- "doc_examples.test.cpp:quick_start_mdspan"
--8<-- "doc_examples.test.cpp:quick_start_includes"

--8<-- "doc_examples.test.cpp:quick_start"
```

Allocate storage from the mapping's `required_span_size()`.
The caller owns that storage for the lifetime of the view.
Writing through the view applies the mapping when choosing the storage offset.

Use [CMake integration](build.md) to link the layouts target, or continue with the [tutorials](../tutorials/index.md) to compare physical orders and run a kernel.
