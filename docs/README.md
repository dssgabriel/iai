# Iai

Iai is a header-only C++26 library for physical tiled storage and layout-aware
multidimensional computation.

- [`layout_tiled`](layout-tiled.md) provides arbitrary-rank physical tiled
  `std::mdspan` mappings with independent tile and element orders.
- [`iai`](model/iai.md) derives execution geometry from operand mappings for
  projected reductions and stencils. It also recommends physical storage
  tiles for supported reduction workloads.

Start with [a tiled view](quick-start.md), or see
[requirements](requirements.md) and [CMake integration](build.md).

Iai is under active research and development. Public APIs may evolve.
