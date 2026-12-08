# Tutorials

These walkthroughs build up from standalone tiled `std::mdspan` views to end-to-end `iai` workflows.
Every code block is compiled and verified by CTest in [`doc_examples.test.cpp`](../../../tests/layout_tiled/doc_examples.test.cpp).

1. **[Tiled layouts and slicing](tiled-layouts.md)** — Compare all four physical tile orders (`rtr`, `rtl`, `ltr`, `ltl`), inspect division-free tile-grid queries, and take non-copying slices with `std::submdspan`.
2. **[Packing, transposing, and pointwise mapping](mapping-and-copy.md)** — Pack row-major arrays into tiled storage and transpose with `iai::md_copy`, then run broadcasted and in-place pointwise transforms with `iai::md_map`.
3. **[Matrix multiplication and storage tuning](reductions-and-tuning.md)** — Run a complete pack $\to$ `iai::md_reduce` $\to$ unpack GEMM workflow and compare multiple candidate layouts at compile time with experimental `iai::tuning::recommend_storage`.
4. **[Stencils, subdomains, and OpenMP parallelism](stencils-and-openmp.md)** — Apply a five-point stencil, execute directly over a `std::submdspan` tiled subdomain, and enable OpenMP parallel execution.

Before starting, make sure you have a C++26 compiler and CMake set up as described in [Quick start](../getting-started/quick-start.md) and [Build and integration](../getting-started/build.md).
