# Four-thread stencil traversal on Apple M3

The row-major Iai path beats the benchmark's naive row-major loop in all
18 comparisons. The gap narrows when the handwritten loop distributes whole
rows. For the 128³ cross that loop wins with both compilers. Results for the
256³ star and box varied substantially across trials.

## Method

The [stencil PR](https://github.com/dssgabriel/iai/pull/59) working tree used
Kokkos mdspan, FP64, GCC 16.2.0 and Clang 23.1.7 with
`-std=c++26 -O3 -DNDEBUG -march=native -fopenmp`. Each process used four
OpenMP threads with dynamic teams disabled and both cache overrides unset.
GCC's runtime reported that affinity was unsupported. Core placement was
unverified.

Each kernel adds the center to the mean of its neighbors. The cross, star and
box use 5, 17 and 9 points in 2D and 7, 19 and 27 points in 3D, including
the center. Compare `-i IAI-R` and `-i N-R` with `-n` set to the edge length
and `-p cross`, `-p star` or `-p box`. The naive loop collapses all spatial
axes. A separate experimental build of N-R parallelized only the outer loop
in 2D and the two outer axes in 3D, with `omp simd` on the innermost loop.
The experimental variant is not a shipped benchmark option.

One process ran at a time, rotating implementation order. Each trial used
three warmups and eleven epochs of at least 50 ms. Entries are medians over
two trials for 2048² and 128³, three for 256³. Times are milliseconds per
application. MdAPE is the median of Iai's per-trial nanobench errors.
Speedups use paired baseline time divided by Iai time, so values above 1
favor Iai.

| Compiler | Grid | Shape | Iai ms | MdAPE | N-R ms | Whole-row ms | vs N-R | vs whole-row |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GCC | 2048² | cross | 0.860 | 0.40% | 1.306 | 0.866 | 1.52× | 1.01× |
| GCC | 2048² | star | 1.534 | 0.83% | 2.777 | 1.515 | 1.81× | 0.99× |
| GCC | 2048² | box | 1.037 | 1.64% | 1.742 | 1.004 | 1.69× | 0.97× |
| GCC | 128³ | cross | 0.430 | 2.48% | 0.965 | 0.388 | 2.25× | 0.90× |
| GCC | 128³ | star | 0.925 | 0.46% | 1.755 | 0.941 | 1.90× | 1.02× |
| GCC | 128³ | box | 1.310 | 0.32% | 2.219 | 1.332 | 1.69× | 1.02× |
| GCC | 256³ | cross | 4.951 | 1.97% | 8.044 | 4.990 | 1.61× | 1.02× |
| GCC | 256³ | star | 25.662 | 0.12% | 65.371 | 29.569 | 2.55× | 1.15× |
| GCC | 256³ | box | 24.756 | 0.17% | 63.758 | 30.180 | 2.58× | 0.95× |
| Clang | 2048² | cross | 0.862 | 0.21% | 1.495 | 0.864 | 1.73× | 1.00× |
| Clang | 2048² | star | 1.566 | 1.45% | 2.561 | 1.557 | 1.64× | 0.99× |
| Clang | 2048² | box | 1.025 | 0.25% | 1.717 | 0.991 | 1.68× | 0.97× |
| Clang | 128³ | cross | 0.415 | 1.33% | 1.495 | 0.359 | 3.60× | 0.86× |
| Clang | 128³ | star | 0.996 | 4.01% | 2.744 | 0.971 | 2.71× | 0.97× |
| Clang | 128³ | box | 1.286 | 0.74% | 2.545 | 1.274 | 1.98× | 0.99× |
| Clang | 256³ | cross | 4.740 | 0.62% | 12.904 | 4.582 | 2.61× | 0.96× |
| Clang | 256³ | star | 27.955 | 0.07% | 64.991 | 24.141 | 2.30× | 0.82× |
| Clang | 256³ | box | 30.663 | 0.17% | 68.528 | 27.794 | 2.23× | 0.91× |
