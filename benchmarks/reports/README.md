# Benchmark and Performance Reports

Recorded benchmark, codegen, and assembly analyses for `layout_tiled` and
`iai`. Each report documents a specific revision, hardware target, compiler,
and runtime configuration; treat them as point-in-time empirical evidence
(retained until superseded by fresh supercomputer runs).

## Baseline (`layout_tiled`)

| Report | Date | Target / Focus |
| --- | --- | --- |
| [m3-gemm-tensor-contraction.md](m3-gemm-tensor-contraction.md) | 2026-12-02 | Apple M3 (GCC 16, 4T): baseline GEMM & tensor contraction (`layout_tiled` vs. naive/loop-blocked) |
| [layout-tiled/gemm-tile-sweep.md](layout-tiled/gemm-tile-sweep.md) | 2026-08-03 | Physical `layout_tiled` tile-extent sweep on GEMM |

## Reductions (`iai::md_reduce`)

| Report | Date | Target / Focus |
| --- | --- | --- |
| [md-reduce/tensor-contraction-sol.md](md-reduce/tensor-contraction-sol.md) | 2026-08 | FP64 tensor contraction throughput vs. P-core Speed of Light |
| [md-reduce/aarch64-codegen-results-2026-11-17.md](md-reduce/aarch64-codegen-results-2026-11-17.md) | 2026-11-17 | Neoverse V2 AArch64 cross-compilation and codegen checks |
| [md-reduce/native-packed-panels-results-2026-11-18.md](md-reduce/native-packed-panels-results-2026-11-18.md) | 2026-11-18 | Native tiled layouts vs. packed panels on Tiger Lake |
| [md-reduce/tuning-comparison-2026-11-18.md](md-reduce/tuning-comparison-2026-11-18.md) | 2026-11-18 | Independent register-fragment vs. cache-schedule tuning |
| [md-reduce/storage-recommendation-benchmarks-2026-11-19.md](md-reduce/storage-recommendation-benchmarks-2026-11-19.md) | 2026-11-19 | Compile-time storage recommendation benchmarks |

## Stencils (`iai::stencil`)

| Report | Date | Target / Focus |
| --- | --- | --- |
| [m3-stencil-3d.md](m3-stencil-3d.md) | 2026-12-03 | Apple M3 (GCC 16, 4T): 3D stencil (`star` r=8/r=1, `box`), AArch64 NEON codegen & Tiger Lake AVX-512 contrast |
| [stencil/write-only-traversal-m3.md](stencil/write-only-traversal-m3.md) | 2026-12-11 | Apple M3 (GCC and Clang): write-only traversal, destination aliasing, and staged stores |
| [stencil/m3-cross-star-box.md](stencil/m3-cross-star-box.md) | 2026-12-12 | Apple M3 (GCC and Clang, 4 threads): row-major Iai, naive loops and whole-row SIMD |
| [stencil/blocking-comparison.md](stencil/blocking-comparison.md) | 2026-11-02 | Physical tiling vs. ordinary SIMD loop blocking |
| [stencil/yask-optimized-results.md](stencil/yask-optimized-results.md) | 2026-11-04 | Optimized YASK comparison (spatial and temporal blocking) |
| [stencil/macroblock-balance-results.md](stencil/macroblock-balance-results.md) | 2026-11-05 | Balanced macroblock ownership and block-level stencil execution |
| [stencil/yask-assembly-profile.md](stencil/yask-assembly-profile.md) | 2026-11-07 | YASK vs. Iai hot-loop assembly, counters, and MAQAO diagnosis |
| [stencil/yask-source-clang-results.md](stencil/yask-source-clang-results.md) | 2026-11-07 | GCC vs. Clang current-leaf assembly and YASK source audit |
