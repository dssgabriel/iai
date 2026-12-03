# AGENTS.md

C++26 header-only tiled `std::mdspan` layouts (`layout_tiled`) and layout-aware
execution primitives (`iai`).

## Repository layout

- `include/layout_tiled/` — Tiled `mdspan` layouts (`layout_{right,left}_tiled_{right,left}`, `layout_tiled_strided`, `submdspan_mapping`).
- `include/iai/` — Layout-aware execution (`md_reduce`, `stencil`, storage tuning) built on `layout_tiled`.
- `tests/layout_tiled/` — GoogleTest suite for both `layout_tiled` and `iai`.
- `examples/` — Per-layout usage examples.
- `benchmarks/` — Microbenchmarks (`gemm`, `tensor_contraction`, `stencil_2d`, `stencil_3d`, and `scripts/`).
- `docs/` — User-facing API guides (`docs/README.md`).
- `design/` — Architecture RFCs, plans, reviews, agent handoffs, and performance reports (`design/README.md`).
- `cmake/`, `.github/workflows/` — CMake install config and CI (`build.yml`, `lint.yml`).

## Design and context documents (`design/`)

Start at `design/README.md` before making architectural or performance changes:

- `design/architecture.md`, `design/locality.md` — Core architecture, invariants, and terminology.
- `design/layout-tiled/README.md` — Physical tiling geometry and indexing codegen notes.
- `design/md-reduce/README.md` — Reduction nomenclature, execution strategy, cache budgets, handoffs, and measurements.
- `design/stencil/README.md` — Stencil nomenclature, execution internals, implementation plans, and reviews.
- `design/md-map/exploration.md` — Proposed mapping operations and open questions.
- `design/tuning/README.md` — Storage/execution tuning RFCs and internal policy boundaries.
- `design/perf-analysis/` — Standalone benchmark and assembly analyses.

Historical handoffs, plans, and reports describe the revision they name; verify
current behavior against `include/`, `tests/`, and `docs/`.

## Build and test

Requires a C++26 compiler (**GCC or Clang**), CMake >= 3.30, and Ninja.

```bash
cmake -G "Ninja Multi-Config" -B build \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DLAYOUT_TILED_BUILD_TESTS=ON

cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure

cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Key CMake options:

- `LAYOUT_TILED_ENABLE_KOKKOS_MDSPAN=ON|OFF` — Default `ON` (fetches Kokkos `mdspan`); set `OFF` to use the standard library's C++26 `<mdspan>` (with automatic `std::submdspan` detection).
- `LAYOUT_TILED_BUILD_TESTS`, `LAYOUT_TILED_BUILD_EXAMPLES`, `LAYOUT_TILED_BUILD_BENCHMARKS` — Toggle suites (all `OFF` by default).
- `LAYOUT_TILED_BENCH_ENABLE_CHECKS`, `LAYOUT_TILED_BENCH_ENABLE_OMP`, `LAYOUT_TILED_BENCH_ENABLE_BLAS` — Benchmark controls.
- `LAYOUT_TILED_ENABLE_DEVICE_OFFLOAD` — Optional CUDA/HIP support (`OFF` by default).

## Formatting and linting

Run `pre-commit` before committing (enforces trailing whitespace, EOF newlines,
`clang-format` via `.clang-format`, and `gersemi` via `.cmake-format`):

```bash
pre-commit run --all-files
# or on specific files:
pre-commit run --files <paths...>
```

CI (`.github/workflows/lint.yml`) also runs `clang-tidy` using `.clang-tidy`
(with `WarningsAsErrors: 'clang*'`). When running `clang-tidy` locally:

- Do not run `clang-tidy --fix` with `--header-filter` across multiple translation units in one invocation (concurrent edits can corrupt shared headers).
- Do not pass textual include fragments (e.g. `include/iai/detail/stencil_microtile.hpp`) standalone; lint their including header or a test `.cpp` with `--header-filter='.*/include/(layout_tiled|iai)/.*'`.

## Guidelines

- **Compilers:** Target GCC and Clang only (Linux/macOS, C++26). Do not add MSVC support or workarounds (`_MSC_VER`, `__forceinline`, etc.).
- **Verification:** Test code changes with both **GCC and Clang** in **Debug and Release** (watch for Release-only warnings), aim for 0 `clang-tidy` warnings, and ensure `pre-commit` passes.
- **Commits:** Use Conventional Commits (`feat(iai): ...`, `perf(bench): ...`, `docs: ...`) and include a `Signed-off-by:` trailer (DCO).
- **Docs placement:** Put current public API documentation in `docs/`; put RFCs, rationale, plans, handoffs, and experiment reports in `design/` and link them from the relevant area `README.md`.
- **Optional tooling:** Standard `git` and the GitHub web UI are all that is required; colocated `jj` (Jujutsu) and the `gh` CLI can optionally be used when convenient for rebasing branches or managing PRs.
