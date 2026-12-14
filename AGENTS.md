# AGENTS.md

C++26 header-only tiled `std::mdspan` layouts (`layout_tiled`) and layout-aware
execution primitives (`iai`).

## Repository layout

- `include/layout_tiled/` — Tiled `mdspan` layouts (`layout_{right,left}_tiled_{right,left}`, `layout_tiled_strided`, `submdspan_mapping`).
- `include/iai/` — Layout-aware execution (`md_reduce`, `stencil`, storage tuning) built on `layout_tiled`.
- `tests/layout_tiled/` — Catch2 suite for both `layout_tiled` and `iai`.
- `tests/layout_tiled/doc_examples.test.cpp` — CTest-backed documentation examples.
- `benchmarks/` — Microbenchmarks (`gemm`, `gemv`, `tensor_contraction`, `stencil_2d`, `stencil_3d`) and recorded performance reports (`benchmarks/reports/`).
- `docs/src/` — User-facing API guides (`docs/src/README.md`).
- `design/` — Living architecture, computational model, RFCs, and internal design notes mirroring `include/` (`design/README.md`).
- `CMakeLists.txt`, `.github/workflows/` — CMake build, CPS packaging and CI (`build.yml`, `lint.yml`).

## Design and context documents (`design/`)

Start at `design/README.md` before making architectural or performance changes:

- `design/iai/computational_model.md` — Core concepts and model: locality rationale, operand bindings/projections, work distribution, YASK folding as physical tiling, and future `std::execution` integration.
- `design/iai/architecture.md` — Realization of the computational model in C++, canonical component vocabulary, lowering, contracts, and invariants.
- `design/iai/accelerator-offload.md` — Future GPU/device backend architecture.
- `design/layout-tiled/indexing-codegen.md` — Physical tiling indexing codegen and compile-time optimizations.
- `design/iai/md-reduce/` — Reduction execution strategy (`strategy.md`) and internal cache/fragment policies (`cache-budgets.md`).
- `design/iai/stencil/` — Stencil execution internals (`execution.md`) and API ergonomics/multi-step proposals (`api-proposal.md`).
- `design/iai/md-map/exploration.md` — Proposed mapping operations and open questions.
- `design/iai/tuning/engine.md` — Compile-time storage recommendations and proposed tuning engine.
- `benchmarks/reports/README.md` — Point-in-time empirical benchmark and assembly analyses.

Proposals and future-work sections describe intended designs, not implemented
public APIs; verify current behavior against `include/`, `tests/`, and `docs/src/`.

## Build and test

Requires a C++26 compiler (**GCC or Clang**), CMake >= 4.5, and Ninja.

Use the compiler-agnostic workflow presets in `CMakePresets.json` (selecting the compiler via `CXX`, a Spack environment, or a gitignored `CMakeUserPresets.json`):

```bash
cmake --list-presets=all

CXX=g++ cmake --workflow --preset std-debug
CXX=g++ cmake --workflow --preset std-release
CXX=clang++ cmake --workflow --preset kokkos-release
CXX=clang++ cmake --workflow --preset asan-ubsan
CXX=clang++ cmake --workflow --preset tsan
CXX=g++ cmake --workflow --preset bench-checks
```

Or configure manually:

```bash
cmake -G "Ninja Multi-Config" -B build \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DIAI_BUILD_TESTS=ON

cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure

cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

CTest discovers Catch2 cases. Filter by name with `ctest --test-dir build -C Debug -R iai-stencil`.
For a single layout section, run `./build/tests/layout_tiled/Debug/layout_tiled.tests.layouts '[layouts]' -c stride`.

Key CMake options:

- `IAI_ENABLE_KOKKOS_MDSPAN=ON|OFF` — Default `ON` (fetches Kokkos `mdspan`); set `OFF` to use the standard library's C++26 `<mdspan>` (with automatic `std::submdspan` detection).
- `IAI_BUILD_TESTS`, `IAI_BUILD_BENCHMARKS` — Toggle suites (all `OFF` by default).
- `IAI_ENABLE_OPENMP=ON|OFF` — Enable the OpenMP backend for Iai (default `OFF`).
- `IAI_BENCH_ENABLE_CHECKS`, `IAI_BENCH_ENABLE_BLAS` — Benchmark controls.
- `IAI_ENABLE_DEVICE_OFFLOAD` — Optional CUDA/HIP support (`OFF` by default).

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
- **Docs placement:** Put current public API documentation in `docs/src/`, durable architecture/model/RFC notes in `design/`, and empirical performance reports in `benchmarks/reports/`. Avoid committing ephemeral session plans or intermediate debug logs.
- **Optional tooling:** Standard `git` and the GitHub web UI are all that is required; colocated `jj` (Jujutsu) and the `gh` CLI can optionally be used when convenient for rebasing branches or managing PRs.
