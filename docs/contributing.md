# Contributing

Contributions are welcome via [pull requests](https://github.com/dssgabriel/iai/pulls), and bug reports or proposals via the [issue tracker](https://github.com/dssgabriel/iai/issues).

- Follow [Conventional Commits](https://www.conventionalcommits.org/) and include a DCO `Signed-off-by:` trailer (`git commit -s`).
- Run `pre-commit run --all-files` before opening a PR (checks whitespace, EOF newlines, `clang-format`, and `gersemi`).
- Verify changes with both GCC and Clang in Debug and Release modes.

## Building, testing, and benchmarking

Use the compiler-agnostic workflow presets in [CMakePresets.json](../CMakePresets.json) (compiler is selected via `CXX`, a Spack environment, or a gitignored `CMakeUserPresets.json`):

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

## Documentation

From the repository root, use `uv` to install the site dependencies in a local
environment and build the site.

```bash
uv venv --python 3.13
uv pip sync docs/requirements.txt
uv run --no-project python scripts/stage-docs.py
uv run --no-project zensical build --clean --strict
```

The generated site is in `build/site/`. Run
`uv run --no-project zensical serve` to preview it locally. Restage
after changing Markdown in `docs/` or the published design notes in `design/iai/`.

Runnable examples live in [`doc_examples.test.cpp`](../tests/layout_tiled/doc_examples.test.cpp).
Use named snippet regions to include tested source in the site. Run the examples
from an existing test build with `ctest --test-dir build -C Debug -R DocExamples`.
