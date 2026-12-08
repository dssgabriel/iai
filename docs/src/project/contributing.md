# Contributing

Contributions are welcome via [pull requests](https://github.com/dssgabriel/iai/pulls), and bug reports or proposals via the [issue tracker](https://github.com/dssgabriel/iai/issues).

- Follow [Conventional Commits](https://www.conventionalcommits.org/) and include a DCO `Signed-off-by:` trailer (`git commit -s`).
- Run `pre-commit run --all-files` before opening a PR (checks whitespace, EOF newlines, `clang-format`, and `gersemi`).
- Verify changes with both GCC and Clang in Debug and Release modes.

## Building, testing, and benchmarking

Use the compiler-agnostic workflow presets in [CMakePresets.json](../../../CMakePresets.json) (compiler is selected via `CXX`, a Spack environment, or a gitignored `CMakeUserPresets.json`):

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

# Benchmarks (gemm, gemv, tensor_contraction, stencil_2d, stencil_3d, md_copy, md_map)
CXX=g++ cmake --workflow --preset bench
./build/bench/benchmarks/Release/layout_tiled.benchmarks.<BENCHMARK>

# Benchmark correctness checks
CXX=g++ cmake --workflow --preset bench-checks
```

## Documentation

From the repository root, use `uv` to install the site dependencies in a local environment and build the site.

```bash
uv venv --python 3.13
uv pip sync docs/src/requirements.txt
uv run --no-project python docs/scripts/stage-docs.py
uv run --no-project zensical build -f docs/zensical.toml --clean --strict
```

The generated site is in `docs/build/site/`.
For a live preview, run the staging watcher in one terminal and Zensical in another, both from the repository root.

```bash
# Terminal 1
uv run --no-project python docs/scripts/stage-docs.py --watch

# Terminal 2
uv run --no-project zensical serve -f docs/zensical.toml
```

Edits to `docs/src/` and the published design notes in `design/iai/` are staged automatically.
Zensical then rebuilds the preview and refreshes the browser tab.

Runnable examples live in [`doc_examples.test.cpp`](../../../tests/layout_tiled/doc_examples.test.cpp).
Use named snippet regions to include tested source in the site.
Run the examples from an existing test build with `ctest --test-dir build -C Debug -R DocExamples`.
