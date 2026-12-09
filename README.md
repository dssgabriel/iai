<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/iai-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/iai-logo-light.svg">
    <img alt="Iai logo" src="docs/src/assets/iai-logo-light.svg" width="220">
  </picture>
</p>

<h1 align="center">Iai</h1>

<p align="center">
  <a href="https://dssgabriel.github.io/iai/"><img src="https://img.shields.io/badge/docs-online-ff4f00" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/dssgabriel/iai" alt="License"></a>
  <a href="https://doi.org/10.5281/zenodo.24990047"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24990047.svg" alt="DOI"></a>
</p>

Conventional multidimensional storage does not provide sufficient spatial locality, and optimization techniques such as loop blocking—which improve temporal locality and arithmetic intensity—offer only a partial answer to efficient data movement. Addressing data movement completely requires combining both under a single umbrella: physical tiled storage and a declarative, locality-aware computational model that derives how to best use it.

**Iai** is a header-only C++26 library built on `std::mdspan` that unifies both halves into two composable components:

* **`layout_tiled`** — Rank-generic physical tiled layouts (`layout_rtr`, `layout_rtl`, `layout_ltr`, `layout_ltl`) and `std::submdspan` slicing (`layout_tiled_strided`) that bring multidimensional spatial locality directly into `std::mdspan`, usable standalone alongside standard layouts.
* **`iai`** — A declarative, locality-aware execution layer over caller-owned `std::mdspan` views (`md_map`, `md_copy`, `md_reduce`, `stencil`, and experimental compile-time storage tuning) that expresses computations over named axes and derives execution directly from each operand's layout.

## At a glance

A 2D five-point Jacobi step over caller-owned, physically tiled `std::mdspan` views—with no explicit loops, manual blocking, or tile-boundary indexing:

```cpp
#include <iai/stencil.hpp>
#include <layout_tiled/layout_rtr.hpp>

enum Axis : std::size_t { I, J };

using Grid = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<16, 16>>;

void relax(Grid next, Grid curr) {
  iai::stencil(
    iai::out<I, J>(next),
    iai::in<I, J>(curr),
    iai::cross<2, 1>,
    [](double& out, auto neighbors) {
      auto [north, west, center, east, south] = neighbors;
      out = 0.5 * center + 0.125 * (north + west + east + south);
    }
  );
}
```

The same declarative model extends to pointwise operations (`iai::md_map`), layout conversions (`iai::md_copy`), and projected multidimensional reductions (`iai::md_reduce`).

## Documentation

Full documentation is available at [dssgabriel.github.io/iai](https://dssgabriel.github.io/iai/):

* [Quick start](https://dssgabriel.github.io/iai/getting-started/quick-start/) and [Build & integration](https://dssgabriel.github.io/iai/getting-started/build/) — compiler requirements, CMake targets, and first steps.
* [Programming model](https://dssgabriel.github.io/iai/model/motivation/) — motivation and co-design of [physical tiled storage](https://dssgabriel.github.io/iai/model/tiled-layouts/) and [declarative execution](https://dssgabriel.github.io/iai/model/iai/).
* [API reference](https://dssgabriel.github.io/iai/api/) — tiled layouts, `std::submdspan` slicing, operand bindings, operations, and storage tuning.
* [Tutorials](https://dssgabriel.github.io/iai/tutorials/) — end-to-end walkthroughs of tiled layouts, copying, mapping, reductions, and stencils.

## Citation

If you use Iai or its tiled `std::mdspan` layouts in academic work, please cite our COMPAS 2025 paper (also available via GitHub's *Cite this repository* button via [CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{dossantos:hal-05477545,
  title       = {{Generic tiled layouts for high-performance multidimensional data structures}},
  author      = {Dos Santos, Gabriel and Chevalier, C{\'e}dric and Taboada, Hugo and P{\'e}rache, Marc},
  booktitle   = {{COMPAS 2025 - Conf{\'e}rence francophone d'informatique en Parall{\'e}lisme, Architecture et Syst{\`e}me}},
  address     = {Bordeaux, France},
  year        = {2025},
  month       = jun,
  url         = {https://hal.science/hal-05477545},
  hal_id      = {hal-05477545}
}
```

## License

Copyright (C) 2024–2026 CEA

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE) or https://www.apache.org/licenses/LICENSE-2.0).

The [SPDX](https://spdx.dev) license identifier for this project is `Apache-2.0`.
