---
title: Iai
hide:
  - navigation
  - toc
---

<div class="iai-home" markdown="1">

<div class="iai-hero" markdown="1">

<div class="iai-hero-copy" markdown="1">

# Execution follows form.

Tiled storage and layout-aware execution for `std::mdspan`.

<div class="iai-hero-actions" markdown="1">

[Quick start](getting-started/quick-start.md){ .md-button .md-button--primary }
[API Reference](api/index.md){ .md-button }

</div>
</div>

<div class="iai-hero-logo">
  <img class="iai-logo-light" src="assets/iai-logo-light.svg" alt="Iai">
  <img class="iai-logo-dark" src="assets/iai-logo-dark.svg" alt="Iai">
</div>

</div>

<div class="iai-home-section" markdown="1">

<div class="iai-home-grid" markdown="1">

<div class="iai-home-card" markdown="1">

## `layout_tiled`

Rank-generic physical tiled mappings and `std::submdspan` slicing for `std::mdspan`, usable standalone or as the storage foundation of Iai.

[Physical tiled storage](model/tiled-layouts.md) · [API reference](api/layout-tiled.md)

</div>

<div class="iai-home-card" markdown="1">

## `iai`

Declarative, locality- and layout-aware multidimensional execution (`md_map`, `md_copy`, `md_reduce`, `stencil`) over caller-owned `std::mdspan` views.

[Declarative execution](model/iai.md) · [API reference](api/index.md#iai)

</div>

</div>
</div>

<div class="iai-home-section" markdown="1">

## Explore the documentation

<div class="iai-home-grid iai-docs-links" markdown="1">

<div markdown="1">

### [Getting started](getting-started/quick-start.md)

Build a tiled view, check compiler requirements, and link either library from CMake.

</div>

<div markdown="1">

### [Programming model](model/motivation.md)

Understand why physical tiling and locality-aware execution form a co-dependent pair, and how `layout_tiled` and `iai` fit together.

</div>

<div markdown="1">

### [API reference](api/index.md)

Look up tiled layout mappings and slicing, pointwise mapping, layout-aware copy, projected reductions, stencils, and storage tuning.

</div>

<div markdown="1">

### [Tutorials](tutorials/index.md)

Walk through tiled layouts and slicing, packing and pointwise mapping, matrix products with tuning, and stencils with OpenMP.

</div>

<div markdown="1">

### [RFCs](rfcs/README.md)

Read proposals for composable execution, offload, and future APIs.

</div>

<div markdown="1">

### Citing and license

Find the [citation](project/citing.md) for academic work and the [Apache 2.0 license](project/license.md) for using and distributing the library.

</div>

</div>
</div>

<div class="iai-home-section iai-home-bottom" markdown="1">

<div markdown="1">

## Questions

File a bug or ask a question in the [issue tracker](https://github.com/dssgabriel/iai/issues).
For pull requests and local testing, see the [contributing guide](project/contributing.md).

</div>

<div markdown="1">

## About the name

Iai is pronounced **[ia̠i]**, as in Japanese [*iai* (居合)](https://en.wiktionary.org/wiki/%E3%81%84%E3%81%82%E3%81%84), the art of quickly drawing a sword in a single motion.

</div>

</div>

</div>
