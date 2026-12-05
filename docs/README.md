---
title: Iai
hide:
  - navigation
  - toc
---

<div class="iai-home" markdown="1">

<div class="iai-hero" markdown="1">

<div class="iai-hero-copy" markdown="1">

# Data locality and compute in one sweep

N-dimensional tiled storage and layout-aware execution for `std::mdspan`.

<div class="iai-hero-actions" markdown="1">

[Quick start](quick-start.md){ .md-button .md-button--primary }
[CMake integration](build.md){ .md-button }

</div>
</div>

<div class="iai-hero-logo">
  <img class="iai-logo-light" src="assets/iai-logo-light.svg" alt="Iai">
  <img class="iai-logo-dark" src="assets/iai-logo-dark.svg" alt="Iai">
</div>

</div>

<div class="iai-home-section" markdown="1">

## Two libraries, one view type

`std::mdspan` accepts a custom layout as a template argument. Use
`layout_tiled` to describe where elements live in memory, and add Iai when
you want its algorithms to use that layout to choose how they traverse the
operands. Both libraries are header-only and target C++26. The CMake package
`layout-tiled` exports both targets.

<div class="iai-home-grid" markdown="1">

<div class="iai-home-card" markdown="1">

### `layout_tiled`

Use it independently of Iai. Supply a tiled mapping to `std::mdspan` and
keep the same multidimensional indexing interface, with separate control over
tile order and element order within each tile.

**CMake target** `layout_tiled::layout_tiled`

[Tiled layout API](layout-tiled.md)

</div>

<div class="iai-home-card" markdown="1">

### `iai`

Build on those mappings with layout-aware projected reductions, stencils,
and storage recommendations for reductions. The algorithms work with
caller-owned `mdspan` views.

**CMake target** `iai::iai`

[Iai overview](model/iai.md)

</div>

</div>
</div>

<div class="iai-home-section" markdown="1">

## Explore the documentation

<div class="iai-home-grid iai-docs-links" markdown="1">

<div markdown="1">

### [Getting started](quick-start.md)

Build a tiled view, check compiler requirements, and link either library from CMake.

</div>

<div markdown="1">

### [Programming model](model/motivation.md)

See how physical storage, operand bindings, and traversal work together.

</div>

<div markdown="1">

### API reference

Look up layout mappings and slicing, projected reductions, stencils, and storage tuning.
[Layouts](layout-tiled.md) · [Reductions](md-reduce.md) · [Stencils](stencil.md) · [Tuning](tuning.md)

</div>

<div markdown="1">

### [RFCs](rfcs/README.md)

Read proposals for composable execution, offload, and future APIs.

</div>

<div markdown="1">

### [Tutorials and examples](tutorials.md)

Compare the four tiled layouts, multiply two matrices, and apply a five-point stencil.

</div>

<div markdown="1">

### Citing and license

Find the [citation](citing.md) for academic work and the [Apache 2.0 license](license.md)
for using and distributing the library.

</div>

</div>
</div>

<div class="iai-home-section iai-home-bottom" markdown="1">

<div markdown="1">

## Questions

File a bug or ask a question in the [issue tracker](https://github.com/dssgabriel/iai/issues).
For pull requests and local testing, see the [contributing guide](contributing.md).

</div>

<div markdown="1">

## About the name

Iai is pronounced **[ia̠i]**, as in Japanese [*iai* (居合)](https://en.wiktionary.org/wiki/%E3%81%84%E3%81%82%E3%81%84),
the practice of drawing a sword in one motion.

</div>

</div>

</div>
