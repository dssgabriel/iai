<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/iai-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/iai-logo-light.svg">
    <img alt="Iai logo" src="docs/src/assets/iai-logo-light.svg" width="220">
  </picture>
</p>

<h1 align="center">Iai</h1>

Iai is a header-only C++26 library for physical tiled `std::mdspan` layouts
(`layout_tiled`) and layout-aware reductions and stencils (`iai`).

[Documentation website](https://dssgabriel.github.io/iai/) ·
[Documentation sources](docs/src/README.md)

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
