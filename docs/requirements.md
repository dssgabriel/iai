# Requirements

- A C++26 compiler (**GCC** or **Clang**, Linux or macOS)
- **CMake** ≥ 3.30
- **Ninja** (recommended; used by [`CMakePresets.json`](../CMakePresets.json))

By default, CMake fetches [Kokkos' reference `mdspan`](https://github.com/kokkos/mdspan). Set `-DIAI_ENABLE_KOKKOS_MDSPAN=OFF` to use the compiler's C++26 standard library `<mdspan>` (with automatic `std::submdspan` detection).
