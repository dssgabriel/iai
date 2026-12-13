#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

build=$1
config=$2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake --install "$build" --config "$config" --prefix "$work/install"
mv "$work/install" "$work/relocated"

# Keep each discovery path isolated, including the transitive mdspan lookup.
libdir=$(dirname "$work/relocated"/lib*/cps)
mv "$libdir/cmake" "$work/cmake"
for cps in ON OFF; do
  if [[ $cps == OFF ]]; then
    mv "$libdir/cps" "$work/cps"
    mv "$work/cmake" "$libdir/cmake"
  fi
  for consumer in layouts tuning copy; do
    dir="$work/$cps/$consumer"
    cmake -S tests/package -B "$dir" -G Ninja \
      -DCMAKE_BUILD_TYPE="$config" -DCMAKE_PREFIX_PATH="$work/relocated" \
      -DEXPECT_KOKKOS="$3" -DUSE_CPS="$cps" -DCONSUMER="$consumer"
    cmake --build "$dir"
    ctest --test-dir "$dir" --output-on-failure
  done

  ninja -C "$work/$cps/layouts" -t deps CMakeFiles/layouts.dir/layouts.cpp.o > "$work/headers"
  grep -q '/layout_tiled/layout_rtr.hpp' "$work/headers"
  if grep '/include/iai/' "$work/headers"; then
    echo "Layout-only consumer included Iai headers" >&2
    exit 1
  fi
done
