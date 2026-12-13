#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

build=$1
config=$2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake --install "$build" --config "$config" --prefix "$work/install"
mv "$work/install" "$work/relocated"

if find "$work/relocated" -name '*.cmake' -print | grep .; then
  echo "Unexpected CMake package scripts in CPS installation" >&2
  exit 1
fi

for consumer in layouts tuning copy; do
  dir="$work/$consumer"
  cmake -S tests/package -B "$dir" -G Ninja \
    -DCMAKE_BUILD_TYPE="$config" -DCMAKE_PREFIX_PATH="$work/relocated" \
    -DEXPECT_KOKKOS="$3" -DCONSUMER="$consumer"
  cmake --build "$dir"
  ctest --test-dir "$dir" --output-on-failure
done

ninja -C "$work/layouts" -t deps CMakeFiles/layouts.dir/layouts.cpp.o > "$work/headers"
grep -q '/layout_tiled/layout_rtr.hpp' "$work/headers"
if grep '/include/iai/' "$work/headers"; then
  echo "Layout-only consumer included Iai headers" >&2
  exit 1
fi
