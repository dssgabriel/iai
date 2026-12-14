// SPDX-License-Identifier: Apache-2.0
// This fragment needs the scalar reference executor and its enclosing
// namespace. Route direct includes through the owning header.
#ifndef INCLUDED_IAI_DETAIL_STENCIL
#include "stencil.hpp"
#elif !defined(INCLUDED_IAI_DETAIL_STENCIL_MICROTILE)
#define INCLUDED_IAI_DETAIL_STENCIL_MICROTILE

template <class Output, class Input, class Points>
consteval auto stencil_microtile_eligible() -> bool {
  if constexpr (!Points::is_static
                || !recognized_layout_tiled_mdspan<Input> || !recognized_layout_tiled_mdspan<Output>) {
    return false;
  } else {
    constexpr auto shape = layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
    constexpr Points points{};
    for (std::size_t p = 0; p < Points::size; ++p) {
      for (std::size_t d = 0; d < Points::rank; ++d) {
        if (stencil_magnitude(points[p][d])
            > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) - 32) {
          return false;
        }
      }
    }
    std::size_t lanes = 1;
    for (auto n : shape) {
      lanes *= n;
    }
    return !std::is_volatile_v<typename Input::element_type> && !std::is_volatile_v<typename Output::element_type>
           && std::same_as<typename Output::mapping_type, typename Input::mapping_type>
           && std::is_arithmetic_v<typename Input::value_type> && std::is_arithmetic_v<typename Output::value_type>
           && std::same_as<typename Input::accessor_type, std::default_accessor<typename Input::element_type>>
           && std::same_as<typename Output::accessor_type, std::default_accessor<typename Output::element_type>>
           && lanes > 1 && lanes <= 32 && Points::size <= 128 && lanes * Points::size <= 4096;
  }
}

template <class Input, class Points>
struct stencil_microtile_plan {
  static constexpr auto shape        = layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  static constexpr std::size_t lanes = [] -> auto {
    std::size_t n = 1;
    for (auto x : shape) {
      n *= x;
    }
    return n;
  }();
  static constexpr std::size_t capacity = 128;
  using delta_type                      = std::array<std::ptrdiff_t, Points::rank>;
  std::array<delta_type, capacity> sources{}; // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::array<std::size_t, lanes>, Points::size>
    group{},           // NOLINT(misc-non-private-member-variables-in-classes)
    lane{};            // NOLINT(misc-non-private-member-variables-in-classes)
  std::size_t count{}; // NOLINT(misc-non-private-member-variables-in-classes)
  bool valid = true;   // NOLINT(misc-non-private-member-variables-in-classes)
  static constexpr auto local(std::size_t i) {
    std::array<std::size_t, Points::rank> coordinate{};
    for (std::size_t p = 0; p < Points::rank; ++p) {
      auto d        = stencil_inner_left<Input>() ? p : Points::rank - 1 - p;
      coordinate[d] = i % shape[d];
      i /= shape[d];
    }
    return coordinate;
  }
  consteval stencil_microtile_plan() {
    constexpr auto& recipe = static_stencil_native_plan<Input, Points>;
    // Zero denotes an unused slot. Keep the source order independent of the hash table.
    std::array<std::size_t, 2 * capacity> source_indices{};
    for (std::size_t p = 0; p < Points::size; ++p) {
      for (std::size_t l = 0; l < lanes; ++l) {
        auto c     = local(l);
        auto delta = recipe.base_tiles[p];
        for (std::size_t d = 0; d < Points::rank; ++d) {
          const auto residue  = recipe.residues[p][d];
          const bool crossing = residue != 0 && c[d] >= shape[d] - residue;
          delta[d] += crossing;
          c[d] = crossing ? c[d] - (shape[d] - residue) : c[d] + residue;
        }
        std::size_t hash = 0;
        for (auto component : delta) {
          hash = hash * 31 + static_cast<std::size_t>(component);
        }
        auto slot = hash % source_indices.size();
        while (source_indices[slot] != 0 && sources[source_indices[slot] - 1] != delta) {
          slot = (slot + 1) % source_indices.size();
        }
        if (source_indices[slot] == 0) {
          if (count == capacity) {
            valid = false;
            return;
          }
          if ((count + 1) * lanes > 512) {
            valid = false;
            return;
          }
          sources[count++]     = delta;
          source_indices[slot] = count;
        }
        group[p][l]        = source_indices[slot] - 1;
        std::size_t stride = 1;
        for (std::size_t k = 0; k < Points::rank; ++k) {
          auto d = stencil_inner_left<Input>() ? k : Points::rank - 1 - k;
          lane[p][l] += c[d] * stride;
          stride *= shape[d];
        }
      }
    }
  }
};

template <class Input, class Points>
inline constexpr stencil_microtile_plan<Input, Points> static_stencil_microtile_plan{};

template <std::size_t Lane, class Input, class Points, class Cache, std::size_t... P>
IAI_ALWAYS_INLINE auto stencil_microtile_neighbors(const Cache& cache, std::index_sequence<P...>) {
  constexpr auto& plan = static_stencil_microtile_plan<Input, Points>;
  return std::array<typename Input::value_type, Points::size>{cache[plan.group[P][Lane]][plan.lane[P][Lane]]...};
}

// All admitted lanes have valid taps and every physical source tile is complete.
// Adjust integer offsets before forming a pointer; no pointer is biased outside
// the allocation. Group and dimension recipes are constants at each load site.
template <std::size_t Group, class Input, class Points, class Cache, std::size_t... D>
IAI_ALWAYS_INLINE void stencil_microtile_load_group(
  typename Input::element_type* source,
  std::size_t base,
  const std::array<std::size_t, Points::rank>& strides,
  Cache& cache,
  std::index_sequence<D...>
) {
  auto origin = base;
  (
    [&] -> auto {
      constexpr auto& plan = static_stencil_microtile_plan<Input, Points>;
      constexpr auto delta = plan.sources[Group][D];
      constexpr auto axis  = stencil_outer_left<Input>() ? 0 : Points::rank - 1;
      // The smallest outer stride of a packed native tile is its lane count.
      // Recover that mapping fact here rather than passing it through runtime
      // metadata; remaining outer strides still depend on global extents.
      const auto stride = D == axis ? plan.lanes : strides[D];
      if constexpr (delta < 0) {
        origin -= stencil_magnitude(delta) * stride;
      } else if constexpr (delta > 0) {
        origin += static_cast<std::size_t>(delta) * stride;
      }
    }(),
    ...
  );
  // Copy object representations: sparse footprints may leave unused source
  // lanes indeterminate. Only requested cache lanes are interpreted as values.
  std::memcpy(
    cache[Group].data(),
    source + origin,
    static_stencil_microtile_plan<Input, Points>.lanes * sizeof(typename Input::value_type)
  );
}

template <class Input, class Points, class Cache, std::size_t... G>
IAI_ALWAYS_INLINE void stencil_microtile_load_cache(
  typename Input::element_type* source,
  std::size_t base,
  const std::array<std::size_t, Points::rank>& strides,
  Cache& cache,
  std::index_sequence<G...>
) {
  (stencil_microtile_load_group<G, Input, Points>(
     source,
     base,
     strides,
     cache,
     std::make_index_sequence<Points::rank>{}
   ),
   ...);
}

// Offline controls use physical microtile counts, never logical elements.
template <std::size_t Rank>
struct stencil_microtile_policy {
  static constexpr bool enabled = false;
  static constexpr int mode     = 0; // automatic, explicit streaming, explicit shape
  static constexpr std::array<std::size_t, Rank> shape{};
  static constexpr std::size_t budget = stencil_default_cache_budget;
};

// Optional controls preserve old mode/shape/budget specializations.
// Scheduling: assignment 0=weighted-static, 1=static, 2=dynamic.
// chunk_by groups cache blocks; the legacy grain member remains supported.
// Line helper inlining: kernel 1=outlined, 0=inlined.
template <class Policy>
struct stencil_microtile_controls {
  static constexpr bool enabled = [] -> auto {
    if constexpr (requires { Policy::enabled; }) {
      return Policy::enabled;
    } else {
      return false;
    }
  }();
  static constexpr int assignment = [] -> auto {
    if constexpr (requires { Policy::assignment; }) {
      return Policy::assignment;
    } else {
      return 0;
    }
  }();
  static constexpr int kernel = [] -> auto {
    if constexpr (requires { Policy::kernel; }) {
      return Policy::kernel;
    } else {
      return 1;
    }
  }();
  static constexpr std::size_t grain = [] -> auto {
    if constexpr (requires { Policy::chunk_by; }) {
      return std::size_t(Policy::chunk_by);
    } else if constexpr (requires { Policy::grain; }) {
      return std::size_t(Policy::grain);
    } else {
      return std::size_t{1};
    }
  }();
  static_assert((assignment >= 0 && assignment <= 2) && kernel >= 0 && kernel <= 1 && grain > 0);
};

struct stencil_microtile_range {
  std::size_t begin = 0, end = 0;
};

template <std::size_t Rank>
struct stencil_microtile_work_plan {
  std::array<std::size_t, Rank> shape{}, logical_shape{}, counts{}, tile_shape{}, strides{};
  stencil_box<Rank> active{}, interior{};
  std::size_t work_count = 0, footprint_bytes = 0, cache_bytes = 0, useful_work = 0;
  std::size_t grain = 1;
  bool left         = false;
  int mode = 0, assignment = 0, kernel = 0;
};

template <std::size_t Rank>
auto stencil_microtile_block(const stencil_microtile_work_plan<Rank>& work, std::size_t index) {
  stencil_box<Rank> block;
  for (std::size_t p = 0; p < Rank; ++p) {
    auto d      = work.left ? p : Rank - 1 - p;
    auto offset = (index % work.counts[d]) * work.shape[d];
    index /= work.counts[d];
    block.begin[d] = work.active.begin[d] + offset;
    block.end[d]   = block.begin[d] + std::min(work.shape[d], work.active.end[d] - block.begin[d]);
  }
  return block;
}

// Useful outputs before a storage-order block ID. Lexicographic products sum
// whole lower-dimensional slabs without enumerating blocks or storing prefixes.
template <std::size_t Rank>
auto stencil_microtile_prefix(const stencil_microtile_work_plan<Rank>& work, std::size_t index) -> std::size_t {
  if (!index || !work.work_count) {
    return 0;
  }
  if (index >= work.work_count) {
    return work.useful_work;
  }
  std::array<std::size_t, Rank> digit{};
  for (std::size_t p = 0; p < Rank; ++p) {
    auto d   = work.left ? p : Rank - 1 - p;
    digit[d] = index % work.counts[d];
    index /= work.counts[d];
  }
  std::size_t prefix = 0, slower = 1;
  for (std::size_t p = Rank; p-- > 0;) {
    auto d      = work.left ? p : Rank - 1 - p;
    auto origin = stencil_saturated_multiply(work.active.begin[d], work.tile_shape[d]);
    auto edge   = stencil_saturated_add(origin, stencil_saturated_multiply(digit[d], work.logical_shape[d]));
    auto before = std::min(edge, work.interior.end[d]) - std::min(edge, work.interior.begin[d]);
    auto term   = stencil_saturated_multiply(slower, before);
    for (std::size_t q = 0; q < p; ++q) {
      auto fast = work.left ? q : Rank - 1 - q;
      term      = stencil_saturated_multiply(term, work.interior.end[fast] - work.interior.begin[fast]);
    }
    prefix     = stencil_saturated_add(prefix, term);
    auto end   = std::min(stencil_saturated_add(edge, work.logical_shape[d]), work.interior.end[d]);
    auto begin = std::max(edge, work.interior.begin[d]);
    slower     = stencil_saturated_multiply(slower, end > begin ? end - begin : 0);
  }
  return prefix;
}

inline auto stencil_microtile_target(std::size_t total, std::size_t worker, std::size_t workers) -> std::size_t {
  // worker <= workers; both products are bounded by total.
  return (total / workers) * worker + std::min(worker, total % workers);
}

inline auto stencil_microtile_sample_worker(std::size_t workers, std::size_t sample, std::size_t samples)
  -> std::size_t {
  if (samples <= 1) {
    return 0;
  }
  return (workers - 1) / (samples - 1) * sample + ((workers - 1) % (samples - 1)) * sample / (samples - 1);
}

// Weighted contiguous ownership overshoots an ideal useful-work target by at
// most one ownership group's useful volume. This is a bound, not a prediction.
// Equal block weights and complete groups give an exact maximum useful load.
template <std::size_t Rank>
auto stencil_microtile_weighted_useful_bound(const stencil_microtile_work_plan<Rank>& work, std::size_t workers)
  -> std::size_t {
  workers = std::max(workers, std::size_t{1});
  if (workers == 1 || !work.work_count || work.useful_work == std::numeric_limits<std::size_t>::max()) {
    return work.useful_work;
  }
  std::size_t maximum_block = 1;
  bool uniform              = work.work_count % work.grain == 0;
  for (std::size_t d = 0; d < Rank; ++d) {
    auto length   = work.interior.end[d] - work.interior.begin[d];
    maximum_block = stencil_saturated_multiply(maximum_block, std::min(length, work.logical_shape[d]));
    uniform = uniform && work.interior.begin[d] == stencil_saturated_multiply(work.active.begin[d], work.tile_shape[d])
              && length % work.logical_shape[d] == 0;
  }
  auto groups = work.work_count / work.grain + (work.work_count % work.grain != 0);
  if (uniform) {
    auto maximum_groups = groups / workers + (groups % workers != 0);
    return std::min(
      work.useful_work,
      stencil_saturated_multiply(stencil_saturated_multiply(maximum_groups, work.grain), maximum_block)
    );
  }
  auto average       = work.useful_work / workers + (work.useful_work % workers != 0);
  auto maximum_group = stencil_saturated_multiply(maximum_block, std::min(work.grain, work.work_count));
  return std::min(work.useful_work, stencil_saturated_add(average, maximum_group));
}

template <std::size_t Rank>
auto stencil_microtile_ownership(
  const stencil_microtile_work_plan<Rank>& work,
  std::size_t worker,
  std::size_t workers
) {
  workers       = std::max(workers, std::size_t{1});
  worker        = std::min(worker, workers);
  auto groups   = work.work_count / work.grain + (work.work_count % work.grain != 0);
  auto boundary = [&](std::size_t w) -> auto {
    if (w == workers) {
      return work.work_count;
    }
    if (work.assignment != 0 || work.useful_work == std::numeric_limits<std::size_t>::max()) {
      return std::min(
        work.work_count,
        stencil_saturated_multiply(stencil_microtile_target(groups, w, workers), work.grain)
      );
    }
    auto target    = stencil_microtile_target(work.useful_work, w, workers);
    std::size_t lo = 0, hi = groups;
    while (lo < hi) {
      auto mid = lo + (hi - lo) / 2;
      auto id  = std::min(work.work_count, stencil_saturated_multiply(mid, work.grain));
      if (stencil_microtile_prefix(work, id) < target) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return std::min(work.work_count, stencil_saturated_multiply(lo, work.grain));
  };
  return stencil_microtile_range{boundary(worker), boundary(std::min(worker + (worker < workers), workers))};
}

template <class Output, class Input, class Points>
auto inspect_stencil_microtile_work_plan(
  const Output&,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  std::size_t workers,
  std::size_t budget = 0
) {
  constexpr auto rank = Points::rank;
  using policy        = stencil_microtile_policy<rank>;
  using leaf          = stencil_microtile_plan<Input, Points>;
  using controls      = stencil_microtile_controls<policy>;
  static_assert(policy::mode >= 0 && policy::mode <= 2);
  static_assert(
    policy::mode != 2 || [] -> auto {
      for (auto n : policy::shape) {
        if (!n) {
          return false;
        }
      }
      return true;
    }(),
    "fixed macroblock shape must contain positive physical microtile counts"
  );
  stencil_microtile_work_plan<rank> result;
  result.left       = stencil_outer_left<Input>();
  result.mode       = policy::mode;
  result.assignment = controls::assignment;
  result.kernel     = controls::kernel;
  result.grain      = controls::grain;
  result.interior   = interior;
  result.tile_shape = leaf::shape;
  result.strides    = stencil_outer_strides(input);
  workers           = std::max(workers, std::size_t{1});
  static constexpr leaf recipe{};
  result.cache_bytes = stencil_saturated_multiply(recipe.count, leaf::lanes * sizeof(typename Input::value_type));
  std::array<std::size_t, rank> extent{};
  for (std::size_t d = 0; d < rank; ++d) {
    if (interior.begin[d] >= interior.end[d]) {
      return result;
    }
  }
  result.useful_work = 1;
  for (std::size_t d = 0; d < rank; ++d) {
    result.useful_work = stencil_saturated_multiply(result.useful_work, interior.end[d] - interior.begin[d]);
  }
  auto halo = stencil_halo_shape(points);
  for (std::size_t d = 0; d < rank; ++d) {
    result.active.begin[d] = interior.begin[d] / leaf::shape[d];
    result.active.end[d]   = (interior.end[d] - 1) / leaf::shape[d] + 1;
    extent[d]              = result.active.end[d] - result.active.begin[d];
    auto round             = [&](std::size_t n) -> auto {
      auto tiles = n / leaf::shape[d] + (n % leaf::shape[d] != 0);
      return stencil_saturated_multiply(tiles, leaf::shape[d]);
    };
    halo.lower[d] = round(halo.lower[d]);
    halo.upper[d] = round(halo.upper[d]);
  }
  auto count = [&](const auto& shape) -> auto {
    std::size_t n = 1;
    for (std::size_t d = 0; d < rank; ++d) {
      n = stencil_saturated_multiply(n, (extent[d] - 1) / shape[d] + 1);
    }
    return n;
  };
  auto bytes = [&](const auto& shape) -> auto {
    std::array<std::size_t, rank> logical{};
    for (std::size_t d = 0; d < rank; ++d) {
      logical[d] = stencil_saturated_multiply(std::min(shape[d], extent[d]), leaf::shape[d]);
    }
    return stencil_saturated_add(stencil_partition_bytes<Output, Input>(logical, halo), result.cache_bytes);
  };
  // Physical coverage and row multiplicity do not depend on cache shape.
  std::array<std::size_t, rank> logical{};
  std::size_t volume = 1, row_factor = 1;
  const auto fast = result.left ? 0 : rank - 1;
  for (std::size_t d = 0; d < rank; ++d) {
    logical[d] = stencil_saturated_multiply(extent[d], leaf::shape[d]);
    volume     = stencil_saturated_multiply(volume, logical[d]);
    if (d != fast) {
      row_factor = stencil_saturated_multiply(row_factor, extent[d]);
    }
  }
  // Total traffic/setup plus an analytical maximum-worker useful-work bound.
  auto probe = result;
  auto score = [&](const auto& shape) -> auto {
    auto blocks = count(shape);
    std::array<std::size_t, rank> cuts{};
    for (std::size_t d = 0; d < rank; ++d) {
      cuts[d]                = (extent[d] - 1) / shape[d] + 1;
      probe.counts[d]        = cuts[d];
      probe.logical_shape[d] = stencil_saturated_multiply(shape[d], leaf::shape[d]);
    }
    probe.shape        = shape;
    probe.work_count   = blocks;
    auto source_volume = volume;
    if (halo.axial) {
      for (std::size_t d = 0; d < rank; ++d) {
        auto strip = stencil_saturated_multiply(cuts[d], stencil_saturated_add(halo.lower[d], halo.upper[d]));
        for (std::size_t other = 0; other < rank; ++other) {
          if (other != d) {
            strip = stencil_saturated_multiply(strip, logical[other]);
          }
        }
        source_volume = stencil_saturated_add(source_volume, strip);
      }
    } else {
      source_volume = 1;
      for (std::size_t d = 0; d < rank; ++d) {
        source_volume = stencil_saturated_multiply(
          source_volume,
          stencil_saturated_add(
            logical[d],
            stencil_saturated_multiply(cuts[d], stencil_saturated_add(halo.lower[d], halo.upper[d]))
          )
        );
      }
    }
    auto value = stencil_saturated_add(
      stencil_saturated_multiply(result.useful_work, sizeof(typename Output::value_type)),
      stencil_saturated_multiply(source_volume, sizeof(typename Input::value_type))
    );
    value               = stencil_saturated_add(value, stencil_saturated_multiply(result.cache_bytes, blocks));
    auto rows           = stencil_saturated_multiply(cuts[fast], row_factor);
    value               = stencil_saturated_add(value, stencil_saturated_multiply(rows, 128));
    std::size_t maximum = 0;
    if constexpr (controls::assignment == 0) {
      maximum = stencil_microtile_weighted_useful_bound(probe, workers);
    } else {
      // Sample equal-count static ranges directly. Dynamic execution uses
      // this only as a surrogate for its demand-driven worker distribution.
      auto groups  = blocks / result.grain + (blocks % result.grain != 0);
      auto samples = std::min(workers, std::size_t{8});
      for (std::size_t sample = 0; sample < samples; ++sample) {
        auto worker = stencil_microtile_sample_worker(workers, sample, samples);
        auto begin  = std::min(
          blocks,
          stencil_saturated_multiply(stencil_microtile_target(groups, worker, workers), result.grain)
        );
        auto end = std::min(
          blocks,
          stencil_saturated_multiply(stencil_microtile_target(groups, worker + 1, workers), result.grain)
        );
        maximum = std::max(maximum, stencil_microtile_prefix(probe, end) - stencil_microtile_prefix(probe, begin));
      }
    }
    value = stencil_saturated_add(
      value,
      stencil_saturated_multiply(maximum, stencil_saturated_multiply(sizeof(typename Input::value_type), workers))
    );
    return value;
  };
  std::array<std::size_t, rank> row{};
  row.fill(1);
  row[fast]    = extent[fast];
  result.shape = row;
  if constexpr (policy::mode == 2) {
    result.shape = policy::shape;
  }
  if constexpr (policy::mode == 0) {
    if (budget == 0) {
      budget = stencil_host_cache_budget(workers, policy::budget);
    }
    if (bytes(row) > budget) {
      result.shape.fill(1);
    }
    auto best = score(result.shape);
    // Streaming and each axis-biased balanced seed share a bounded growth search.
    // Retain the old power-of-two family beside aspect-ratio growth.
    for (int family : {0, 1}) {
      for (std::size_t seed = 0; seed <= rank; ++seed) {
        std::array<std::size_t, rank> candidate{};
        candidate.fill(1);
        if (seed == rank) {
          candidate[fast] = std::min(extent[fast], std::size_t{8});
        }
        auto candidate_cost = score(candidate);
        for (std::size_t step = 0; step < (family == 0 ? 64 : 32) * rank; ++step) {
          auto next       = candidate;
          auto next_score = std::numeric_limits<std::size_t>::max();
          bool found      = false;
          for (std::size_t p = 0; p < rank; ++p) {
            auto d = (p + seed + step) % rank;
            if (candidate[d] == extent[d]) {
              continue;
            }
            auto trial = candidate;
            trial[d]   = std::min(
              extent[d],
              stencil_saturated_add(trial[d], family == 0 ? trial[d] : std::max(std::size_t{1}, trial[d] / 2))
            );
            if (bytes(trial) > budget) {
              continue;
            }
            auto cost = score(trial);
            if (!found || cost < next_score) {
              next       = trial;
              next_score = cost;
              found      = true;
            }
            if (seed < rank) {
              break; // cyclic balanced growth, with axis-biased seeds
            }
          }
          if (bytes(candidate) <= budget && candidate_cost < best) {
            result.shape = candidate;
            best         = candidate_cost;
          }
          if (!found) {
            break;
          }
          candidate      = next;
          candidate_cost = next_score;
        }
      }
    }
  }
  if constexpr (policy::mode == 0) {
    // Small local refinement includes non-geometric aspect ratios and edges.
    auto best = score(result.shape);
    for (std::size_t pass = 0; pass < 2; ++pass) {
      for (std::size_t d = 0; d < rank; ++d) {
        for (int direction : {-1, 1}) {
          auto trial = result.shape;
          auto delta = std::max(std::size_t{1}, trial[d] / 4);
          trial[d]   = direction < 0 ? trial[d] - std::min(delta, trial[d] - 1)
                                     : std::min(extent[d], stencil_saturated_add(trial[d], delta));
          auto cost  = score(trial);
          if (bytes(trial) <= budget && cost < best) {
            result.shape = trial;
            best         = cost;
          }
        }
      }
    }
  }
  result.work_count      = count(result.shape);
  result.footprint_bytes = bytes(result.shape);
  for (std::size_t d = 0; d < rank; ++d) {
    result.counts[d]        = (extent[d] - 1) / result.shape[d] + 1;
    result.logical_shape[d] = stencil_saturated_multiply(result.shape[d], leaf::shape[d]);
  }
  return result;
}

template <class Output, class Input, class Points, class Cache, class Updater, std::size_t... L>
IAI_ALWAYS_INLINE void stencil_microtile_update_fragment(
  typename Output::element_type* destination,
  std::size_t base,
  const Cache& cache,
  Updater& updater,
  std::index_sequence<L...>
) {
  (stencil_apply(
     updater,
     [&]() -> decltype(auto) { return destination[base + L]; },
     [&] -> auto {
       return stencil_microtile_neighbors<L, Input, Points>(cache, std::make_index_sequence<Points::size>{});
     }
   ),
   ...);
}

// Execution fragments follow the target vector width, independently of the
// physical tile shape. Source keys distinguish chunks within a physical tile.
template <
  class Input,
  class Points,
  std::size_t Phase,
  std::size_t Width = stencil_fragment_width<Input>(stencil_microtile_plan<Input, Points>::lanes)>
struct stencil_fragment_plan {
  using physical                        = stencil_microtile_plan<Input, Points>;
  using delta_type                      = typename physical::delta_type;
  static constexpr std::size_t width    = Width;
  static constexpr std::size_t phases   = (physical::lanes + width - 1) / width;
  static constexpr std::size_t offset   = Phase * width;
  static constexpr std::size_t lanes    = std::min(width, physical::lanes - offset);
  static constexpr std::size_t capacity = physical::capacity;
  static constexpr std::size_t carry_budget_bytes
    = (host_stencil_vector_policy::VECTOR_REGISTER_COUNT_HINT / 2) * host_stencil_vector_policy::VECTOR_BYTES;
  static constexpr std::size_t carry_group_bytes
    = ((width * sizeof(typename Input::value_type) + host_stencil_vector_policy::VECTOR_BYTES - 1)
       / host_stencil_vector_policy::VECTOR_BYTES)
      * host_stencil_vector_policy::VECTOR_BYTES;
  static constexpr std::size_t carry_capacity = carry_budget_bytes / carry_group_bytes;
  std::array<delta_type, capacity> sources{}; // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::size_t, capacity> chunk{},  // NOLINT(misc-non-private-member-variables-in-classes)
    reuse_from{},                             // NOLINT(misc-non-private-member-variables-in-classes)
    transition_order{},                       // NOLINT(misc-non-private-member-variables-in-classes)
    slot{},                                   // NOLINT(misc-non-private-member-variables-in-classes)
    fresh_slot{};                             // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::array<std::size_t, lanes>, Points::size>
    group{},           // NOLINT(misc-non-private-member-variables-in-classes)
    lane{};            // NOLINT(misc-non-private-member-variables-in-classes)
  std::size_t count{}, // NOLINT(misc-non-private-member-variables-in-classes)
    possible_reused{}, // NOLINT(misc-non-private-member-variables-in-classes)
    reused{};          // NOLINT(misc-non-private-member-variables-in-classes)
  bool valid = true;   // NOLINT(misc-non-private-member-variables-in-classes)
  consteval stencil_fragment_plan() {
    constexpr auto& original = static_stencil_microtile_plan<Input, Points>;
    if (!original.valid) {
      valid = false;
      return;
    }
    for (std::size_t p = 0; p < Points::size; ++p) {
      for (std::size_t l = 0; l < lanes; ++l) {
        const auto old_group   = original.group[p][offset + l];
        const auto old_lane    = original.lane[p][offset + l];
        const auto subfragment = old_lane / width;
        const auto delta       = original.sources[old_group];
        std::size_t g          = 0;
        while (g < count && (sources[g] != delta || chunk[g] != subfragment)) {
          ++g;
        }
        if (g == count) {
          if (count == capacity || (count + 1) * width > 512) {
            valid = false;
            return;
          }
          sources[count] = delta;
          chunk[count++] = subfragment;
        }
        group[p][l] = g;
        lane[p][l]  = old_lane % width;
      }
    }
    constexpr auto axis = stencil_outer_left<Input>() ? 0 : Points::rank - 1;
    std::array<std::size_t, capacity> uses{};
    for (std::size_t p = 0; p < Points::size; ++p) {
      for (std::size_t l = 0; l < lanes; ++l) {
        ++uses[group[p][l]];
      }
    }
    for (std::size_t g = 0; g < count; ++g) {
      transition_order[g] = g;
      reuse_from[g]       = count;
      auto next           = sources[g];
      ++next[axis];
      for (std::size_t h = 0; h < count; ++h) {
        if (sources[h] == next && chunk[h] == chunk[g]) {
          reuse_from[g] = h;
          ++possible_reused;
          break;
        }
      }
    }
    reused = possible_reused;
    if (reused > carry_capacity) {
      // The half-register policy bounds carry state; allocation remains the
      // compiler's responsibility. Stable ties preserve source recipe order.
      std::array<bool, capacity> selected{};
      for (std::size_t n = 0; n < carry_capacity; ++n) {
        auto best = count;
        for (std::size_t g = 0; g < count; ++g) {
          if (reuse_from[g] < count && !selected[g] && (best == count || uses[g] > uses[best])) {
            best = g;
          }
        }
        if (best == count) {
          break;
        }
        selected[best] = true;
      }
      reused = 0;
      for (std::size_t g = 0; g < count; ++g) {
        if (selected[g]) {
          ++reused;
        } else {
          reuse_from[g] = count;
        }
      }
    }
    slot.fill(count);
    fresh_slot.fill(count);
    std::size_t slots = 0, fresh_slots = 0;
    for (std::size_t g = 0; g < count; ++g) {
      if (reuse_from[g] < count) {
        slot[reuse_from[g]] = slots++;
      } else {
        fresh_slot[g] = fresh_slots++;
      }
    }
    for (std::size_t i = 1; i < count; ++i) {
      const auto g = transition_order[i];
      auto j       = i;
      while (j && sources[transition_order[j - 1]][axis] > sources[g][axis]) {
        transition_order[j] = transition_order[j - 1];
        --j;
      }
      transition_order[j] = g;
    }
  }
};

template <
  class Input,
  class Points,
  std::size_t Phase,
  std::size_t Width = stencil_fragment_plan<Input, Points, Phase>::width>
inline constexpr stencil_fragment_plan<Input, Points, Phase, Width> static_stencil_fragment_plan{};

// Compute admitted integer offsets before forming source pointers.
template <std::size_t Phase, std::size_t Width, std::size_t Group, class Input, class Points, std::size_t... D>
IAI_ALWAYS_INLINE auto stencil_fragment_origin(
  std::size_t base,
  const std::array<std::size_t, Points::rank>& strides,
  std::index_sequence<D...>
) -> std::size_t {
  constexpr auto physical_lanes = stencil_microtile_plan<Input, Points>::lanes;
  constexpr auto axis           = stencil_outer_left<Input>() ? 0 : Points::rank - 1;
  (
    [&] -> auto {
      constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
      constexpr auto delta = plan.sources[Group][D];
      const auto stride    = D == axis ? physical_lanes : strides[D];
      if constexpr (delta < 0) {
        base -= stencil_magnitude(delta) * stride;
      } else if constexpr (delta > 0) {
        base += static_cast<std::size_t>(delta) * stride;
      }
    }(),
    ...
  );
  constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
  return base + plan.chunk[Group] * plan.width;
}

template <std::size_t Phase, std::size_t Width, std::size_t Group, class Input, class Points, class Chunk>
IAI_ALWAYS_INLINE void stencil_fragment_load_chunk(
  typename Input::element_type* source,
  std::size_t base,
  const std::array<std::size_t, Points::rank>& strides,
  Chunk& chunk
) {
  constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
  constexpr auto copied_lanes
    = std::min(plan.width, stencil_microtile_plan<Input, Points>::lanes - plan.chunk[Group] * plan.width);
  const auto origin = stencil_fragment_origin<Phase, Width, Group, Input, Points>(
    base,
    strides,
    std::make_index_sequence<Points::rank>{}
  );
  // Unrequested lanes may be indeterminate; copy only valid representations.
  std::memcpy(chunk.data(), source + origin, copied_lanes * sizeof(typename Input::value_type));
}

template <std::size_t Phase, std::size_t Width, class Input, class Points, class Cache, std::size_t... G>
IAI_ALWAYS_INLINE void stencil_fragment_initialize(
  typename Input::element_type* source,
  std::size_t base,
  const std::array<std::size_t, Points::rank>& strides,
  Cache& cache,
  std::index_sequence<G...>
) {
  (
    [&] -> auto {
      constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
      if constexpr (plan.reuse_from[G] < plan.count) {
        stencil_fragment_load_chunk<Phase, Width, G, Input, Points>(
          source,
          base,
          strides,
          cache[plan.slot[plan.reuse_from[G]]]
        );
      }
    }(),
    ...
  );
}

// Only fresh chunks are materialized for this batch. These vector-shaped
// objects allow the compiler to combine the independent lane callbacks.
template <std::size_t Phase, std::size_t Width, class Input, class Points, class Fresh, std::size_t... G>
IAI_ALWAYS_INLINE void stencil_fragment_load_fresh(
  typename Input::element_type* source,
  std::size_t base,
  const std::array<std::size_t, Points::rank>& strides,
  Fresh& fresh,
  std::index_sequence<G...>
) {
  (
    [&] -> auto {
      constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
      if constexpr (plan.reuse_from[G] == plan.count) {
        stencil_fragment_load_chunk<Phase, Width, G, Input, Points>(source, base, strides, fresh[plan.fresh_slot[G]]);
      }
    }(),
    ...
  );
}

template <std::size_t Phase, std::size_t Width, class Input, class Points, class Cache, class Fresh, std::size_t... I>
IAI_ALWAYS_INLINE void stencil_fragment_advance(Cache& cache, const Fresh& fresh, std::index_sequence<I...>) {
  (
    [&] -> auto {
      constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
      constexpr auto h     = plan.transition_order[I];
      if constexpr (plan.slot[h] < plan.reused) {
        constexpr auto incoming = plan.reuse_from[h];
        constexpr auto copied_lanes
          = std::min(plan.width, stencil_microtile_plan<Input, Points>::lanes - plan.chunk[h] * plan.width);
        if constexpr (incoming < plan.count) {
          std::memcpy(
            cache[plan.slot[h]].data(),
            cache[plan.slot[incoming]].data(),
            copied_lanes * sizeof(typename Input::value_type)
          );
        } else {
          std::memcpy(
            cache[plan.slot[h]].data(),
            fresh[plan.fresh_slot[h]].data(),
            copied_lanes * sizeof(typename Input::value_type)
          );
        }
      }
    }(),
    ...
  );
}

template <
  std::size_t Phase,
  std::size_t Width,
  std::size_t Group,
  std::size_t Lane,
  class Input,
  class Points,
  class Cache,
  class Fresh>
IAI_ALWAYS_INLINE auto stencil_fragment_value(const Cache& cache, const Fresh& fresh) {
  constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
  if constexpr (plan.reuse_from[Group] < plan.count) {
    return cache[plan.slot[plan.reuse_from[Group]]][Lane];
  } else {
    return fresh[plan.fresh_slot[Group]][Lane];
  }
}

template <
  std::size_t Phase,
  std::size_t Width,
  std::size_t Lane,
  class Input,
  class Points,
  class Cache,
  class Fresh,
  std::size_t... P>
IAI_ALWAYS_INLINE auto stencil_fragment_neighbors(const Cache& cache, const Fresh& fresh, std::index_sequence<P...>) {
  constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
  return std::array<typename Input::value_type, Points::size>{
    stencil_fragment_value<Phase, Width, plan.group[P][Lane], plan.lane[P][Lane], Input, Points>(cache, fresh)...
  };
}

template <
  std::size_t Phase,
  std::size_t Width,
  class Output,
  class Input,
  class Points,
  class Cache,
  class Fresh,
  class Updater,
  std::size_t... L>
IAI_ALWAYS_INLINE void stencil_fragment_update(
  typename Output::element_type* destination,
  std::size_t base,
  const Cache& cache,
  const Fresh& fresh,
  Updater& updater,
  std::index_sequence<L...>
) {
  constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
  (stencil_apply(
     updater,
     [&]() -> decltype(auto) { return destination[base + plan.offset + L]; },
     [&] -> auto {
       return stencil_fragment_neighbors<Phase, Width, L, Input, Points>(
         cache,
         fresh,
         std::make_index_sequence<Points::size>{}
       );
     }
   ),
   ...);
}

template <std::size_t Phase, std::size_t Width, class Output, class Input, class Points, class Updater>
IAI_ALWAYS_INLINE void stencil_fragment_full_span(
  typename Output::element_type* destination,
  typename Input::element_type* IAI_RESTRICT source,
  std::size_t base,
  std::size_t count,
  const std::array<std::size_t, Points::rank>& strides,
  Updater& updater
) {
  constexpr auto& plan = static_stencil_fragment_plan<Input, Points, Phase, Width>;
  std::array<std::array<typename Input::value_type, plan.width>, plan.reused> cache;
  stencil_fragment_initialize<Phase, Width, Input, Points>(
    source,
    base,
    strides,
    cache,
    std::make_index_sequence<plan.count>{}
  );
  for (;;) {
    std::array<std::array<typename Input::value_type, plan.width>, plan.count - plan.reused> fresh;
    stencil_fragment_load_fresh<Phase, Width, Input, Points>(
      source,
      base,
      strides,
      fresh,
      std::make_index_sequence<plan.count>{}
    );
    stencil_fragment_update<Phase, Width, Output, Input, Points>(
      destination,
      base,
      cache,
      fresh,
      updater,
      std::make_index_sequence<plan.lanes>{}
    );
    if (--count == 0) {
      break;
    }
    stencil_fragment_advance<Phase, Width, Input, Points>(cache, fresh, std::make_index_sequence<plan.count>{});
    base += stencil_microtile_plan<Input, Points>::lanes;
  }
}

template <class Output, class Input, class Points, class Updater, std::size_t... Phase>
IAI_ALWAYS_INLINE void stencil_fragment_phases(
  typename Output::element_type* destination,
  typename Input::element_type* IAI_RESTRICT source,
  std::size_t base,
  std::size_t count,
  const std::array<std::size_t, Points::rank>& strides,
  Updater& updater,
  std::index_sequence<Phase...>
) {
  constexpr auto Width = stencil_fragment_width<Input, Output>(stencil_microtile_plan<Input, Points>::lanes);
  if constexpr ((static_stencil_fragment_plan<Input, Points, Phase, Width>.valid && ...)) {
    (stencil_fragment_full_span<Phase, Width, Output, Input, Points>(
       destination,
       source,
       base,
       count,
       strides,
       updater
     ),
     ...);
  } else {
    // A bounded fragment recipe may fail even when the physical recipe fits.
    // Preserve the independent physical-tile executor as the fallback.
    constexpr auto& plan = static_stencil_microtile_plan<Input, Points>;
    for (; count != 0; --count, base += plan.lanes) {
      std::array<std::array<typename Input::value_type, plan.lanes>, plan.count> cache;
      stencil_microtile_load_cache<Input, Points>(
        source,
        base,
        strides,
        cache,
        std::make_index_sequence<plan.count>{}
      );
      stencil_microtile_update_fragment<Output, Input, Points>(
        destination,
        base,
        cache,
        updater,
        std::make_index_sequence<plan.lanes>{}
      );
    }
  }
}
// This boundary owns complete phase spans; clipping remains in the row executor.
template <class Output, class Input, class Points, class Updater>
IAI_ALWAYS_INLINE void stencil_microtile_full_span_impl(
  typename Output::element_type* destination,
  typename Input::element_type* IAI_RESTRICT source,
  std::size_t base,
  std::size_t count,
  const std::array<std::size_t, Points::rank>& strides,
  Updater& updater
) {
  if (count == 0) {
    return;
  }
  constexpr auto width  = stencil_fragment_width<Input, Output>(stencil_microtile_plan<Input, Points>::lanes);
  constexpr auto phases = stencil_fragment_plan<Input, Points, 0, width>::phases;
  stencil_fragment_phases<Output, Input, Points>(
    destination,
    source,
    base,
    count,
    strides,
    updater,
    std::make_index_sequence<phases>{}
  );
}

template <class Output, class Input, class Points, class Updater>
IAI_NOINLINE void stencil_microtile_full_span(
  typename Output::element_type* IAI_RESTRICT destination,
  typename Input::element_type* IAI_RESTRICT source,
  std::size_t base,
  std::size_t count,
  const std::array<std::size_t, Points::rank>& strides,
  Updater& updater
) {
  stencil_microtile_full_span_impl<Output, Input, Points>(destination, source, base, count, strides, updater);
}

template <class Output, class Input, class Points, class Updater>
IAI_ALWAYS_INLINE void stencil_microtile_row_impl(
  typename Output::element_type* destination,
  typename Input::element_type* IAI_RESTRICT source,
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  std::array<std::size_t, Points::rank> tile,
  std::size_t row_end,
  const std::array<std::size_t, Points::rank>& strides,
  Updater& updater,
  bool full_block = false
) {
  constexpr auto& plan = static_stencil_microtile_plan<Input, Points>;
  constexpr auto axis  = stencil_outer_left<Input>() ? 0 : Points::rank - 1;
  std::size_t base     = 0;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    base += tile[d] * (d == axis ? plan.lanes : strides[d]);
  }
  auto full_begin = tile[axis], full_end = row_end;
  if (!full_block) {
    for (std::size_t d = 0; d < Points::rank; ++d) {
      if (d == axis) {
        continue;
      }
      const auto origin = tile[d] * plan.shape[d];
      if (origin < interior.begin[d] || origin + plan.shape[d] > interior.end[d]) {
        full_end = full_begin;
        break;
      }
    }
    if (full_end > full_begin) {
      const auto first = interior.begin[axis] / plan.shape[axis] + (interior.begin[axis] % plan.shape[axis] != 0);
      full_begin       = std::min(row_end, std::max(full_begin, first));
      full_end         = std::max(full_begin, std::min(full_end, interior.end[axis] / plan.shape[axis]));
    }
  }
  auto fallback = [&](std::size_t end) -> auto {
    // Fringe access shares the same restricted handles as the full spans.
    const Output fringe_output(destination, output.mapping(), output.accessor());
    const Input fringe_input(source, input.mapping(), input.accessor());
    for (; tile[axis] < end; ++tile[axis], base += plan.lanes) {
      stencil_box<Points::rank> box;
      bool empty = false;
      for (std::size_t d = 0; d < Points::rank; ++d) {
        const auto origin = tile[d] * plan.shape[d];
        box.begin[d]      = std::max(origin, interior.begin[d]);
        box.end[d]        = std::min(origin + plan.shape[d], interior.end[d]);
        empty             = empty || box.begin[d] >= box.end[d];
      }
      if (!empty) {
        std::array<std::size_t, Points::rank> coordinate{};
        stencil_reference_loop(fringe_output, fringe_input, points, box, coordinate, updater);
      }
    }
  };
  if (tile[axis] < full_begin) {
    fallback(full_begin);
  }
  if (full_end > full_begin) {
    if constexpr (stencil_microtile_controls<stencil_microtile_policy<Points::rank>>::kernel == 1) {
      stencil_microtile_full_span<Output, Input, Points>(
        destination,
        source,
        base,
        full_end - full_begin,
        strides,
        updater
      );
    } else {
      stencil_microtile_full_span_impl<Output, Input, Points>(
        destination,
        source,
        base,
        full_end - full_begin,
        strides,
        updater
      );
    }
    base += (full_end - full_begin) * plan.lanes;
    tile[axis] = full_end;
  }
  if (tile[axis] < row_end) {
    fallback(row_end);
  }
}

template <class Output, class Input, class Points, class Updater>
IAI_NOINLINE void stencil_microtile_row(
  typename Output::element_type* IAI_RESTRICT destination,
  typename Input::element_type* IAI_RESTRICT source,
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  std::array<std::size_t, Points::rank> tile,
  std::size_t end,
  const std::array<std::size_t, Points::rank>& strides,
  Updater& updater,
  bool full
) {
  stencil_microtile_row_impl(destination, source, output, input, points, interior, tile, end, strides, updater, full);
}

// One restricted-pointer boundary per cache region. Runtime rows share the
// bounded compile-time lane recipe.
template <class Output, class Input, class Points, class Updater>
IAI_NOINLINE void stencil_microtile_block_kernel(
  typename Output::element_type* IAI_RESTRICT destination,
  typename Input::element_type* IAI_RESTRICT source,
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  const stencil_box<Points::rank>& block,
  const std::array<std::size_t, Points::rank>& strides,
  Updater& updater
) {
  constexpr auto rank  = Points::rank;
  constexpr auto axis  = stencil_outer_left<Input>() ? 0 : rank - 1;
  constexpr auto shape = stencil_microtile_plan<Input, Points>::shape;
  bool full            = true;
  for (std::size_t d = 0; d < rank; ++d) {
    full = full && block.begin[d] * shape[d] >= interior.begin[d] && block.end[d] * shape[d] <= interior.end[d];
  }
  auto tile = block.begin;
  while (true) {
    if constexpr (stencil_microtile_controls<stencil_microtile_policy<rank>>::kernel == 1) {
      stencil_microtile_row(
        destination,
        source,
        output,
        input,
        points,
        interior,
        tile,
        block.end[axis],
        strides,
        updater,
        full
      );
    } else {
      stencil_microtile_row_impl(
        destination,
        source,
        output,
        input,
        points,
        interior,
        tile,
        block.end[axis],
        strides,
        updater,
        full
      );
    }
    std::size_t p = 1;
    for (; p < rank; ++p) {
      auto d = stencil_outer_left<Input>() ? p : rank - 1 - p;
      if (++tile[d] < block.end[d]) {
        break;
      }
      tile[d] = block.begin[d];
    }
    if (p == rank) {
      break;
    }
  }
}

// Eligibility and preparation never invoke user code or modify a destination.
template <class Output, class Input, class Points>
consteval auto stencil_use_microtiles() -> bool {
  if constexpr (stencil_microtile_controls<stencil_microtile_policy<Points::rank>>::enabled
                && stencil_microtile_eligible<Output, Input, Points>()) {
    return static_stencil_microtile_plan<Input, Points>.valid;
  }
  return false;
}

template <class Input, class Points>
auto stencil_complete_microtiles(const Input& input) -> bool {
  constexpr auto shape = stencil_microtile_plan<Input, Points>::shape;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    if (static_cast<std::size_t>(input.extent(d)) % shape[d]) {
      return false;
    }
  }
  return true;
}

// Work assignment is independent of the block kernel and its operand bindings.
template <std::size_t Rank, class Block>
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
void stencil_distribute_microtiles(const stencil_microtile_work_plan<Rank>& work, Block&& block) {
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#pragma omp parallel
  {
    auto team   = static_cast<std::size_t>(omp_get_num_threads());
    auto worker = static_cast<std::size_t>(omp_get_thread_num());
    if constexpr (stencil_microtile_controls<stencil_microtile_policy<Rank>>::assignment == 2) {
      auto groups = work.work_count / work.grain + (work.work_count % work.grain != 0);
#pragma omp for schedule(dynamic, 1)
      for (std::size_t group = 0; group < groups; ++group) {
        auto begin = group * work.grain;
        auto end   = begin + std::min(work.grain, work.work_count - begin);
        for (auto index = begin; index < end; ++index) {
          block(index);
        }
      }
    } else {
      auto range = stencil_microtile_ownership(work, worker, team);
      for (auto index = range.begin; index < range.end; ++index) {
        block(index);
      }
    }
  }
#else
  for (std::size_t index = 0; index < work.work_count; ++index) {
    block(index);
  }
#endif
}

template <class Output, class Input, class Points, class Updater>
void execute_stencil_microtiles(
  stencil_operation<Output, Input, Points, Updater> operation,
  const stencil_microtile_work_plan<Points::rank>& work
) {
  const auto& [output, input, points, updater] = operation;
  stencil_distribute_microtiles(work, [&](std::size_t index) -> auto {
    stencil_microtile_block_kernel(
      output.data_handle(),
      input.data_handle(),
      output,
      input,
      points,
      work.interior,
      stencil_microtile_block(work, index),
      work.strides,
      updater
    );
  });
}

#endif // INCLUDED_IAI_DETAIL_STENCIL_MICROTILE
