// benchmarks/stencil_3d.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <print>
#include <string_view>

#include "stencil_3d_common.hpp"

auto main(int argc, char* argv[]) -> int {
  using namespace stencil_3d_bench;

  constexpr auto help = "Execute 3D stencil benchmark\n\n"
                        "  -n, --size N               Cubic extent, multiple of 32 [default: 128]\n"
                        "  -r, --radius R             8: weighted 49 points; 1: seven-point sum [default: 8]\n"
                        "  -p, --pattern NAME         star, box (27), asymmetric (13), nonlinear (7) [default: star]\n"
                        "  -d, --delta D              Spacing between radial samples [default: 1]\n"
                        "  -i, --implementation NAME  Variant name or all [default: all]\n"
                        "  -o, --output FILE          Append CSV to file\n"
                        "  -h, --help                 Show help\n\n"
                        "Variants: N-R, LB-R-L1, LB-R-L2, N-RTR-L1, N-RTR-L2,\n"
                        "          LB-RTR-L1, LB-RTR-L2, SUB-RTR-L1, SUB-RTR-L2,\n"
                        "          IAI-R, IAI-RTR-L1, IAI-RTR-L2, IAI-RTL-2X4X1,\n"
                        "          IAI-SUBA-RTR-L2, IAI-SUBU-RTR-L2\n";
  static constexpr std::array<option, 8> options{{
    {.name = "size", .has_arg = required_argument, .flag = nullptr, .val = 'n'},
    {.name = "radius", .has_arg = required_argument, .flag = nullptr, .val = 'r'},
    {.name = "pattern", .has_arg = required_argument, .flag = nullptr, .val = 'p'},
    {.name = "delta", .has_arg = required_argument, .flag = nullptr, .val = 'd'},
    {.name = "implementation", .has_arg = required_argument, .flag = nullptr, .val = 'i'},
    {.name = "output", .has_arg = required_argument, .flag = nullptr, .val = 'o'},
    {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
    {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
  }};
  Config cfg;
  std::uint64_t radius = cfg.radius_;
  bool radius_set      = false;
  int opt{};
  while ((opt = getopt_long(argc, argv, "n:r:d:i:o:p:h", options.data(), nullptr)) != -1) {
    switch (opt) {
    case 'n':
    case 'r':
    case 'd': {
      if (opt == 'r') {
        radius_set = true;
      }
      auto& value = opt == 'n' ? cfg.n_ : opt == 'r' ? radius : cfg.d_;
      const std::string_view argument(optarg);
      const auto [end, error] = std::from_chars(argument.data(), argument.data() + argument.size(), value);
      if (error != std::errc{} || end != argument.data() + argument.size() || value == 0) {
        std::println(stderr, "error: -{} requires a positive integer", static_cast<char>(opt));
        return 1;
      }
      break;
    }
    case 'p':
      cfg.pattern_ = optarg;
      break;
    case 'i':
      cfg.implementation_ = optarg;
      break;
    case 'o':
      cfg.output_ = optarg;
      break;
    case 'h':
      std::print("{}", help);
      return 0;
    default:
      std::print(stderr, "{}", help);
      return 1;
    }
  }
  if (cfg.pattern_ != "star" && cfg.pattern_ != "box" && cfg.pattern_ != "asymmetric" && cfg.pattern_ != "nonlinear") {
    std::println(stderr, "error: unknown pattern '{}'", cfg.pattern_);
    return 1;
  }
  if (cfg.pattern_ != "star" && !radius_set) {
    radius = 1;
  }
  if (optind != argc || (cfg.pattern_ != "star" && radius != 1) || (radius != 1 && radius != 8)
      || cfg.n_ % TILE_L2 != 0 || cfg.d_ > (cfg.n_ - 1) / (2 * radius)
      || cfg.n_ > std::numeric_limits<size_t>::max() / sizeof(Type) / cfg.n_ / cfg.n_
      || cfg.n_ > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
    std::println(
      stderr,
      "error: require radius 1 or 8, representable size divisible by 32, and 2*radius*delta < size"
    );
    return 1;
  }
  cfg.radius_ = static_cast<unsigned>(radius);
  if (cfg.pattern_ == "box") {
    return run_box(cfg);
  }
  if (cfg.pattern_ == "asymmetric") {
    return run_asymmetric(cfg);
  }
  if (cfg.pattern_ == "nonlinear") {
    return run_nonlinear(cfg);
  }
  return cfg.radius_ == 8 ? run_star_r8(cfg) : run_star_r1(cfg);
}
