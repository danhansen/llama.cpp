#pragma once

#include <array>
#include <cstdint>

// Facts about one set of offline-compiled weights. Do not infer any of
// these from a device ordinal or tensor-core support.
namespace glimmer {
struct Layout {
    static constexpr int hidden             = 6656;
    static constexpr int intermediate       = 19968;
    static constexpr int attention          = 4096;
    static constexpr int batch              = 2048;
    static constexpr int blocks             = 51;
    static constexpr int expansion_rows     = 8192;
    static constexpr int down_rows_per_core = 1152;
    static constexpr int protected_rows     = 8;
    static constexpr int slices             = 4;
    static constexpr int down_slices        = 12;
    static constexpr int input_channels     = hidden / slices;
    static_assert(hidden % slices == 0 && intermediate == down_slices * input_channels);
    static_assert(input_channels % 64 == 0 && batch % 16 == 0);
    static_assert(expansion_rows % 128 == 0 && expansion_rows < intermediate);
    static_assert(down_rows_per_core % 128 == 0 && 2 * down_rows_per_core < hidden);
    static_assert(attention % 128 == 0);
    static constexpr std::array<int, 7> down_layers = { 0, 1, 12, 24, 31, 37, 50 };
};
}  // namespace glimmer
