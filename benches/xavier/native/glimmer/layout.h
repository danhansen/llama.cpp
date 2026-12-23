#pragma once

#include <algorithm>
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
    static_assert(input_channels % 64 == 0 && batch % 32 == 0);
    static_assert(expansion_rows % 128 == 0 && expansion_rows < intermediate);
    static_assert(down_rows_per_core % 128 == 0 && 2 * down_rows_per_core < hidden);
    static_assert(attention % 128 == 0);
    static constexpr std::array<int, 7> down_layers = { 0, 1, 12, 24, 31, 37, 50 };

    // The bank replaces the entire attention gate, so only the query,
    // expansion prefix and contraction prefix need GPU algorithms.
    template <class Plans> static bool prepare_gpu(Plans & plans) {
        return plans.prepare(attention, batch, hidden) &&
               plans.prepare(intermediate - expansion_rows, batch, hidden) &&
               plans.prepare(hidden - 2 * down_rows_per_core, batch, intermediate);
    }

    static constexpr int first_expansion(int count) { return 8 + (39 - count) / 2; }

    static constexpr bool has_expansion(int layer, int count) {
        const int first = first_expansion(count);
        return layer >= first && layer < first + count;
    }

    static bool has_contraction(int layer) {
        return std::find(down_layers.begin(), down_layers.end(), layer) != down_layers.end();
    }
};

// Only the expansion has a compiled program at this extent. Attention
// and contraction stay on the GPU and need no split plans.
struct ShortExpansion : Layout {
    static constexpr int batch = 1024;

    template <class Plans> static bool prepare_gpu(Plans & plans) {
        return plans.prepare(intermediate - expansion_rows, batch, hidden);
    }
};
}  // namespace glimmer
