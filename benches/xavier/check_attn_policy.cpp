#include "../../src/llama-attn-rows.h"
#include "../../ggml/src/ggml-cuda/sm72-rows.cuh"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "%d: failed %s\n", __LINE__, #condition); \
        return EXIT_FAILURE; \
    } \
} while (0)

static sm72_attn_rows policy;

static int32_t sm72_hint(ggml_backend_dev_t, const ggml_backend_attn_rows_params * p) {
    return policy.choose(720, *p);
}

int main() {
    constexpr ggml_backend_attn_rows_params shape = {
        GGML_TYPE_F16, GGML_TYPE_F16, 256, 256, 16, 2, 0, 0, 2051,
    };
    llm_attn_rows rows;
    rows.bind(nullptr, shape);
    CHECK(rows.group(1, 1, 256, false) == 1);
    CHECK(rows.group(16, 1, 256, false) == 8);
    rows.select = sm72_hint;

    // Compare every padded history through 32K with the old single-sequence
    // rule, including the thresholds and both sides of the small batch split.
    unsigned cases = 0;
    for (uint32_t n : {1, 2, 3, 4, 8, 9, 16, 64, 65, 512, 2048, 4096}) {
        for (uint32_t kv = 256; kv <= 32768; kv += 256) {
            const bool small = n <= 8;
            const uint32_t group = small ? 1 : 4;
            const uint32_t old = kv <= (small ? 3072u : 10240u) ? 0 : group;
            CHECK(rows.group(n, 1, kv, false) == old);
            CHECK(rows.group(n, 1, kv, true) > 0);
            CHECK(rows.group(n, 2, kv, false) == (n <= 16 ? 1 : 8));
            CHECK(rows.group(n, 16, kv, false) == (n <= 64 ? 1 : 8));
            ++cases;
        }
    }
    CHECK(rows.shape.n_query == 0 && rows.shape.n_kv == 0);
    policy = {3072, 2816, 2048};
    CHECK(rows.group(1, 1, 2816, false) == 0);
    CHECK(rows.group(1, 1, 3072, false) == 1);
    CHECK(rows.group(3, 1, 2048, false) == 0);
    CHECK(rows.group(3, 1, 2304, false) == 1);
    CHECK(rows.group(9, 1, 3072, false) == 0);
    CHECK(rows.group(9, 1, 3328, false) == 4);
    for (int t : {-1, 0, 1792, 2050, 3328, 32768}) {
        CHECK(policy.threshold(t, 3072) == 3072);
    }
    CHECK(policy.threshold(2048, 3072) == 2048);
    CHECK(policy.threshold(2816, 3072) == 2816);

    auto p = shape;
    p.n_query = 3;
    p.n_kv = 8192;
    CHECK(policy.choose(720, p) == 1);
    for (int cc : {700, 750, 800, 870}) {
        CHECK(policy.choose(cc, p) < 0);
    }
    for (auto field : {&p.d_k, &p.d_v, &p.n_head, &p.n_head_kv, &p.n_query, &p.n_kv, &p.max_rows}) {
        auto before = *field;
        *field = 0;
        CHECK(policy.choose(720, p) < 0);
        *field = before;
    }
    p.max_rows = 2305;
    CHECK(policy.choose(720, p) < 0);
    CHECK(rows.group(4097, 1, 8192, false) == 8);
    rows.shape.type_k = GGML_TYPE_Q8_0;
    CHECK(rows.group(3, 1, 2048, false) == 1);
    rows.shape.type_k = GGML_TYPE_F16;
    rows.shape.type_v = GGML_TYPE_Q4_0;
    CHECK(rows.group(512, 1, 8192, false) == 8);

    // Never pass a malformed group width on to the graph.
    rows.select = [](ggml_backend_dev_t, const ggml_backend_attn_rows_params *) -> int32_t { return 3; };
    CHECK(rows.group(1, 1, 2048, false) == 1);
    CHECK(rows.group(512, 1, 8192, false) == 8);
    std::printf("indexed attention: %u padded histories and all fallback checks passed\n", cases);
}
