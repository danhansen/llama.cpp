// Test graph selection and microbatch policy without a CUDA device.
#include "../../ggml/src/ggml-cuda/sm72-moe.cuh"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <utility>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "check_moe_policy: %s\n", message);
        std::exit(1);
    }
}

int main() {
    ggml_context * ctx = ggml_init({ 1024*1024, nullptr, true });
    check(ctx != nullptr, "metadata context");
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 1536, 768, 16);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1536, 1, 273);
    auto * y = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 768, 4, 273);
    auto * map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6, 273);
    auto * ids = ggml_view_2d(ctx, map, 4, 273, 6*sizeof(int32_t), 0);
    check(sm72_moe_shape::matches(w, x, ids, y), "padded ID pitch");
    ids->nb[1] = 3*sizeof(int32_t);
    check(!sm72_moe_shape::matches(w, x, ids, y), "short ID pitch");
    ids->nb[1] = 6*sizeof(int32_t);
    std::swap(ids->ne[0], ids->ne[1]);
    check(!sm72_moe_shape::matches(w, x, ids, y), "transposed ID view");
    std::swap(ids->ne[0], ids->ne[1]);

    auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_Q6_K, 768, 1536, 16);
    auto * out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1536, 4, 273);
    check(sm72_moe_shape::matches(down, y, ids, out), "down layout");
    out->nb[1] += sizeof(float);
    check(!sm72_moe_shape::matches(down, y, ids, out), "noncontiguous output");
    check(!sm72_moe_shape::matches(w, x, nullptr, y), "missing IDs");

    // Each bit denotes a distinct projection family, independent of its dimensions.
    const sm72_moe_policy all{ 7, 7, 0, true };
    const sm72_moe_policy none{ 0, 7, 0, true };
    const sm72_moe_policy half{ 7, 0, 0, false };
    const sm72_moe_policy q6{ 2, 2, 0, true };
    const sm72_moe_policy output{ 4, 4, 0, true };
    check(all.select(w, x).int8 && all.select(down, y).int8, "integer projections");
    check(!none.select(w, x).columns && !none.select(down, y).columns, "disabled");
    check(!half.select(w, x).columns, "Q4_K has no half fallback");
    check(half.select(down, y).columns == 32 && !half.select(down, y).int8, "Q6_K half fallback");
    check(!q6.select(down, y).columns && output.select(down, y).int8, "direction takes precedence");

    // An aligned launch at a supported length exercises every possible
    // static path. Planning must not extend lifetimes for disabled chains.
    for (int width : { 0, 8, 16, 24, 32 }) {
        for (int mask = 0; mask < 8; ++mask) {
            for (int integer = 0; integer < 8; ++integer) {
                const sm72_moe_policy policy{ mask, integer, width, true };
                const auto types = { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
                for (auto up_type : types) {
                    ggml_tensor up = *w;
                    up.type = up_type;
                    const auto first = policy.select(&up, x);
                    check(policy.enabled(up_type, false) == (first.columns != 0), "pair planning");
                    for (auto down_type : types) {
                        ggml_tensor d = *down;
                        d.type = down_type;
                        const auto second = policy.select(&d, y);
                        check(policy.can_chain(up_type, down_type) == (first.int8 && second.int8), "chain planning");
                    }
                }
            }
        }
    }
    check(!sm72_moe_policy{ 7, 7, 32, false }.can_chain(w->type, down->type), "disabled chain");

    alignas(16) char view[16] = {};
    ggml_tensor gate = *w;
    gate.data = view + 2;
    check(!all.select(w, x, &gate).columns, "misaligned affine gate");
    x->data = view + 4;
    check(!all.select(w, x).columns, "misaligned activation");
    x->data = view;
    for (int n : { 1, 31, 32, 255, 256, 257, 2048, 2049 }) {
        x->ne[2] = n;
        const bool valid = n >= 32 && n <= 2048;
        check(all.select(w, x).columns == (valid ? (n <= 256 ? 16 : 32) : 0), "automatic width");
        for (int width : { -1, 1, 8, 16, 24, 32, 64, 128 }) {
            const sm72_moe_policy forced{ 7, 7, width, true };
            const bool integer = valid && (width == 16 || width == 32);
            check(forced.select(w, x).int8 == integer, "Q4_K forced width");
            check(forced.select(w, x).columns == (integer ? width : 0), "Q4_K fallback");
            gate.type = GGML_TYPE_Q5_K;
            gate.data = view;
            const auto p = forced.select(&gate, x);
            check(p.columns == (integer || (valid && width == 8) ? width : 0) && p.int8 == integer,
                  "Q5_K forced width");
        }
    }
    // Enumerate every assignment count for two experts, including
    // skipped routes. A wide grid must cover the tail without padding reads.
    for (int a = 0; a <= 96; ++a) {
        for (int b = 0; b <= 96; ++b) {
            const int total = a + b + (a%3);
            if (total < 64) { continue; }
            const int small = (a%32 && a%32 <= 16) + (b%32 && b%32 <= 16);
            const int large = a/32 + b/32 + (a%32 > 16) + (b%32 > 16);
            for (int group : { 1, 2, 4, 8, 16 }) {
                const auto work = sm72_moe_split::make(2, total, 32, group);
                check(work.narrow >= small && work.wide >= large, "partition capacity");
                check(work.group > 0 && work.group <= group && work.wide % work.group == 0, "CTA group");
            }
        }
    }
    check(!sm72_moe_split::make(32, 512, 16, 4).group, "already narrow");
    check(!sm72_moe_split::make(32, 512, 32, 3).group, "unsupported CTA group");
    ggml_free(ctx);
    std::puts("MoE policy checks passed");
}
