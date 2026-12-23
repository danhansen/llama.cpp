#include "graph.h"
#include "layout.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace xavier_dla;

static void init(ggml_tensor & t, ggml_type type, int k, int n, void * data) {
    t.type  = type;
    t.data  = data;
    t.ne[0] = k;
    t.ne[1] = n;
    t.ne[2] = t.ne[3] = 1;
    t.nb[0]           = ggml_type_size(type);
    t.nb[1]           = ggml_row_size(type, k);
    t.nb[2] = t.nb[3] = t.nb[1] * n;
}

template <typename S> int check_shape() {
    constexpr int N = S::blocks * 5;

    struct Node {
        ggml_tensor w{}, x{}, y{};
        alignas(16) char data[16];
    };

    std::vector<Node> nodes(N + 1);
    auto              build = [&](int n, bool reverse = false) {
        for (int i = 0; i < N; ++i) {
            auto &       p       = nodes[i];
            const int    j       = i % 5;
            const char * names[] = { "attn_q", "attn_gate", "ffn_up", "ffn_gate", "ffn_down" };
            const int    a       = j == 4 ? S::intermediate : S::hidden;
            const int    b       = j < 2 ? S::attention : (j == 4 ? S::hidden : S::intermediate);
            init(p.w, GGML_TYPE_Q4_K, a, b, p.data);
            init(p.x, GGML_TYPE_F32, a, n, p.data);
            init(p.y, GGML_TYPE_F32, b, n, p.data);
            std::snprintf(p.w.name, sizeof p.w.name, "blk.%d.%s.weight", i / 5,
                                       names[reverse && (j == 2 || j == 3) ? 5 - j : j]);
            p.y.op     = GGML_OP_MUL_MAT;
            p.y.flags  = GGML_TENSOR_FLAG_COMPUTE;
            p.y.src[2] = p.y.src[3] = nullptr;
            p.y.src[0] = &p.w;
            p.y.src[1] = (j == 1 || j == 3) ? &nodes[i - 1].x : &p.x;
        }
    };
    int  cases = 0;
    auto test  = [&](bool expected, int size = S::blocks * 5, int veto = -1) {
        int reads = 0, calls = 0;
        auto node = [&](int i) {
            ++reads;
            return &nodes.at(i).y;
        };
        auto ready = [&](const Candidate & op) {
            if (expected) {
                const int j = calls % 4;
                assert(op.layer == calls / 4 && op.index == 5 * op.layer + (j == 3 ? 4 : j));
                if (j == 2) {
                    assert(op.kind == Kind::Expansion && op.gate);
                    assert(block_id(op.output->src[0]->name, ".ffn_up.weight", S::blocks) == op.layer);
                    assert(block_id(op.gate->src[0]->name, ".ffn_gate.weight", S::blocks) == op.layer);
                } else {
                    assert(op.kind == (j == 3 ? Kind::Contraction : Kind::Attention));
                    assert(!op.gate && op.output == &nodes[op.index].y);
                }
            }
            return calls++ != veto;
        };
        const bool valid = matches_graph<S>(size, node, ready);
        assert(valid == expected);
        if (expected) {
            assert(calls == S::blocks * 4);
        }
        ++cases;
        return reads;
    };
    build(S::batch, true);
    test(true);
    build(S::batch);
    test(true);
    test(false, N - 1);
    for (int i = 0; i < S::blocks * 4; ++i) {
        test(false, N, i);
    }
    for (auto op : { GGML_OP_VIEW, GGML_OP_SCALE }) {
        nodes[N].y.op = op;
        test(true, N + 1);
    }
    for (int n : { 1, 3, 8, 16, 31, 32, 64, 127, 128, 256, 512, 1023, 1024, 1025, 1536, 2047, 2048, 2049, 4096 }) {
        if (n == S::batch) {
            continue;
        }
        build(n);
        int reads = test(false);
        assert(n > S::batch || reads == 1);
    }
    build(S::batch);
    nodes[N].y = nodes[0].y;
    test(false, N + 1);
    for (int i = 0; i < N; i++) {
        auto & p  = nodes[i];
        p.x.ne[1] = p.y.ne[1] = 1;
        test(false);
        build(S::batch);
        p.y.flags = 0;
        test(false);
        build(S::batch);
        for (int scale : { 2, 3 }) {
            p.y.src[scale] = &p.x;
            test(false);
            build(S::batch);
        }
        p.w.type = GGML_TYPE_Q6_K;
        test(false);
        build(S::batch);
        p.y.data = nullptr;
        test(false);
        build(S::batch);
        p.y.src[0] = nullptr;
        test(false);
        build(S::batch);
        p.y.nb[1] += 4;
        test(false);
        build(S::batch);
        p.w.ne[2] = 2;
        test(false);
        build(S::batch);
        p.w.name[0] = 'x';
        test(false);
        build(S::batch);
        if (i % 5 == 1 || i % 5 == 3) {
            p.y.src[1] = &p.x;
            test(false);
            build(S::batch);
        }
        test(true);
    }
    return cases;
}

struct Tiny {
    static constexpr int blocks = 3, hidden = 1024, intermediate = 1536, attention = 512, batch = 256;
};

struct Plans {
    int reject;
    int calls = 0;

    bool prepare(int m, int n, int k) {
        constexpr int rows[]  = { 4096, 11776, 4352 };
        constexpr int width[] = { 6656, 6656, 19968 };
        assert(calls < 3 && m == rows[calls] && n == 2048 && k == width[calls]);
        return calls++ != reject;
    }
};

struct ExpansionPlan {
    bool accept;
    int calls = 0;
    bool prepare(int m, int n, int k) {
        assert(m == 11776 && n == 1024 && k == 6656);
        ++calls;
        return accept;
    }
};

int main() {
    assert(block_id("blk.0.head", ".head", 1) == 0);
    assert(block_id("blk.50.head", ".head", 51) == 50);
    for (auto name :
         { "blk..head", "blk.00.head", "blk.-1.head", "blk.51.head", "blk.50000000000000000000.head", "blk.3.head." }) {
        assert(block_id(name, ".head", 51) == -1);
    }
    using glimmer::Layout;
    for (bool accept : { false, true }) {
        ExpansionPlan plan{ accept };
        assert(glimmer::ShortExpansion::prepare_gpu(plan) == accept);
        assert(plan.calls == 1);
    }
    for (int reject = 0; reject <= 3; ++reject) {
        Plans plans{ reject };
        assert(Layout::prepare_gpu(plans) == (reject == 3));
        assert(plans.calls == std::min(3, reject + 1));
    }
    for (int i = 0; i <= Layout::blocks; ++i) {
        assert(Layout::has_expansion(i, 28) == (i >= 13 && i <= 40));
        assert(Layout::has_expansion(i, 39) == (i >= 8 && i <= 46));
        assert(Layout::has_contraction(i) ==
               (i == 0 || i == 1 || i == 12 || i == 24 || i == 31 || i == 37 || i == 50));
    }
    int n = check_shape<glimmer::Layout>() + check_shape<glimmer::ShortExpansion>() + check_shape<Tiny>();
    std::printf("%d graph cases passed\n", n);
}
