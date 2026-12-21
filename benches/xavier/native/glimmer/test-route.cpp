#include "route.h"

#include <cassert>
#include <iostream>
using namespace glimmer::attention;

struct Case {
    alignas(16) unsigned char pool[128]{};
    ggml_tensor q{}, g{}, x{}, y{}, z{};
    Route       route;
    int         calls = 0;

    Case() {
        auto init = [&](ggml_tensor & v, ggml_type t, int k, int n, int pos) {
            v.data  = pool + pos;
            v.type  = t;
            v.ne[0] = k;
            v.ne[1] = n;
            v.ne[2] = v.ne[3] = 1;
            v.nb[0]           = ggml_type_size(t);
            v.nb[1]           = ggml_row_size(t, k);
            v.nb[2] = v.nb[3] = v.nb[1] * n;
        };
        init(q, GGML_TYPE_Q4_K, width, size_out, 0);
        init(g, GGML_TYPE_Q4_K, width, size_out, 16);
        init(x, GGML_TYPE_F32, width, count, 32);
        init(y, GGML_TYPE_F32, size_out, count, 48);
        init(z, GGML_TYPE_F32, size_out, count, 64);
        name(0);
    }

    void name(int i) {
        std::snprintf(q.name, sizeof(q.name), "blk.%d.attn_q.weight", i);
        std::snprintf(g.name, sizeof(g.name), "blk.%d.attn_gate.weight", i);
    }

    Visit hit(int p, bool isq = true, bool repl = true, int stream = 96) {
        ++calls;
        return route.enter(pool + stream, p, isq ? &q : &g, nullptr, &x, isq ? &y : &z, repl);
    }

    void send(bool replace = true) {
        hit(0, true, replace);
        hit(1, true, replace);
        hit(2, true, replace);
    }

    void pair(int il, bool selected, bool replace) {
        name(il);
        for (bool a : { true, false }) {
            for (int p : { 0, 0, 1, 2 }) {
                auto v = hit(p, a, replace);
                assert(v.layer == (selected ? il : -1));
                assert(v.step == (selected ? (a ? Step::Query : Step::Gate) : Step::Ignore));
                assert(v.side == ((!a && selected && replace) ? size_out : 0));
            }
        }
    }
};

int main() {
    int calls = 0;
    for (bool sparse : { true, false }) {
        for (bool replace : { false, true }) {
            Case t;
            auto enabled = [&](int i) {
                return i < layers && (!sparse || i == 0 || i == 12 || i == 37 || i == 50);
            };
            for (int i = 0; i < layers; ++i) {
                if (enabled(i)) {
                    t.route.add(i);
                }
            }
            for (int groups : { 1, 2, 16 }) {
                for (int k = 0; k < groups; k++) {
                    for (int i = 0; i <= layers; i++) {
                        t.pair(i, enabled(i), replace);
                    }
                }
                t.route.complete(groups);
            }
            calls += t.calls;
        }
    }
    int  denied = 0;
    auto bad    = [&](auto f) {
        Case t;
        t.route.add(0);
        t.route.add(1);
        try {
            f(t);
            assert(false);
        } catch (const std::runtime_error &) {
            ++denied;
        }
    };
    bad([](Case & t) { t.route.add(0); });
    bad([](Case & t) { t.hit(0, false); });
    bad([](Case & t) {
        t.hit(1);
        t.hit(1);
    });
    bad([](Case & t) {
        t.hit(1);
        t.hit(2, true, true, 112);
    });
    bad([](Case & t) {
        t.hit(1);
        t.y.data = t.pool + 80;
        t.hit(2);
    });
    bad([](Case & t) {
        t.send();
        t.route.complete(1);
    });
    bad([](Case & t) {
        t.send();
        t.hit(0);
    });
    bad([](Case & t) {
        t.send();
        t.hit(0, false, false);
    });
    bad([](Case & t) {
        t.send();
        t.hit(0, false, true, 112);
    });
    bad([](Case & t) {
        t.send();
        t.x.data = t.pool + 80;
        t.hit(0, false);
    });
    bad([](Case & t) {
        t.send();
        auto same = t.x;
        t.route.enter(t.pool + 96, 0, &t.g, nullptr, &same, &t.z, true);
    });
    bad([](Case & t) {
        t.name(1);
        t.hit(0);
    });
    bad([](Case & t) {
        t.send();
        t.g.ne[2] = 2;
        t.hit(1, false);
    });
    bad([](Case & t) {
        t.z.ne[1] = 16;
        t.send();
        t.hit(1, false);
    });
    bad([](Case & t) {
        t.send();
        t.hit(2, false);
    });
    bad([](Case & t) {
        t.q.type = GGML_TYPE_F16;
        t.hit(0);
    });
    bad([](Case & t) {
        t.q.data = t.pool + 1;
        t.hit(0);
    });
    bad([](Case & t) {
        t.q.nb[1] += 1;
        t.hit(0);
    });
    bad([](Case & t) { t.hit(-1); });
    bad([](Case & t) { t.hit(3); });
    for (int n : { 1, 16, 128, 256, 2047, 2049 }) {
        Case t;
        t.route.add(0);
        t.x.ne[1] = n;
        assert(t.hit(0).step == Step::Ignore);
        calls += t.calls;
    }
    for (auto s : { "", "blk.0.", "blk.00.attn_q.weight", "blk.0.attn_q.weight1", "blk.0.attn_q.bias",
                    "blk.-1.attn_q.weight", "blk.51.attn_q.weight", "blk.5.attn_q.weight", "blk.0.attn_k.weight",
                    "blk.0.attn_v.weight", "blk.0.attn_output.weight" }) {
        Case t;
        t.route.add(0);
        std::strcpy(t.q.name, s);
        assert(t.hit(0).step == Step::Ignore);
        calls += t.calls;
    }
    std::cout << "Validated " << calls << " callbacks, rejected " << denied << " invalid sequences\n";
}
