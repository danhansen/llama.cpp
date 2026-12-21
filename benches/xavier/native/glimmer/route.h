#pragma once
// Shape and transaction checks for one uncaptured model on one CUDA stream.
// The dense callback calls phase 0 to query a plan. It can decline to
// commit the plan. Only phase 1 begins work, and phase 2 must match it.
#include "graph.h"
#include "layout.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer::attention {
constexpr int width = Layout::hidden, size_out = Layout::attention, count = Layout::batch, layers = Layout::blocks;

inline void ensure(bool b, const char * msg) {
    if (!b) {
        throw std::runtime_error(msg);
    }
}
enum class Step { Ignore, Query, Gate };

struct Visit {
    Step step;
    int  layer;
    int  side;
};

class Route {
    enum class State { Free, EmittingQuery, AwaitGate, EmittingGate };
    State                    state      = State::Free;
    const ggml_tensor *      activation = nullptr, *weight = nullptr, *dst = nullptr;
    const void *             base = nullptr, *stream = nullptr, *data = nullptr;
    bool                     committed = false;
    std::array<bool, layers> enabled{};
    int                      current = 0;
    std::vector<int>         order;

    static int slot(const char * s, Step & what) {
        if (!s) {
            return -1;
        }
        int layer = xavier_dla::block_id(s, ".attn_q.weight", layers);
        if (layer >= 0) {
            what = Step::Query;
            return layer;
        }
        layer = xavier_dla::block_id(s, ".attn_gate.weight", layers);
        if (layer >= 0) {
            what = Step::Gate;
        }
        return layer;
    }
  public:
    void add(int i) {
        ensure(i >= 0 && i < layers && (order.empty() || order.back() < i) && state == State::Free && !current,
               "gate order");
        enabled[i] = true;
        order.push_back(i);
    }

    Visit enter(const void *        s,
                int                 phase,
                const ggml_tensor * w,
                const ggml_tensor * g,
                const ggml_tensor * x,
                ggml_tensor *       y,
                bool                replace) {
        constexpr Visit pass{ Step::Ignore, -1, 0 };
        if (g || !w || !x || !y || x->ne[1] != count) {
            return pass;
        }
        Step      step = Step::Ignore;
        const int i    = slot(w->name, step);
        if (i < 0 || !enabled[i]) {
            return pass;
        }
        ensure(phase >= 0 && phase <= 2 && xavier_dla::matrix(w, GGML_TYPE_Q4_K, width, size_out) &&
                   xavier_dla::matrix(x, GGML_TYPE_F32, width, count) &&
                   xavier_dla::matrix(y, GGML_TYPE_F32, size_out, count),
               "gate geometry");
        ensure(order[current % order.size()] == i, "wrong attention layer");
        const bool q = step == Step::Query;
        if (!q || phase == 2) {
            ensure(activation == x && base == x->data && s == stream && replace == committed, "wrong gate producer");
        }
        if (phase < 2) {
            ensure(state == (q ? State::Free : State::AwaitGate), "duplicate or missing producer");
            if (phase == 1) {
                if (q) {
                    activation = x;
                    base       = x->data;
                    stream     = s;
                    committed  = replace;
                }
                weight = w;
                dst    = y;
                data   = y->data;
                state  = q ? State::EmittingQuery : State::EmittingGate;
            }
        } else {
            ensure(
                state == (q ? State::EmittingQuery : State::EmittingGate) && w == weight && y == dst && data == y->data,
                "inconsistent attention commit");
            state  = q ? State::AwaitGate : State::Free;
            weight = dst = nullptr;
            data         = nullptr;
            if (!q) {
                activation = nullptr;
                stream = base = nullptr;
                committed     = false;
                ++current;
            }
        }
        return { step, i, (!q && replace) ? size_out : 0 };
    }

    void complete(int groups) {
        ensure(groups > 0 && !order.empty() && current == groups * int(order.size()) && state == State::Free &&
                   !activation && !dst && !base && !stream,
               "unmatched attention gate");
        current = 0;
    }
};
}  // namespace glimmer::attention
