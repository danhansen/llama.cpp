// Opt-in single-stream Glimmer prefill provider for the two Xavier DLAs.
// No CUDA or DLA work is started during registration or graph matching.
#include "attention.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace glimmer {
namespace {
using xavier_dla::check;

std::atomic_flag active = ATOMIC_FLAG_INIT;

struct Lease {
    Lease() { check(!active.test_and_set(std::memory_order_acq_rel), "one DLA submission thread only"); }

    Lease(const Lease &) = delete;

    ~Lease() { active.clear(std::memory_order_release); }
};

struct State {
    Lease              lease;
    cudaStream_t       owner;
    expand::Session    expansion;
    contract::Network  contraction;
    attention::Network gates;
    bool               entered = false;

    State(const Assets & assets, cudaStream_t s) :
        owner(s),
        expansion(assets),
        contraction(expansion.w, assets),
        gates(expansion.w, assets) {}
};

thread_local std::unique_ptr<State> live;

// No exception can cross the backend callback boundary. Never replay a
// partially submitted layer, as both the GPU and DLA own its output.
[[noreturn]] static void fatal(const char * s) {
    std::fprintf(stderr, "Glimmer DLA transaction failed: %s\n", s);
    std::abort();
}

template <class F> auto dispatch(F f) noexcept {
    try {
        check(live && live->entered, "no active DLA graph");
        return f(*live);
    } catch (const std::exception & e) {
        fatal(e.what());
    } catch (...) {
        fatal("unknown DLA callback failure");
    }
}

static int expansion(cudaStream_t        s,
                     int                 phase,
                     const ggml_tensor * w,
                     const ggml_tensor * g,
                     const ggml_tensor * x,
                     ggml_tensor *       y) {
    return dispatch([&](State & state) { return state.expansion.on_node(s, phase, w, g, x, y); });
}

static int projection(cudaStream_t        s,
                      int                 phase,
                      const ggml_tensor * w,
                      const ggml_tensor * g,
                      const ggml_tensor * x,
                      ggml_tensor *       y) {
    return dispatch([&](State & state) { return state.gates.node(state.contraction, s, phase, w, g, x, y); });
}

static bool product(cudaStream_t s, ggml_tensor * mm, const ggml_tensor * x, ggml_tensor * y) {
    return dispatch([&](State & state) { return state.gates.product(s, mm, x, y); });
}

static bool ready(const ggml_cgraph * g, const xavier_dla::Candidate & op) {
    if (op.kind == xavier_dla::Kind::Expansion) {
        static const int count = Assets::expansion_count();
        if (!Layout::has_expansion(op.layer, count)) {
            return true;
        }
        return sm72_provider_can_fuse(g, op.index, op.output, op.gate);
    }
    if (op.kind == xavier_dla::Kind::Contraction && !Layout::has_contraction(op.layer)) {
        return true;
    }
    return sm72_provider_can_split(op.output, nullptr, nullptr);
}

static int begin(ggml_cgraph * g, cudaStream_t stream, sm72_provider_plans & plans) {
    static const char * root = std::getenv("LLAMA_XAVIER_GLIMMER_DLA");
    if (!root || !*root || !g ||
        !xavier_dla::matches_graph<Layout>(ggml_graph_n_nodes(g), [g](int i) { return ggml_graph_node(g, i); },
                                           [g](const auto & op) { return ready(g, op); })) {
        return 0;
    }
    if (!Layout::prepare_gpu(plans)) {
        return 0;
    }
    if (!live) {
        live = std::make_unique<State>(Assets(root), stream);
        std::fprintf(stderr, "Glimmer DLA bank ready: %zu expansion, %zu contraction, %d attention layers\n",
                     live->expansion.order.size(), live->contraction.order.size(), Layout::blocks);
    }
    check(!live->entered && live->owner == stream, "DLA stream ownership");
    live->entered = true;
    sm72_swiglu_register(expansion);
    sm72_projection_register(projection);
    sm72_product_register(product);
    return 1;
}
}  // namespace
}  // namespace glimmer

extern "C" const char * sm72_provider_name() {
    return "glimmer-dla-v1";
}

extern "C" int sm72_provider_start(ggml_cgraph * g, cudaStream_t stream, sm72_provider_plans & plans) try {
    return glimmer::begin(g, stream, plans);
} catch (const std::exception & e) {
    std::fprintf(stderr, "Glimmer DLA setup failed: %s\n", e.what());
    return -1;
} catch (...) {
    return -1;
}

extern "C" void sm72_provider_end(int plan, cudaStream_t stream) {
    glimmer::dispatch([&](glimmer::State & state) {
        xavier_dla::check(plan == 1 && state.owner == stream, "DLA transaction mismatch");
        sm72_swiglu_register(nullptr);
        sm72_projection_register(nullptr);
        sm72_product_register(nullptr);
        const int fused = state.gates.fused;
        state.gates.finish();
        state.expansion.finish();
        state.contraction.finish();
        state.expansion.w.queues.clear();
        state.entered           = false;
        static const bool trace = std::getenv("LLAMA_XAVIER_DLA_TRACE") != nullptr;
        if (trace) {
            std::fprintf(stderr, "Glimmer DLA batch %d: %zu expansion, %zu contraction, %d gates fused\n",
                         glimmer::Layout::batch, state.expansion.order.size(), state.contraction.order.size(), fused);
        }
    });
}
