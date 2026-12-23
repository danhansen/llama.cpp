#pragma once
#include "projection.cuh"

namespace glimmer::expand {
using namespace xavier_dla;
using std::string;
using std::to_string;
constexpr int H = Layout::hidden, FF = Layout::intermediate, P = Layout::slices, K = Layout::input_channels;
constexpr int m = Layout::expansion_rows;

static __device__ __forceinline__ float glu(float u, float g) {
    return u * (g / (1.f + expf(-g)));
}

static __global__ void reduce_glu(Codes a, Codes b, const float4 * gain, float4 * answer, int n, int pitch) {
    // A warp consumes four contiguous 32-byte pixels. Keep 16 tokens
    // with the same channel groups in one block for row-scale reuse.
    const int    t    = blockIdx.x * 16 + (threadIdx.x / 8) % 16;
    const int    c    = blockIdx.y * 16 + threadIdx.x / 128 * 8 + threadIdx.x % 8;
    const int    i    = ((c / 8) * n + t) * 8 + c % 8;
    const float4 peak = gain[t];
    const auto   u = dot(a, c, i, peak), g = dot(b, c, i, peak);
    answer[t * (pitch / 4) + c] = make_float4(glu(u.x, g.x), glu(u.y, g.y), glu(u.z, g.z), glu(u.w, g.w));
}

struct Work {
    const int     n;
    Storage       input{ size_t(n) * K * P };
    Bank          up{ n, m, P }, gate{ n, m, P };
    Device<float> peak{ n * P };
    Stream        pack, join;
    Event         done;
    QueuePair     queues;

    Work(int tokens, Work * parent) : n(tokens) {
        if (parent) {
            up.peer   = parent->up.exec;
            gate.peer = parent->gate.exec;
        }
    }
};

struct Item {
    unsigned      ids[2][P]{};
    Device<float> su[P], sg[P];
    Codes         a{}, b{};
    Event         t0;

    Item(Work & w, tegra_dla::ModuleQueue & loader, const string & stem) {
        for (int j = 0; j < P; j++) {
            const string root = stem + "-" + to_string(j) + "-";
            su[j].upload(Assets::gains(root + "up.dla.gain", m));
            sg[j].upload(Assets::gains(root + "gate.dla.gain", m));
            auto       left        = loader.take();
            auto       right       = loader.take();
            const bool initialized = w.up.exec && w.gate.exec;
            auto       install     = [&](unsigned core) {
                if (core == 0) {
                    ids[0][j] = w.up.append(0, w.input, std::move(left));
                }
                if (core == 1) {
                    ids[1][j] = w.gate.append(1, w.input, std::move(right));
                }
            };
            // Serialize creation and shared input pinning, then allow the
            // existing owners to copy and pin only their private images.
            if (initialized) {
                w.queues.worker.run(install);
            } else {
                install(0);
                install(1);
            }
            a.x[j] = reinterpret_cast<const char4 *>(w.up.result.p + size_t(j) * w.n * m);
            b.x[j] = reinterpret_cast<const char4 *>(w.gate.result.p + size_t(j) * w.n * m);
            a.s[j] = reinterpret_cast<const float4 *>(su[j].p);
            b.s[j] = reinterpret_cast<const float4 *>(sg[j].p);
        }
    }

    void start(Work & w, const float * input) {
        t0.wait(w.pack.s);
        native(dlaStreamAcquireExecTiles(w.pack.s, w.up.exec, ids[0], P));
        native(dlaStreamAcquireExecTiles(w.pack.s, w.gate.exec, ids[1], P));
        pack_slices<K, P, false, false><<<dim3(w.n, P), 32 * ((K + 255) / 256), 0, w.pack.s>>>(
            reinterpret_cast<const float4 *>(input), nullptr, reinterpret_cast<int2 *>(w.input.p), nullptr, w.peak.p,
            w.up.dep, w.gate.dep);
        XAV_CUDA(cudaGetLastError());
    }

    void finish(Work & w, cudaStream_t main, float * out) {
        w.queues.submit("expansion_limit", t0, w.pack, w.join, w.up.exec, w.gate.exec);
        reduce_glu<<<dim3(w.n / 16, m / 64), 256, 0, w.join.s>>>(a, b, reinterpret_cast<const float4 *>(w.peak.p),
                                                                 reinterpret_cast<float4 *>(out + FF - m), w.n, FF);
        XAV_CUDA(cudaGetLastError());
        w.done.record(w.join.s);
        w.done.wait(main);
    }
};

struct Session : Projection<Item> {
    Work w;

    explicit Session(const Assets & assets, Work * parent = nullptr, size_t limit = 0) :
        w(parent ? ShortExpansion::batch : Layout::batch, parent) {
        order = assets.expansion_layers;
        if (limit && limit < order.size()) {
            order.resize(limit);
        }
        auto stem = [&](int layer) { return Assets::expansion(layer, w.n); };
        auto files = Programs(assets, order, stem, P, true).load();
        for (int layer : order) {
            programs[layer] = std::make_unique<Item>(w, files, assets.file(stem(layer)));
        }
        XAV_CUDA(cudaDeviceSynchronize());
    }

    int on_node(cudaStream_t        s,
                int                 phase,
                const ggml_tensor * up,
                const ggml_tensor * gate,
                const ggml_tensor * x,
                ggml_tensor *       y) {
        if (!gate) {
            return 0;
        }
        return run(w, s, phase, up, gate, x, y, ".ffn_up.weight", H, FF, m, w.n);
    }

    void finish() { finish_graph(w.up.exec, w.gate.exec); }
};
}  // namespace glimmer::expand
