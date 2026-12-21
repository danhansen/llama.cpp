#pragma once
#include "down.cuh"
#include "route.h"

namespace glimmer::attention {
using namespace xavier_dla;
using std::string;
using std::to_string;
using std::vector;
constexpr int parts = Layout::slices, tiles = parts / 2, k = Layout::input_channels;
static_assert(parts == 2 * tiles && parts == Codes::slices);

// The gate and Q share the normalized activation. Partition K between the
// engines, two complete M=4096 partials on each. Do not materialize the
// destination ahead of the graph's own gate node, whose arena may alias
// intervening K/V or attention buffers.
static __global__ void gate_sum(Codes a, const float4 * peaks, float4 * out) {
    // A warp covers four adjacent tokens and eight groups of four rows.
    const int t                 = blockIdx.x * 16 + (threadIdx.x / 8) % 16;
    const int c                 = blockIdx.y * 16 + threadIdx.x / 128 * 8 + threadIdx.x % 8;
    const int i                 = ((c / 8) * count + t) * 8 + c % 8;
    out[t * (size_out / 4) + c] = dot(a, c, i, peaks[t]);
}

struct Work {
    Storage       in0{ size_t(tiles) * count * k }, in1{ size_t(tiles) * count * k };
    Bank          left{ count, size_out, tiles }, right{ count, size_out, tiles };
    Device<float> peak{ count * parts };
    Stream        pack, join;
    Event         ready;
    QueuePair &   queues;

    explicit Work(expand::Work & ffn) : queues(ffn.queues) {
        ensure(ffn.up.exec && ffn.gate.exec, "parent queues");
        left.peer  = ffn.up.exec;
        right.peer = ffn.gate.exec;
    }
};

struct Program {
    unsigned      id[2][tiles]{};
    Device<float> inverse, scale;
    Codes         chunks{};
    Event         begin;

    Program(Work & w, const string & stem, tegra_dla::ModuleQueue & queue) {
        auto gains = Assets::gains(stem + ".factor", width, .5f, 8.f);
        for (auto & v : gains) {
            v = 1.f / v;
        }
        inverse.upload(gains);
        vector<float> factors(parts * size_out);
        for (int j = 0; j < parts; j++) {
            auto s = Assets::gains(stem + "-P" + to_string(j) + ".dla.gain", size_out);
            std::copy(s.begin(), s.end(), factors.begin() + j * size_out);
            int    core = j / tiles, slot = j % tiles;
            auto & bank    = core ? w.right : w.left;
            id[core][slot] = bank.append(core, core ? w.in1 : w.in0, queue.take());
            chunks.x[j]    = reinterpret_cast<const char4 *>(bank.result.p + slot * count * size_out);
        }
        scale.upload(factors);
        for (int j = 0; j < parts; j++) {
            chunks.s[j] = reinterpret_cast<const float4 *>(scale.p + j * size_out);
        }
    }

    void start(Work & w, const float * x) {
        begin.wait(w.pack.s);
        native(dlaStreamAcquireExecTiles(w.pack.s, w.left.exec, id[0], tiles));
        native(dlaStreamAcquireExecTiles(w.pack.s, w.right.exec, id[1], tiles));
        pack_slices<k, parts, true, true><<<dim3(count, parts), 32 * ((k + 255) / 256), 0, w.pack.s>>>(
            reinterpret_cast<const float4 *>(x), reinterpret_cast<const float4 *>(inverse.p),
            reinterpret_cast<int2 *>(w.in0.p), reinterpret_cast<int2 *>(w.in1.p), w.peak.p, w.left.dep, w.right.dep);
        XAV_CUDA(cudaGetLastError());
    }

    void send(Work & w) {
        w.queues.submit("gate_limit", begin, w.pack, w.join, w.left.exec, w.right.exec);
        w.ready.record(w.join.s);
    }

    void consume(Work & w, cudaStream_t stream, float * out) {
        w.ready.wait(stream);
        gate_sum<<<dim3(count / 16, size_out / 64), 256, 0, stream>>>(
            chunks, reinterpret_cast<const float4 *>(w.peak.p), reinterpret_cast<float4 *>(out));
        XAV_CUDA(cudaGetLastError());
    }
};

// Keep the same scalar operation as the ggml CUDA sigmoid product. Reuse
// only the final destination, never a yet-to-be-live graph arena region.
static __device__ __forceinline__ float gated(float x, float g) {
    // Only this operation mirrors the fast math in the ggml sigmoid kernel.
    // The input pack and DLA partials keep their existing rounding rules.
    return __fdividef(1.f, 1.f + __expf(-g)) * x;
}

static __global__ void gate_product(Codes a, const float4 * peak, const float4 * input, float4 * out) {
    const int    t   = blockIdx.x * 16 + threadIdx.x / 8 % 16;
    const int    c   = blockIdx.y * 16 + threadIdx.x / 128 * 8 + threadIdx.x % 8;
    const int    idx = t * (size_out / 4) + c;
    const float4 x   = input[idx];
    const int    off = ((c / 8) * count + t) * 8 + c % 8;
    const float4 g   = dot(a, c, off, peak[t]);
    out[idx]         = { gated(x.x, g.x), gated(x.y, g.y), gated(x.z, g.z), gated(x.w, g.w) };
}

struct Network {
    Work                                         w;
    Route                                        route;
    std::array<std::unique_ptr<Program>, layers> units;
    int                                          fused = 0;

    Network(expand::Work & parent, const Assets & assets) : w(parent) {
        std::vector<tegra_dla::ModuleFile> names;
        for (int i = 0; i < layers; ++i) {
            route.add(i);
            for (int j = 0; j < parts; ++j) {
                names.push_back(assets.program(Assets::gate(i) + "-P" + to_string(j) + ".dla"));
            }
        }
        tegra_dla::ModuleQueue queue(std::move(names), Assets::readers, 2 * Assets::readers);
        for (int i = 0; i < layers; ++i) {
            units[i] = std::make_unique<Program>(w, assets.file(Assets::gate(i)), queue);
        }
        XAV_CUDA(cudaDeviceSynchronize());
    }

    int node(contract::Network & down,
             cudaStream_t        s,
             int                 phase,
             const ggml_tensor * a,
             const ggml_tensor * g,
             const ggml_tensor * x,
             ggml_tensor *       y) {
        auto visit = route.enter(s, phase, a, g, x, y, true);
        if (visit.step == Step::Ignore) {
            return down.node(s, phase, a, g, x, y);
        }
        if (phase == SM72_SPLIT_QUERY) {
            return visit.side;
        }
        auto & p = *units.at(visit.layer);
        if (visit.step == Step::Query) {
            if (phase == SM72_SPLIT_SUBMIT) {
                p.begin.record(s);
                p.start(w, static_cast<const float *>(x->data));
            } else {
                p.send(w);
            }
        } else if (phase == SM72_SPLIT_JOIN) {
            // When the product fusion declines, materialize the gate for
            // the ordinary sigmoid and multiply nodes in the main graph.
            p.consume(w, s, static_cast<float *>(y->data));
        }
        return visit.side;
    }

    bool product(cudaStream_t stream, ggml_tensor * mm, const ggml_tensor * a, ggml_tensor * dst) {
        auto *weight = mm->src[0], *x = mm->src[1];
        if (!weight || !x || x->ne[1] != count || weight->ne[0] != width || weight->ne[1] != size_out ||
            !matrix(a, GGML_TYPE_F32, size_out, count) || !matrix(dst, GGML_TYPE_F32, size_out, count)) {
            return false;
        }
        const auto visit = route.enter(stream, SM72_SPLIT_QUERY, weight, nullptr, x, mm, true);
        if (visit.step != Step::Gate || visit.side != size_out) {
            return false;
        }
        auto & p = *units.at(visit.layer);
        for (int phase : { SM72_SPLIT_SUBMIT, SM72_SPLIT_JOIN }) {
            auto v = route.enter(stream, phase, weight, nullptr, x, mm, true);
            ensure(v.step == visit.step && v.layer == visit.layer && v.side == visit.side, "product commit");
        }
        Region region("gate_consume");
        w.ready.wait(stream);
        gate_product<<<dim3(count / 16, size_out / 64), 256, 0, stream>>>(
            p.chunks, reinterpret_cast<const float4 *>(w.peak.p), static_cast<const float4 *>(a->data),
            static_cast<float4 *>(dst->data));
        XAV_CUDA(cudaGetLastError());
        ++fused;
        return true;
    }

    void finish() {
        route.complete(1);
        sync_pair(w.left.exec, w.right.exec);
        fused = 0;
    }
};
}  // namespace glimmer::attention
