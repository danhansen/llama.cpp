#pragma once
#include "expansion.cuh"
#include "gguf.h"

#include <numeric>

namespace glimmer::contract {
using namespace xavier_dla;
using std::ifstream;
using std::string;
using std::to_string;
using std::vector;
constexpr int H = Layout::intermediate, FF = Layout::hidden, P = Layout::down_slices, n = Layout::batch,
              m       = Layout::down_rows_per_core;
constexpr int guarded = Layout::protected_rows;
static_assert(guarded == 8 && H / P == Layout::input_channels);

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, j);
    }
    return v;
}

static __device__ __forceinline__ float dot4(float4 x, float4 w) {
    return x.x * w.x + x.y * w.y + x.z * w.z + x.w * w.w;
}

// Reserve a few large-norm rows in FP32. Accumulate disjoint K
// intervals as part of the pack. All inputs are already in registers.
template <int P>
static __global__ void distribute_down(const float *  xs,
                                       int2 *         out,
                                       float *        g,
                                       int            n,
                                       dlaResetView   a0,
                                       dlaResetView   a1,
                                       const float4 * rows,
                                       float *        partial) {
    const unsigned at = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
    dlaResetAt(a0, at);
    dlaResetAt(a1, at);
    constexpr int    K = H / P, nw = 8, words = (K + 2047) / 2048;
    __shared__ float mx[nw];
    const int        t = blockIdx.x, j = blockIdx.y;
    float4           val[words * 2];
    float            r = 0;
#pragma unroll
    for (int w = 0; w < words; ++w) {
        int    c = 8 * (threadIdx.x + 256 * w);
        float4 a = {}, b = {};
        if (c < K) {
            const auto * v = reinterpret_cast<const float4 *>(xs + t * H + j * K + c);
            a              = v[0];
            b              = v[1];
        }
        val[w * 2]     = a;
        val[w * 2 + 1] = b;
        r              = fmaxf(r, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        r              = fmaxf(r, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    }
    r = warp_max(r);
    if (!(threadIdx.x % 32)) {
        mx[threadIdx.x / 32] = r;
    }
    __syncthreads();
    const float peak = warp_max(threadIdx.x % 32 < nw ? mx[threadIdx.x % 32] : 0.f);
    if (!threadIdx.x) {
        g[t * P + j] = peak;
    }
    const float inv = peak > 0 ? 127.f / peak : 0.f;
#pragma unroll
    for (int w = 0; w < words; ++w) {
        int c = 8 * (threadIdx.x + 256 * w);
        if (c < K) {
            int i  = (((j * K + c) / 32) * n + t) * 4 + (c % 32) / 8;
            out[i] = make_int2(sm72_pack4_rn(val[w * 2], inv), sm72_pack4_rn(val[w * 2 + 1], inv));
        }
    }
    static_assert(H % P == 0 && K % 32 == 0 && words == 1);
    __shared__ float add[guarded][nw];
    const int        lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int r = 0; r < guarded; r++) {
        int   base = ((r * H + j * K) / 4 + threadIdx.x * 2);
        float q    = 0;
        if (threadIdx.x < K / 8) {
            q = dot4(val[0], __ldg(rows + base)) + dot4(val[1], __ldg(rows + base + 1));
        }
        q = warp_sum(q);
        if (!lane) {
            add[r][warp] = q;
        }
    }
    __syncthreads();
    if (warp < guarded) {
        float q = warp_sum(lane < nw ? add[warp][lane] : 0.f);
        if (!lane) {
            partial[(t * guarded + warp) * P + j] = q;
        }
    }
}

template <int P> static __global__ void exact_down(float * out, int pitch, const int * index, const float * partial) {
    const int t = blockIdx.x * 16 + threadIdx.x / 8, r = threadIdx.x % 8;
    float     z = 0;
#pragma unroll
    for (int j = 0; j < P; j++) {
        z += partial[(t * guarded + r) * P + j];
    }
    out[t * pitch + index[r]] = z;
}

template <int P>
static __global__ void reduce_down(const char4 *  a,
                                   const char4 *  b,
                                   const float4 * gain,
                                   const float *  peaks,
                                   float4 *       answer,
                                   int            n,
                                   int            m,
                                   int            pitch) {
    const int t    = blockIdx.x * 16 + (threadIdx.x / 8) % 16;
    const int c    = blockIdx.y * 16 + threadIdx.x / 128 * 8 + threadIdx.x % 8;
    const int i    = ((c / 8) * n + t) * 8 + c % 8;
    const int core = blockIdx.z;
    float4    q    = {};
#pragma unroll
    for (int j = 0; j < P; j++) {
        const float p = peaks[t * P + j];
        const auto  x = (core ? b : a)[i + j * n * (m / 4)];
        const auto  f = gain[(core * P + j) * (m / 4) + c];
        q.x += x.x * f.x * p;
        q.y += x.y * f.y * p;
        q.z += x.z * f.z * p;
        q.w += x.w * f.w * p;
    }
    answer[t * (pitch / 4) + core * m / 4 + c] = q;
}

inline size_t offset(const gguf_context * info, int il) {
    string name = "blk." + to_string(il) + ".ffn_down.weight";
    int    i    = gguf_find_tensor(info, name.c_str());
    check(i >= 0 && gguf_get_tensor_type(info, i) == GGML_TYPE_Q4_K, "down weight format");
    const auto * ne = gguf_get_tensor_ne(info, i);
    check(ne[0] == H && ne[1] == FF && ne[2] == 1 && ne[3] == 1 &&
              gguf_get_tensor_size(info, i) == FF * ggml_row_size(GGML_TYPE_Q4_K, H),
          "down weight shape");
    return gguf_get_data_offset(info) + gguf_get_tensor_offset(info, i);
}

struct Slots {
    Storage       input{ size_t(n) * H };
    Bank          left{ n, m, P }, right{ n, m, P };
    Device<float> peak{ n * P }, partials{ n * P * guarded };
    Stream        pack, join;
    Event         done;
    QueuePair &   queues;

    explicit Slots(expand::Work & parent) : queues(parent.queues) {
        check(parent.up.exec && parent.gate.exec, "expansion executions");
        left.peer  = parent.up.exec;
        right.peer = parent.gate.exec;
    }
};

struct Tile {
    unsigned      id[2][P]{};
    Device<float> gain, protected_weights;
    Device<int>   protected_index;
    Event         t0;

    Tile(Slots &                  w,
         int                      il,
         const string &           stem,
         tegra_dla::ModuleQueue & loader,
         const gguf_context *     info,
         ifstream &               model) {
        vector<float> scales(2 * P * m);
        for (int j = 0; j < P; j++) {
            const string base = stem + "-" + to_string(j) + "-";
            for (int core = 0; core < 2; core++) {
                auto v = Assets::gains(base + to_string(core) + ".dla.gain", m);
                std::copy(v.begin(), v.end(), scales.begin() + (core * P + j) * m);
            }
            auto a       = loader.take();
            auto b       = loader.take();
            auto install = [&](unsigned core) {
                if (!core) {
                    id[0][j] = w.left.append(0, w.input, std::move(a));
                } else {
                    id[1][j] = w.right.append(1, w.input, std::move(b));
                }
            };
            if (w.left.exec && w.right.exec) {
                w.queues.worker.run(install);
            } else {
                install(0);
                install(1);
            }
        }
        gain.upload(scales);

        // Retain the highest energy output rows at full activation
        // precision. Derive the indices only from this layer's scales.
        vector<int>  chosen;
        const int    width  = 2 * m;
        const size_t stride = ggml_row_size(GGML_TYPE_Q4_K, H);
        const size_t start  = offset(info, il);
        vector<char> bytes(stride);
        chosen.resize(width);
        std::iota(chosen.begin(), chosen.end(), 0);
        vector<double> energy(width, 0);
        for (int i = 0; i < width; i++) {
            for (int j = 0; j < P; j++) {
                double v = scales[(i / m * P + j) * m + i % m];
                energy[i] += v * v;
            }
        }
        std::partial_sort(chosen.begin(), chosen.begin() + guarded, chosen.end(),
                          [&](int x, int y) { return energy[x] != energy[y] ? energy[x] > energy[y] : x < y; });
        chosen.resize(guarded);
        vector<float> selected(guarded * H);
        for (int j = 0; j < guarded; j++) {
            const int row = chosen[j] + FF - width;
            model.seekg(start + row * stride);
            check(bool(model.read(bytes.data(), stride)), "GGUF protected weight");
            ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(bytes.data(), &selected[j * H], H);
        }
        protected_index.upload(chosen);
        protected_weights.upload(selected);
    }

    void start(Slots & w, const float * x) {
        t0.wait(w.pack.s);
        native(dlaStreamAcquireExecTiles(w.pack.s, w.left.exec, id[0], P));
        native(dlaStreamAcquireExecTiles(w.pack.s, w.right.exec, id[1], P));
        distribute_down<P><<<dim3(n, P), 256, 0, w.pack.s>>>(
            x, reinterpret_cast<int2 *>(w.input.p), w.peak.p, n, w.left.dep, w.right.dep,
            reinterpret_cast<const float4 *>(protected_weights.p), w.partials.p);
        XAV_CUDA(cudaGetLastError());
    }

    void finish(Slots & w, cudaStream_t s, float * out) {
        w.queues.submit("down_limit", t0, w.pack, w.join, w.left.exec, w.right.exec);
        auto * target = out + FF - 2 * m;
        reduce_down<P><<<dim3(n / 16, m / 64, 2), 256, 0, w.join.s>>>(
            reinterpret_cast<const char4 *>(w.left.result.p), reinterpret_cast<const char4 *>(w.right.result.p),
            reinterpret_cast<const float4 *>(gain.p), w.peak.p, reinterpret_cast<float4 *>(target), n, m, FF);
        XAV_CUDA(cudaGetLastError());
        exact_down<P><<<n / 16, 128, 0, w.join.s>>>(target, FF, protected_index.p, w.partials.p);
        XAV_CUDA(cudaGetLastError());
        w.done.record(w.join.s);
        w.done.wait(s);
    }
};

struct Network : Projection<Tile> {
    Slots w;

    Network(expand::Work & parent, const Assets & assets) : w(parent) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> info(
            gguf_init_from_file(assets.model.c_str(), { true, nullptr }), gguf_free);
        ifstream model(assets.model, std::ios::binary);
        check(model && info, "down weights");
        order.assign(Layout::down_layers.begin(), Layout::down_layers.end());
        auto files = Programs(assets, order, Assets::down, P, false).load();
        for (int layer : order) {
            programs[layer] =
                std::make_unique<Tile>(w, layer, assets.file(Assets::down(layer)), files, info.get(), model);
        }
        XAV_CUDA(cudaDeviceSynchronize());
    }

    int node(cudaStream_t        stream,
             int                 stage,
             const ggml_tensor * a,
             const ggml_tensor * g,
             const ggml_tensor * x,
             ggml_tensor *       y) {
        if (g) {
            return 0;
        }
        return run(w, stream, stage, a, g, x, y, ".ffn_down.weight", H, FF, 2 * m);
    }

    void finish() { finish_graph(w.left.exec, w.right.exec); }
};
}  // namespace glimmer::contract
