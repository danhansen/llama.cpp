// Complete packed Q4_K feed-forward step. Use cooperative launch and
// occupancy-limited grids, never a software barrier on an oversized grid.
#pragma once

struct ffn_inputs {
    const uint4 * up;
    const uint4 * gate;
    const uint4 * down;
    const float4 * input;
    float * intermediate;
    float * output;
    sm72_dense_inputs * first;
    sm72_dense_inputs * second;
    int hidden, expanded, n;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
template<bool Paired>
static __device__ __forceinline__ void ffn_projection(ffn_inputs v, int tile) {
    constexpr int sides = Paired ? 2 : 1;
    const int lane = threadIdx.x, g = lane/4, p = lane%4;
    const int m = Paired ? v.expanded : v.hidden;
    const int blocks = (Paired ? v.hidden : v.expanded)/256;
    const uint4 * tables[sides];
    tables[0] = Paired ? v.up : v.down;
    if constexpr (Paired) {
        tables[1] = v.gate;
    }
    float res[sides][8] = {};
    sm72_q4_accumulate<sides>(tables, Paired ? v.first : v.second, tile, blocks, res);
    float * dst = Paired ? v.intermediate : v.output;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = 2*p + 8*(i/4) + i%2;
        if (col < v.n) {
            float value = res[0][i];
            if constexpr (Paired) {
                value *= ggml_cuda_op_silu_single(res[1][i]);
            }
            dst[col*m + tile*16 + g + 8*((i/2)%2)] = value;
        }
    }
}
#endif

// Each warp packs one input column and quantization block. Full resident
// tables never read group sums. The single 256-element sum stays live.
static __global__ void ffn_pack(const float4 * src, sm72_dense_inputs * dst, int blocks, int n) {
    sm72_pack_warp<32, false>(src, dst, blocks, n, blockIdx.x, blockIdx.y*4 + threadIdx.y);
}

template<int Warps, int Residency>
static __global__ void __launch_bounds__(32*Warps, Residency) ffn_grid(ffn_inputs v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    auto grid = cooperative_groups::this_grid();
    const int id = blockIdx.x*Warps + threadIdx.y;
    const int step = gridDim.x*Warps;
    const int in = v.hidden/256, out = v.expanded/256;
    for (int i = id; i < 16*in; i += step) {
        sm72_pack_warp<32, false>(v.input, v.first, in, v.n, i/16, i%16);
    }
    grid.sync();
    for (int t = id; t < v.expanded/16; t += step) {
        ffn_projection<true>(v, t);
    }
    grid.sync();
    for (int i = id; i < 16*out; i += step) {
        sm72_pack_warp<32, false>(reinterpret_cast<const float4 *>(v.intermediate), v.second, out, v.n, i/16, i%16);
    }
    grid.sync();
    for (int t = id; t < v.hidden/16; t += step) {
        ffn_projection<false>(v, t);
    }
#endif
}

struct ffn_case {
    const void * fn;
    int warps, residency;
};

template<int W, int R>
ffn_case cooperative_ffn() {
    return {reinterpret_cast<const void *>(ffn_grid<W,R>), W, R};
}

static void ffn_graph(ffn_inputs & v, ffn_case method, const shape & down, cudaStream_t stream, int grid) {
    if (method.fn) {
        void * params[] = { &v };
        CUDA_SAFE(cudaLaunchCooperativeKernel(method.fn, dim3(grid), dim3(32,method.warps), params, 0, stream));
        return;
    }
    auto pack = [&](const float4 * src, sm72_dense_inputs * x, int blocks) {
        if (method.warps) {
            ffn_pack<<<dim3(blocks,4), dim3(32,4), 0, stream>>>(src, x, blocks, v.n);
        } else {
            sm72_dense_pack<32><<<dim3(blocks,4), dim3(32,4), 0, stream>>>(src, x, blocks, v.n);
        }
    };
    pack(v.input, v.first, v.hidden/256);
    sm72_pair_q4<2,6,0><<<v.expanded/32, dim3(32,2), 0, stream>>>(
        v.up, v.gate, v.first, v.intermediate, v.hidden/256, v.expanded, v.n);
    pack(reinterpret_cast<const float4 *>(v.intermediate), v.second, v.expanded/256);
    sm72_tile_q4<4,5,15,1,1,0,-1><<<v.hidden/64, dim3(32,4), 0, stream>>>(
        down.w, v.down, v.second, v.output, v.expanded/256, v.hidden, v.n);
}

// Capture once per schedule and width. Replay with zeros, then restore
// the signed inputs. Poisoning every workspace detects stale graph reads.
static void grid_sweep(measurement & r, gguf_context * meta, std::ifstream & model, int layer, bool reverse, bool even) {
    int supported = 0, sms = 0;
    CUDA_SAFE(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, 0));
    CUDA_SAFE(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    check(supported && sms > 0, "device lacks CUDA cooperative launch");

    shape up(r, meta, model, layer, "ffn_up", reverse);
    up.prepare<15,1,0>("up", false);
    shape gate(r, meta, model, layer, "ffn_gate", reverse);
    gate.prepare<15,1,0>("gate", false);
    shape down(r, meta, model, layer, "ffn_down", reverse);
    down.prepare<15,1,0>("down", false);
    check(up.m == gate.m && up.k == gate.k && down.m == up.k && down.k == up.m &&
          up.m%256 == 0 && up.k%256 == 0 && size_t(up.nb+down.nb)*sizeof(sm72_dense_inputs) <= (32u<<20),
          "FFN dimensions");
    ffn_inputs v{up.table, gate.table, down.table, static_cast<const float4 *>(r.b),
                 gate.y, static_cast<float *>(r.c), gate.act, gate.act+up.nb, up.k, up.m, 16};
    const size_t middle = size_t(v.expanded)*16, final = size_t(v.hidden)*16;
    // Independent oracle for up, gate and down. The input allocation is
    // shared between shape constructors, so restore it before each test.
    CUDA_SAFE(cudaMemcpy(v.intermediate, up.expected.data(), middle*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_SAFE(cudaMemcpy(gate.ref, gate.expected.data(), middle*sizeof(float), cudaMemcpyHostToDevice));
    pair_reference<<<(middle+255)/256,256>>>(v.intermediate, gate.ref, middle);
    // Packing can hide a changed activation. Retain the independent
    // pre-quantization reference as well as the down projection.
    std::vector<float> activated(middle);
    CUDA_SAFE(cudaMemcpy(activated.data(), v.intermediate, middle*sizeof(float), cudaMemcpyDeviceToHost));
    check(std::all_of(activated.begin(), activated.end(), [](float x) { return std::isfinite(x); }),
          "nonfinite SwiGLU");
    sm72_dense_pack<32><<<dim3(down.nb,4),dim3(32,4)>>>(
        reinterpret_cast<const float4 *>(v.intermediate), down.act, down.nb, 16);
    down.original(v.output);
    std::vector<float> oracle(final), observed;
    CUDA_SAFE(cudaMemcpy(oracle.data(), v.output, final*sizeof(float), cudaMemcpyDeviceToHost));
    check(std::all_of(oracle.begin(), oracle.end(), [](float x) { return std::isfinite(x); }) &&
          std::count(oracle.begin(), oracle.end(), 0.0f) < final/2, "degenerate FFN");

    cudaStream_t stream;
    CUDA_SAFE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const ffn_case trials[] = {
        { nullptr, 1, 0 }, cooperative_ffn<2,6>(), cooperative_ffn<2,8>(),
        cooperative_ffn<4,3>(), cooperative_ffn<4,4>(),
        even ? cooperative_ffn<1,13>() : cooperative_ffn<4,5>(),
        even ? cooperative_ffn<13,1>() : cooperative_ffn<8,2>()
    };
    constexpr int count = sizeof(trials)/sizeof(*trials);
    int checks = 0;
    for (int n : {16, 4, 13}) {
        v.n = n;
        auto test = [&](std::string label, ffn_case trial) {
            int grid = 0;
            if (trial.fn) {
                int per_sm = 0;
                cudaFuncAttributes attr{};
                CUDA_SAFE(cudaFuncGetAttributes(&attr, trial.fn));
                CUDA_SAFE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, trial.fn, 32*trial.warps, 0));
                check(per_sm > 0, "cooperative residency");
                grid = per_sm*sms;
                if (even) {
                    // Each warp handles one 16-channel tile or one 256-value
                    // quantization block for a single row of a 16-row pack.
                    // Never round up beyond the simultaneous residency bound.
                    while (grid > 0 && ((v.hidden/16) % (grid*trial.warps) ||
                                       (v.expanded/16) % (grid*trial.warps))) {
                        --grid;
                    }
                    check(grid > 0, "cannot evenly divide FFN tile counts");
                }
                label = "grid_w"+std::to_string(trial.warps)+"r"+std::to_string(trial.residency);
                if (n == 16) {
                    fprintf(stderr, "resident %s sms=%d grid=%d registers=%d local=%zu\n",
                            label.c_str(), sms, grid, attr.numRegs, attr.localSizeBytes);
                }
            }
            label += down.suffix;
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_SAFE(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            ffn_graph(v, trial, down, stream, grid);
            CUDA_SAFE(cudaStreamEndCapture(stream, &graph));
            CUDA_SAFE(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            auto launch = [&] { CUDA_SAFE(cudaGraphLaunch(exec, nullptr)); };
            for (bool zero : {false, true, false}) {
                if (zero) {
                    CUDA_SAFE(cudaMemset(r.b, 0, final*sizeof(float)));
                } else {
                    init_vector<<<(final+255)/256,256>>>(static_cast<float *>(r.b), final, v.hidden);
                }
                CUDA_SAFE(cudaMemset(v.output, 0xff, final*sizeof(float)));
                CUDA_SAFE(cudaMemset(v.intermediate, 0xff, middle*sizeof(float)));
                CUDA_SAFE(cudaMemset(v.first, 0xff, (up.nb+down.nb)*sizeof(sm72_dense_inputs)));
                launch();
                check_projection(label, "swiglu", v.intermediate, activated, observed, v.expanded, n, zero);
                check_projection(label, "down", v.output, oracle, observed, v.hidden, n, zero);
                ++checks;
            }
            if (n == 16) {
                // Report the three logical matrices and their packed tables.
                r.measure(label, v.expanded, v.hidden, n, 3*up.work, 3.*up.m*up.nb*136, launch);
            }
            CUDA_SAFE(cudaGraphExecDestroy(exec));
            CUDA_SAFE(cudaGraphDestroy(graph));
        };
        test("graph_before", {nullptr,0,0});
        for (int i = 0; i < count; ++i) {
            test("compact", trials[reverse ? count-i-1 : i]);
        }
        test("graph_after", {nullptr,0,0});
    }
    CUDA_SAFE(cudaStreamDestroy(stream));
    check(checks == 9*(count+2), "graph check count");
    fprintf(stderr, "confirmed %s checked=%d\n", down.suffix.c_str(), checks);
}
