// A table is consumed once per output tile. The same activations feed
// hundreds of different tiles. Change only the policy for code loads.
// Compare coefficient loads, dot products and accumulation unmodified.
template<int Cache, int Ahead>
struct weight_reader {
    __device__ __forceinline__ uint4 operator()(const uint4 * p, int left) const {
        if constexpr (Ahead) {
            if (left > Ahead) {
                const uint4 * next = p + Ahead*sm72_t_size<15>::words;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(next));
            }
        }
        if constexpr (Cache == 1) return __ldcg(p);
        if constexpr (Cache == 2) return __ldcs(p);
        if constexpr (Cache == 3) return __ldca(p);
        if constexpr (Cache == 4) return __ldg(p);
        return *p;
    }
};

template<int Matrices, int Cache, int Ahead>
static __global__ void __launch_bounds__(Matrices == 2 ? 64 : 128, Matrices == 2 ? 6 : 5)
weight_read_probe(const uint4 * __restrict__ a, const uint4 * __restrict__ b,
                  const sm72_dense_inputs * __restrict__ x, float * __restrict__ y,
                  int blocks, int m, int n) {
    const int lane = threadIdx.x;
    constexpr int warps = Matrices == 2 ? 2 : 4;
    const int tile = blockIdx.x*warps + threadIdx.y;
    const uint4 * tables[Matrices];
    tables[0] = a;
    if constexpr (Matrices == 2) tables[1] = b;
    float accum[Matrices][8] = {};
    sm72_q4_accumulate<Matrices>(tables, x, tile, blocks, accum, weight_reader<Cache, Ahead>{});
    if constexpr (Matrices == 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            accum[0][i] = ggml_cuda_op_silu_single(accum[1][i])*accum[0][i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = 2*(lane%4) + 8*(i/4) + i%2;
        if (col < n) {
            const int row = tile*16 + lane/4 + 8*((i/2)%2);
            y[col*m + row] = accum[0][i];
        }
    }
}

struct cache_trial {
    const char * label;
    void (*launch)(const shape &, const shape *);
};

template<int Matrices, int Cache, int Ahead = 0>
constexpr cache_trial make_cache_trial(const char * label) {
    return { label, [](const shape & s, const shape * up) {
        constexpr int warps = Matrices == 2 ? 2 : 4;
        weight_read_probe<Matrices, Cache, Ahead><<<s.m/(16*warps), dim3(32,warps)>>>(
            up ? up->table : s.table, up ? s.table : nullptr, s.act, s.y, s.nb, s.m, s.n);
    }};
}

template<int Matrices>
static void cache_sweep(shape & s, const shape * up, bool reverse) {
    check((up != nullptr) == (Matrices == 2), "cache table count");
    if (up) {
        check(up->m == s.m && up->k == s.k, "pair shape");
        const size_t bytes = size_t(s.m)*16*sizeof(float);
        CUDA_SAFE(cudaMemcpy(s.y, up->expected.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_SAFE(cudaMemcpy(s.ref, s.expected.data(), bytes, cudaMemcpyHostToDevice));
        pair_reference<<<(16*s.m+255)/256,256>>>(s.y, s.ref, 16*s.m);
        CUDA_SAFE(cudaMemcpy(s.expected.data(), s.y, bytes, cudaMemcpyDeviceToHost));
    }
    static constexpr cache_trial trials[] = {
        make_cache_trial<Matrices,0>("ordinary"),
        make_cache_trial<Matrices,1>("global"),
        make_cache_trial<Matrices,2>("stream"),
        make_cache_trial<Matrices,3>("all"),
        make_cache_trial<Matrices,4>("readonly"),
        make_cache_trial<Matrices,0,1>("next"),
        make_cache_trial<Matrices,0,2>("ahead2"),
        make_cache_trial<Matrices,0,4>("ahead4"),
        make_cache_trial<Matrices,1,1>("globalnext"),
        make_cache_trial<Matrices,2,1>("streamnext"),
    };
    constexpr int count = sizeof(trials)/sizeof(*trials);
    constexpr int widths[] = {16, 4, 7, 13, 15};
    for (int n : widths) {
        s.n = n;
        sm72_dense_pack<32><<<dim3(s.nb,4),dim3(32,4)>>>(static_cast<const float4 *>(s.r.b),s.act,s.nb,n);
        auto run = [&](const std::string & label, auto launch) {
            s.poison();
            if (n == 16) {
                s.r.measure("load_"+label+s.suffix, s.m, s.k, n, Matrices*s.work, Matrices*136.0*s.m*s.nb, launch);
            } else {
                launch();
            }
            s.validate(label);
        };
        auto production = [&] {
            if constexpr (Matrices == 2) {
                sm72_pair_q4<2,6,0><<<s.m/32,dim3(32,2)>>>(up->table,s.table,s.act,s.y,s.nb,s.m,s.n);
            } else {
                sm72_tile_q4<4,5,15,1,1,0,-1><<<s.m/64,dim3(32,4)>>>(s.w,s.table,s.act,s.y,s.nb,s.m,s.n);
            }
        };
        run("before",production);
        for (int i = 0; i < count; ++i) {
            const auto & t = trials[reverse ? count-1-i : i];
            run(t.label,[&] { t.launch(s,up); });
        }
        run("after",production);
    }
    check(s.checked == (count+2)*int(sizeof(widths)/sizeof(*widths)), "cache checks");
    fprintf(stderr, "confirmed %s checked=%d\n",s.suffix.c_str(),s.checked);
}

static void cache_projections(measurement & runner, gguf_context * meta, std::ifstream & model,
                              int layer, bool reverse) {
    {
        shape up(runner,meta,model,layer,"ffn_up",reverse);
        up.prepare<15,1,0>("up",false);
        shape gate(runner,meta,model,layer,"ffn_gate",reverse);
        gate.prepare<15,1,0>("gate",false);
        cache_sweep<2>(gate,&up,reverse);
    }
    for (const char * name : {"ffn_down","attn_q","attn_output","output"}) {
        shape s(runner,meta,model,layer,name,reverse);
        s.prepare<15,1,0>(name,false);
        cache_sweep<1>(s,nullptr,reverse);
    }
}
