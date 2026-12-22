// Real-weight SM72 probe for the 16-column verification path.
// Treat reductions, table bytes, pack order and target columns as fixed.
// Vary only the packed activation layout and its route into the warp.
#pragma once

template<int Alignment>
struct alignas(Alignment) compact_inputs {
    uint4 x[8][32];
    float4 scale[8][4];
    float4 sum_block[4];
};

static_assert(sizeof(compact_inputs<16>) == 4672);
static_assert(sizeof(compact_inputs<128>) == 4736);

#include "verification_routes.cuh"
#include "ordered_pair.cuh"

enum class panel_mode { original, routes, ordered };

template<typename Panel> static __global__ void panel_pack(const float4 * x, Panel * dst, int nb) {
    sm72_pack_warp<32,false>(x,dst,nb,16,blockIdx.x,4*blockIdx.y+threadIdx.y);
}

template<typename Panel, int Warps> struct stage_panel {
    const Panel * source;
    Panel * current;
    __device__ __forceinline__ const Panel & operator[](int j) const {
        // All warps in this CTA process the same K range. Finish the
        // preceding fragment before recycling the staging buffer.
        if (j) __syncthreads();
        const auto * in = reinterpret_cast<const uint4 *>(&source[j]);
        auto * out = reinterpret_cast<uint4 *>(current);
        const int tid = threadIdx.y*32+threadIdx.x;
        constexpr int words = (sizeof(Panel::x)+sizeof(Panel::scale)+sizeof(Panel::sum_block))/sizeof(uint4);
#pragma unroll
        for (int k = tid; k < words; k += 32*Warps) out[k] = in[k];
        __syncthreads();
        return *current;
    }
};

template<int Matrices, int Warps, int Active, typename Panel, bool Stage, int Cache>
static __global__ void __launch_bounds__(32*Warps,Active/Warps)
panel_projection(const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const Panel * __restrict__ x, float * __restrict__ y, int nb, int m) {
    const int tile = blockIdx.x*Warps+threadIdx.y;
    const int lane = threadIdx.x;
    const uint4 * table[Matrices];
    table[0] = a;
    if constexpr (Matrices == 2) table[1] = b;
    float acc[Matrices][8] = {};
    if constexpr (Stage) {
        __shared__ Panel staged;
        stage_panel<Panel,Warps> access{x,&staged};
        sm72_q4_accumulate<Matrices>(table,access,tile,nb,acc,weight_reader<Cache,0>{});
    } else {
        sm72_q4_accumulate<Matrices>(table,x,tile,nb,acc,weight_reader<Cache,0>{});
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = 2*(lane%4) + 8*(i/4) + i%2;
        const int row = tile*16 + lane/4 + 8*((i/2)%2);
        float value = acc[0][i];
        if constexpr (Matrices == 2) value *= ggml_cuda_op_silu_single(acc[1][i]);
        y[col*m+row] = value;
    }
}

template<bool Pair, typename Panel, int Warps, int Target, bool Stage = false, int Cache = 0, int Preference = -1>
static void panel_trial(shape & a, shape * b, const std::string & label) {
    constexpr int sides = Pair ? 2 : 1;
    const auto * gate = Pair ? b->table : nullptr;
    const auto * input = static_cast<const float4 *>(a.r.b);
    auto * x = reinterpret_cast<Panel *>(a.act);
    auto fn = panel_projection<sides,Warps,Target,Panel,Stage,Cache>;
    const auto name = label+a.suffix;
    check(a.m%(Warps*16) == 0 && a.n == 16 && a.nb*sizeof(Panel) < (32u<<20),"panel shape");
    CUDA_SAFE(cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,Preference));
    resources(name,fn,Warps);
    auto launch = [&] {
        panel_pack<Panel><<<dim3(a.nb,4),dim3(32,4)>>>(input,x,a.nb);
        fn<<<a.m/(16*Warps),dim3(32,Warps)>>>(a.table,gate,x,a.y,a.nb,a.m);
    };
    a.poison();
    launch();
    a.validate(label);
    a.r.measure(name,a.m,a.k,16,a.work*sides,double(a.m)*a.nb*136*sides,launch);
    a.validate(label);
    CUDA_SAFE(cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,-1));
}

template<bool Pair>
static int panel_trials(shape & a, shape * b, bool reverse, panel_mode mode) {
    constexpr int w = Pair ? 2 : 4;
    constexpr int active = Pair ? 12 : 20;
    auto baseline = [&] {
        sm72_dense_pack<32><<<dim3(a.nb,4),dim3(32,4)>>>(static_cast<const float4 *>(a.r.b),a.act,a.nb,16);
        if constexpr (Pair) {
            sm72_pair_q4<2,6,0><<<a.m/32,dim3(32,2)>>>(a.table,b->table,a.act,a.y,a.nb,a.m,16);
        } else {
            sm72_tile_q4<4,5,15,1,1,0,-1><<<a.m/64,dim3(32,4)>>>(a.w,a.table,a.act,a.y,a.nb,a.m,16);
        }
    };
    // Each shape saved its independent GGUF-order projection on the host.
    // Keep those as the oracle so a stale or swapped table also fails the control.
    check(a.n == 16, "panel width");
    if constexpr (Pair) {
        check(b && a.m == b->m && a.k == b->k && a.n == b->n, "paired panel dimensions");
        const int count = a.m*a.n;
        const size_t bytes = size_t(count)*sizeof(float);
        CUDA_SAFE(cudaMemcpy(a.y,a.expected.data(),bytes,cudaMemcpyHostToDevice));
        CUDA_SAFE(cudaMemcpy(a.ref,b->expected.data(),bytes,cudaMemcpyHostToDevice));
        pair_reference<<<(count+255)/256,256>>>(a.y,a.ref,count);
        CUDA_SAFE(cudaMemcpy(a.expected.data(),a.y,bytes,cudaMemcpyDeviceToHost));
        check(std::all_of(a.expected.begin(),a.expected.end(),[](float x){return std::isfinite(x);}),"panel reference");
    }
    a.poison();
    baseline();
    a.validate("panel control");
    auto reference = [&](const std::string & name) {
        a.r.measure(name+a.suffix,a.m,a.k,16,a.work*(Pair?2:1),double(a.m)*a.nb*136*(Pair?2:1),baseline);
        a.validate(name);
    };
    reference("before");
    if constexpr (Pair) {
        if (mode == panel_mode::ordered) {
            const int n = ordered_pair::sweep(a,*b,reverse);
            reference("after");
            return 2 + n;
        }
    }
    if (mode == panel_mode::routes) {
        const int n = verification_routes::sweep<Pair>(a,b,reverse);
        reference("after");
        return 2 + n;
    }
    using slim = compact_inputs<16>;
    using aligned = compact_inputs<128>;
    using run = void (*)(shape &,shape *,const std::string &);
    struct entry { const char * tag; run fn; };
    const entry tests[] = {
        {"nosums",panel_trial<Pair,sm72_dense_inputs,w,active>},
        {"compact",panel_trial<Pair,slim,w,active>},
        {"aligned",panel_trial<Pair,aligned,w,active>},
        {"otherWarp",panel_trial<Pair,aligned,Pair?4:2,active>},
        {"stream",panel_trial<Pair,aligned,w,active,false,2>},
        {"cacheglobal",panel_trial<Pair,aligned,w,active,false,1>},
        {"preferL1",panel_trial<Pair,aligned,w,active,false,0,0>},
        {"preferShared",panel_trial<Pair,aligned,w,active,false,0,100>},
        {"stage2",panel_trial<Pair,slim,2,active,true>},
        {"stage4",panel_trial<Pair,slim,4,active,true>},
        {"stage8",panel_trial<Pair,slim,8,Pair?8:16,true>},
        {"stageStream",panel_trial<Pair,slim,4,active,true,2>},
    };
    const int count = sizeof(tests)/sizeof(tests[0]);
    for (int i=0;i<count;++i) {
        const auto & t = tests[reverse ? count-1-i : i];
        t.fn(a,b,t.tag);
    }
    reference("after");
    return 2 + count;
}

static void panel_sweep(measurement & r, gguf_context * meta, std::ifstream & model, int layer, bool reverse, panel_mode mode) {
    int checked = 0;
    {
        // Both shapes share the raw weight buffer. Finish packing each
        // independent table before constructing the next shape.
        shape up(r,meta,model,layer,"ffn_up",reverse);
        up.prepare<15,1,0>("up",false);
        shape gate(r,meta,model,layer,"ffn_gate",reverse);
        gate.prepare<15,1,0>("gate",false);
        checked += panel_trials<true>(up,&gate,reverse,mode);
    }
    if (mode == panel_mode::ordered) {
        std::fprintf(stderr,"confirmed ordered layer=%d checked=%d\n",layer,checked);
        return;
    }
    for (const char * key:{"ffn_down","attn_q","output"}) {
        shape a(r,meta,model,layer,key,reverse);
        a.prepare<15,1,0>(key,false);
        checked += panel_trials<false>(a,nullptr,reverse,mode);
    }
    std::fprintf(stderr,"confirmed %s layer=%d checked=%d\n",mode == panel_mode::routes ? "routes" : "panels",layer,checked);
}
