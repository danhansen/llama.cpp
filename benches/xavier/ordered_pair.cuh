// Split the reduction over warps while retaining the original FP32 order.
// Each partial is one complete 256-value affine quantization block. Combining
// blocks locally in a warp before the handoff would change rounding.
#pragma once

namespace ordered_pair {

template<int Warps, int Groups, bool Separate>
static __global__ void __launch_bounds__(32*Warps)
project(const uint4 * __restrict__ up, const uint4 * __restrict__ gate,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m) {
    static_assert(Warps >= 2 && Warps <= 16 && (!Separate || Warps%2 == 0));
    static_assert(Groups > 0 && Groups <= 16);
    constexpr int elements = (8+Warps-1)/Warps;
    constexpr int sides = Separate ? 1 : 2;
    constexpr int workers = Separate ? Warps/2 : Warps;
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int tile = blockIdx.x;
    const int side = Separate ? warp%2 : 0;
    const int worker = Separate ? warp/2 : warp;
    __shared__ float sums[Groups][2][8][32];
    float result[2][elements] = {};
    for (int base = 0; base < blocks; base += Groups) {
        if (base) __syncthreads();  // retire old readers before recycling their sums
        const int count = min(Groups, blocks-base);
        for (int j = worker; j < count; j += workers) {
            const int offset = (tile*blocks + base + j)*sm72_t_size<15>::words;
            const uint4 * table[sides];
            table[0] = (side ? gate : up) + offset;
            if constexpr (!Separate) table[1] = gate + offset;
            float partial[sides][8] = {};
            sm72_q4_accumulate<sides>(table,x+base+j,0,1,partial);
#pragma unroll
            for (int s = 0; s < sides; ++s) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sums[j][side+s][i][lane] = partial[s][i];
            }
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < elements; ++e) {
            const int i = warp + e*Warps;
            if (i >= 8) continue;
#pragma unroll 4
            for (int j = 0; j < count; ++j) {
                result[0][e] += sums[j][0][i][lane];
                result[1][e] += sums[j][1][i][lane];
            }
        }
    }
#pragma unroll
    for (int e = 0; e < elements; ++e) {
        const int i = warp + e*Warps;
        if (i < 8) {
            const int col = 2*(lane%4) + 8*(i/4) + i%2;
            const int row = tile*16 + lane/4 + 8*((i/2)%2);
            y[col*m + row] = ggml_cuda_op_silu_single(result[1][e])*result[0][e];
        }
    }
}

template<int Warps, int Groups, bool Separate>
static void trial(shape & up, shape & gate, const std::string & label) {
    check(up.n==16 && up.m%16==0 && up.nb>0, "ordered pair geometry");
    auto fn = project<Warps,Groups,Separate>;
    resources(label+up.suffix,fn,Warps);
    auto launch = [&] {
        sm72_dense_pack<32><<<dim3(up.nb,4),dim3(32,4)>>>(static_cast<const float4 *>(up.r.b),up.act,up.nb,16);
        fn<<<up.m/16,dim3(32,Warps)>>>(up.table,gate.table,up.act,up.y,up.nb,up.m);
    };
    up.poison();
    launch();
    up.validate(label);
    up.r.measure(label+up.suffix,up.m,up.k,16,2*up.work,double(up.m)*up.nb*136*2,launch);
    up.validate(label);
}

static int sweep(shape & up, shape & gate, bool reverse) {
    struct entry {
        const char * tag;
        void (*fn)(shape &,shape &,const std::string &);
    };
    const entry tests[] = {
        {"pair2g2",   trial< 2, 2,false>},
        {"pair4g4",   trial< 4, 4,false>},
        {"pair8g8",   trial< 8, 8,false>},
        {"pair8g13",  trial< 8,13,false>},
        {"pair13g13", trial<13,13,false>},
        {"pair16g16", trial<16,16,false>},
        {"dual4g2",   trial< 4, 2,true>},
        {"dual8g4",   trial< 8, 4,true>},
        {"dual8g8",   trial< 8, 8,true>},
        {"dual8g13",  trial< 8,13,true>},
        {"dual16g8",  trial<16, 8,true>},
        {"dual16g13", trial<16,13,true>},
    };
    constexpr int count = sizeof(tests)/sizeof(*tests);
    for (int i = 0; i < count; ++i) {
        const auto & t = tests[reverse ? count-1-i : i];
        t.fn(up,gate,t.tag);
    }
    return count;
}
} // namespace ordered_pair
