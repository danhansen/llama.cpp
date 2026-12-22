// Explicit register ceilings for the same square-tile bodies as the server.
// Use a separate entry point because __maxnreg__ and __launch_bounds__
// cannot coexist. Check numRegs, localSizeBytes and occupancy on the device.
#pragma once

// Match the production argument list as well as the arithmetic. The
// explicit cap may yield different address calculations than a launch
// bound even for identical register usage.
template<int Tiles, bool Pair, int Blocks>
static __global__ void __launch_bounds__(128,Blocks) bounded_projection(
        const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m, int n) {
    sm72_multi_q4_body<Tiles,Pair>(a,b,x,y,blocks,m,n);
}

template<int Tiles, bool Pair, int Blocks>
void bounded_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    constexpr int stride = Pair ? 32 : 64;
    check(n == Tiles*16 && a.m % stride == 0 && Pair == (gate != nullptr), "launch bound trial");
    auto fn = bounded_projection<Tiles,Pair,Blocks>;
    if (describe) return resources(label,fn,4);
    fn<<<a.m/stride,dim3(32,4)>>>(a.table,gate,a.act,a.y,a.nb,a.m,n);
}

template<int Tiles, bool Pair, int Cap>
static __global__ void __maxnreg__(Cap) capped_projection(
        const block_q4_K * __restrict__ w, const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m, int n) {
    if constexpr (Tiles > 1) {
        sm72_multi_q4_body<Tiles,Pair>(a,b,x,y,blocks,m,n);
    } else if constexpr (Pair) {
        sm72_pair_q4_body<2,0,false,false>(a,b,x,y,blocks,m,n);
    } else {
        sm72_tile_q4_body<4,15,1,1,0,-1,false,false,false,false>(w,a,x,y,blocks,m,n);
    }
}

template<int Tiles, bool Pair, int Cap>
void capped_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    constexpr int warps = Tiles == 1 && Pair ? 2 : 4;
    constexpr int stride = Pair ? 32 : 64;
    check(n == Tiles*16 && a.m % stride == 0 && Pair == (gate != nullptr), "register trial");
    auto fn = capped_projection<Tiles,Pair,Cap>;
    if (describe) return resources(label,fn,warps);
    fn<<<a.m/stride,dim3(32,warps)>>>(a.w,a.table,gate,a.act,a.y,a.nb,a.m,n);
}

template<int Tiles, bool Pair, typename Entries, int... Caps>
void add_caps(Entries & entries, std::integer_sequence<int,Caps...>) {
    (entries.push_back({"cap"+std::to_string(Caps)+"x",capped_trial<Tiles,Pair,Caps>}), ...);
}
