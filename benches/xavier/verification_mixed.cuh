#pragma once

// Compare the mixed schedule to the independent fragment layouts. Count
// correction lanes across panels, four per panel. The eight elements
// of each 8x32 fragment lane use eight distinct sums in order.
template<int Columns>
constexpr bool mixed_offsets_match() {
    constexpr int square_row[] = {0,0,8,8,0,0,8,8};
    constexpr int square_sum[] = {0,1,0,1,2,3,2,3};
    bool seen[3*8*32] = {};
    for (int t = 0; t < 3; ++t) {
        for (int i = 0; i < 8; ++i) {
            const auto pos = sm72_mixed_offset<Columns>(t,i);
            int row = square_row[i], sum = square_sum[i];
            if constexpr (Columns == 24) {
                row = t == 2 ? 8*(i/2) : 16*t + row;
                sum = t == 2 ? 4+i%2 : sum;
            } else {
                row = t < 2 ? 8*t : row;
                sum = t < 2 ? i : 8+sum;
            }
            if (pos.row != row || pos.col != 8*(sum/2)+sum%2) return false;
            for (int lane = 0; lane < 32; ++lane) {
                const int col = pos.col + 2*(lane%4);
                const int index = (pos.row + lane/4)*Columns + col;
                if (col >= Columns || index >= 3*8*32 || seen[index]) return false;
                seen[index] = true;
            }
        }
    }
    return true;
}

static_assert(mixed_offsets_match<24>() && mixed_offsets_match<48>(), "mixed WMMA layout");

template<int Columns, bool Pair, int Warps, int Target>
void mixed_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    constexpr int stride = (Columns == 24 ? 32 : 16)*Warps/(Pair ? 2 : 1);
    check((n == Columns || (Columns == 24 && n == 20)) && a.m%stride == 0, "mixed projection");
    auto fn = sm72_mixed_q4<Columns,Pair,Warps,Target>;
    if (describe) return resources(label,fn,Warps);
    fn<<<a.m/stride,dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m,n);
}

template<int Warps,int Blocks,int Mode>
void pair_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    auto fn = sm72_pair_q4<Warps,Blocks,Mode>;
    check(n == 16 && gate && a.m%(16*Warps)==0,"single tile pairing");
    if (describe) return resources(label,fn,Warps);
    fn<<<a.m/(16*Warps),dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m,n);
}
