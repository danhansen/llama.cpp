#pragma once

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
