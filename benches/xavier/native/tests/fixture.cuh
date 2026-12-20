// Shared by the on-board correctness test and the scheduling benchmark.
#pragma once
#include "dla_reset.cuh"
#include <string>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace lab {
inline void require(bool yes,const std::string &why) {
    if (!yes) throw std::runtime_error(why);
}
inline void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
inline void check(dlaError_t err) {
    if (err != dlaSuccess) throw std::runtime_error(dlaGetErrorString(err));
}
struct Module {
    dlaModule_t handle{};
    dlaModuleInfo info{};
    unsigned swap = 0;
    std::vector<uint8_t> blob;
    explicit Module(const char *path) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        auto n = f.tellg();
        require(n > 0 && n <= (128<<10),"fixture size");
        blob.resize(static_cast<size_t>(n));
        f.seekg(0);
        require(bool(f.read(reinterpret_cast<char *>(blob.data()),n)),"fixture read");
        check(dlaModuleLoadData(&handle,blob.data(),blob.size(),nullptr));
        try {
            check(dlaModuleGetInfo(handle,&info));
            char sha[65]{};
            for (unsigned i=0; i<32; ++i) std::snprintf(sha+2*i,3,"%02x",info.fingerprint[i]);
            const std::string id=sha;
            if (id=="0bf6c7c96dd2d137abc84c3a6ac702958760f23eee4c18026f9cdb4a580865fc") swap=1;
            else require(id=="163bd120fd289c13b16a458c586fe06cc2b89ebbba0d11db46b5699c2e5c97b4" ||
                         id=="46d21912b0cda9119447f5ed9b8add7a9c187a9727609af0ad2736d6ad2a295c" ||
                         id=="8abadb61d8e7eb47a01c74eb784a3bd6ea8b4b4610bbcc4a2755d449245f37bd" ||
                         id=="54bf3a19dbf4b4ed3548a4e3039380b395a37435d99567c3103c55c4d2d416ad",
                         "unrecognized fixture " + id);
            for (const auto &s : {info.input,info.output})
                require(s.channels==32 && s.width*s.height==2048 && s.bytes==65536,"CHW32 test shape");
        } catch (...) {
            dlaModuleUnload(handle);
            throw;
        }
    }
    Module(const Module &) = delete;
    Module &operator=(const Module &) = delete;
    ~Module() { if (handle) dlaModuleUnload(handle); }
};

__device__ __forceinline__ uint4 pattern(unsigned index,unsigned epoch) {
    unsigned x=0x9e3779b9u*(index+1u)+0x035a2d97u*epoch;
    x ^= x>>16;
    unsigned y=x*0x85ebca6bu;
    auto bits=[](unsigned v){return (v&0x7f7f7f7fu)^0x40404040u;};
    return make_uint4(bits(x),bits(y),bits(0xd2383cafu*x),bits(0x7ed55d17u*y));
}
__global__ void fill(uint4 *x,uint4 *second,unsigned words,unsigned epoch,dlaResetView a,dlaResetView b) {
    unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<words) {
        uint4 v=pattern(j,epoch);
        x[j]=v;
        if (second) second[j]=v;
    }
    dlaResetAt(a,j);
    dlaResetAt(b,j);
}
__global__ void verify(const uint4 *y,const uint4 *other,unsigned words,unsigned epoch,unsigned swap,unsigned *errors,
                       unsigned alternate_every=0) {
    unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=words) return;
    if (alternate_every) swap^=(j/alternate_every)%2;
    const uint4 g=pattern(j^swap,epoch), a=y[j];
    unsigned bad=(a.x^g.x)|(a.y^g.y)|(a.z^g.z)|(a.w^g.w);
    if (other) {
        const uint4 b=other[j];
        bad|=(b.x^g.x)|(b.y^g.y)|(b.z^g.z)|(b.w^g.w);
    }
    if (bad) atomicAdd(errors,1u);
}
} // namespace lab
