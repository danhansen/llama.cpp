// Time one-token projections with real Q4_K weights and deterministic
// Q8_1 inputs. The independent profiler replay checks the launch plan.
#include "ggml.h"
#include "gguf.h"
#include "dense_runner.cuh"
#include <fstream>
#include <cstring>
#include <utility>

namespace {
struct block_q4_K { uint32_t header[4]; uint8_t qs[128]; };
struct block_q8_1 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q4_K)==144 && sizeof(block_q8_1)==36);

template<int Width,bool LaneZero>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int d=Width/2;d;d/=2) x+=__shfl_xor_sync(0xffffffffu,x,d,Width);
    return x;
}

static __device__ __forceinline__ int ggml_cuda_dp4a(int x,int y,int z) {
    return __dp4a(x,y,z);
}

static __device__ __forceinline__ float ggml_cuda_op_silu_single(float x) {
    return x/(1.0f+expf(-x));
}

#include "stream_q4.cuh"
#include "tight_q4.cuh"

static __device__ __forceinline__ float sm72_glu_dot(
        const block_q4_K & w, int group, int p, int4 x, float2 d, int2 sum) {
    const int * q = reinterpret_cast<const int *>(w.qs) + group*8 + p;
    const uint4 h = *reinterpret_cast<const uint4 *>(&w);
    const int shift = (group & 1)*16;
    const unsigned a = h.y >> shift, b = h.z >> shift, c = h.w >> shift;
    const int scales = group < 2 ? a & 0x3f3f : (c & 0x0f0f) | ((a & 0xc0c0) >> 2);
    const int mins   = group < 2 ? b & 0x3f3f : ((c >> 4) & 0x0f0f) | ((b & 0xc0c0) >> 2);
    constexpr int mask = 0x0f0f0f0f;
    const int l = q[0], r = q[4];
    const int lo = ggml_cuda_dp4a(r & mask, x.y, ggml_cuda_dp4a(l & mask, x.x, 0));
    const int hi = ggml_cuda_dp4a((r >> 4) & mask, x.w, ggml_cuda_dp4a((l >> 4) & mask, x.z, 0));
    // Match the first rounded product and the following FMA in the
    // two-iteration Q4_K vector dot. An unconstrained a*b + c*d lets
    // ptxas exchange the order and changes low bits during generation.
    const float sd = __fmaf_rn(d.y, float(hi * (scales >> 8)), __fmul_rn(d.x, float(lo * (scales & 63))));
    const float sm = __fmaf_rn(d.y, float(sum.y * (mins >> 8)), __fmul_rn(d.x, float(sum.x * (mins & 63))));
    half2 dm;
    memcpy(&dm, &h.x, sizeof(dm));
    const float2 gain = __half22float2(dm);
    return __fmaf_rn(gain.x, sd, -__fmul_rn(gain.y, sm));
}

static __global__ void sm72_glu_q4(
        const block_q4_K * __restrict__ up, const block_q4_K * __restrict__ gate,
        const block_q8_1 * __restrict__ act, float * __restrict__ dst, int blocks) {
    const int lane = threadIdx.x, warp = threadIdx.y, row = 2*blockIdx.x + threadIdx.z;
    const int p = lane % 4, group = (lane/4) % 4;
    float u = 0.f, g = 0.f;
    for (int b = 2*warp + lane/16; b < blocks; b += 4) {
        const auto * x = act + 8*b + 2*group;
        const int * lo = reinterpret_cast<const int *>(x[0].qs);
        const int * hi = reinterpret_cast<const int *>(x[1].qs);
        const int4 v = make_int4(lo[p], lo[p+4], hi[p], hi[p+4]);
        const float2 d = make_float2(__low2float(x[0].ds), __low2float(x[1].ds));
        const int2 sum = make_int2(
                ggml_cuda_dp4a(0x01010101, v.y, ggml_cuda_dp4a(0x01010101, v.x, 0)),
                ggml_cuda_dp4a(0x01010101, v.w, ggml_cuda_dp4a(0x01010101, v.z, 0)));
        const int i = row*blocks + b;
        u += sm72_glu_dot(up[i],   group, p, v, d, sum);
        g += sm72_glu_dot(gate[i], group, p, v, d, sum);
    }
    __shared__ float partial[2][2][32];
    if (warp) {
        partial[threadIdx.z][0][lane] = u;
        partial[threadIdx.z][1][lane] = g;
    }
    __syncthreads();
    if (warp) return;
    u = warp_reduce_sum<32, true>(u + partial[threadIdx.z][0][lane]);
    g = warp_reduce_sum<32, true>(g + partial[threadIdx.z][1][lane]);
    if (!lane) dst[row] = u * ggml_cuda_op_silu_single(g);
}

static __global__ void reference_single(const block_q4_K * w,const block_q8_1 * x,float * dst,int blocks) {
    const int row=blockIdx.x, lane=threadIdx.x, warp=threadIdx.y;
    float a=0;
    for (int b=2*warp+lane/16; b<blocks; b+=4) {
        const auto src=sm72_stream_input(x,b,lane);
        a+=sm72_glu_dot(w[row*blocks+b],(lane/4)%4,lane%4,src.v,src.d,src.sums);
    }
    __shared__ float s[32];
    if (warp) s[lane]=a;
    __syncthreads();
    if (warp) return;
    a=warp_reduce_sum<32,true>(a+s[lane]);
    if (!lane) dst[row]=a;
}

__global__ void inputs(block_q8_1 * out,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int sum=0;
    for (int j=0;j<32;++j) {
        uint32_t h=uint32_t(i*32+j+72)*0x9e3779b9u;
        h=(h^(h>>17))*0x85ebca6bu;
        int v=int((h>>16)%255)-127;
        out[i].qs[j]=v;
        sum+=v;
    }
    const float d=(1+i%71)*(1.f/4096);
    out[i].ds=__floats2half2_rn(d,sum*d);
}

struct item {
    measurement & runner;
    int m,k,nb;
    bool pair;
    std::string suffix;
    block_q4_K * up;
    block_q4_K * gate;
    block_q8_1 * act;
    int4 * packed;
    float * y;
    float * ref;
    double traffic,ops;
    std::vector<float> oracle,actual;
    int checked=0;

    item(measurement & run, const gguf_context * meta,std::ifstream & model,
         int layer,std::string name,int repeat,int maxrows=0) : runner(run) {
        const auto lookup=[&](const std::string & tag) {
            auto tensor=(tag=="output" ? "" : "blk."+std::to_string(layer)+".")+tag+".weight";
            const int id=gguf_find_tensor(meta,tensor.c_str());
            check(id>=0 && gguf_get_tensor_type(meta,id)==GGML_TYPE_Q4_K,"Q4_K weight required");
            return id;
        };
        const int id=lookup(name);
        const auto * dims=gguf_get_tensor_ne(meta,id);
        pair=name=="ffn_up";
        m=maxrows ? std::min<int>(dims[1],maxrows) : dims[1];
        k=dims[0]; nb=k/256;
        check(m>0 && m%64==0 && k%512==0 && nb>=4 && k<=M && m<=131072,"bounded shape");
        const size_t size=size_t(m)*nb*sizeof(block_q4_K);
        check(size*(pair?2:1)<=bytes,"weight allocation");
        up=static_cast<block_q4_K *>(runner.a);
        gate=pair ? up+m*nb : nullptr;
        act=static_cast<block_q8_1 *>(runner.b);
        packed=reinterpret_cast<int4 *>(act+1024);
        y=static_cast<float *>(runner.c); ref=y+m;
        ops=double(m)*k*(pair?4:2); traffic=double(size)*(pair?2:1);
        suffix="_"+name+"_l"+std::to_string(layer)+"p"+std::to_string(repeat);
        auto upload=[&](int index, block_q4_K * dst) {
            const auto * shape=gguf_get_tensor_ne(meta,index);
            check(shape[0]==k && shape[1]>=m && gguf_get_tensor_size(meta,index)>=size,"tensor bounds");
            model.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,index));
            std::vector<uint8_t> raw(size);
            check(bool(model.read((char*)raw.data(),size)),"weight read");
            CUDA_SAFE(cudaMemcpy(dst,raw.data(),size,cudaMemcpyHostToDevice));
        };
        upload(id,up);
        if (pair) upload(lookup("ffn_gate"),gate);
        inputs<<<(nb*8+127)/128,128>>>(act,nb*8);
        oracle.resize(m); actual.resize(m);
        reset();
    }

    void reset() {
        original(ref);
        CUDA_SAFE(cudaMemcpy(oracle.data(),ref,4*m,cudaMemcpyDeviceToHost));
        check(std::all_of(oracle.begin(),oracle.end(),[](float v){return std::isfinite(v);}),"invalid reference");
        check(std::count(oracle.begin(),oracle.end(),0.f)<m/2,"degenerate input");
    }
    void original(float * dst) {
        if (pair) sm72_glu_q4<<<m/2,dim3(32,2,2)>>>(up,gate,act,dst,nb);
        else reference_single<<<m,dim3(32,2)>>>(up,act,dst,nb);
    }
    void validate(const std::string & mode) {
        CUDA_SAFE(cudaGetLastError());
        CUDA_SAFE(cudaMemcpy(actual.data(),y,m*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<m;i++) {
            if (memcmp(&actual[i],&oracle[i],4)) {
                fprintf(stderr,"%s%s mismatch row %d %.9g %.9g\n",mode.c_str(),suffix.c_str(),i,actual[i],oracle[i]);
                throw std::runtime_error("output bits");
            }
        }
        ++checked;
    }
    void control(const std::string & label) {
        runner.measure(label+suffix,m,k,1,ops,traffic,[&] {original(y);});
        validate(label);
    }

    unsigned char * tmp=nullptr;
    int * invalid=nullptr;
    int current=-1;
    void encode(int mode) {
        CUDA_SAFE(cudaMemset(invalid,0,sizeof(int)));
        sm72_tight_pack<<<dim3((nb*m+7)/8,1+int(pair)),128>>>(up,gate,tmp,nb*m,mode,invalid);
    }
    bool valid() {
        int flag=-1;
        CUDA_SAFE(cudaMemcpy(&flag,invalid,sizeof(int),cudaMemcpyDeviceToHost));
        check(flag==0 || flag==1,"validity");
        return flag==0;
    }
    template<bool Pair,int Mode,int Pack,int Pipeline,int Rows,int Count=0>
    void candidate(const char * label) {
        if (Mode!=current) {
            runner.measure("pack"+std::to_string(Mode)+suffix,m,k,1,0.,traffic,[&]{encode(Mode);});
            check(valid(),"unexpected nonuniform scales");
            current=Mode;
        }
        auto launch=[&] {
            if constexpr (Pack) sm72_stream_pack<<<(nb+7)/8,dim3(32,4)>>>(act,packed,nb);
            const auto * data=Mode==0 ? reinterpret_cast<const unsigned char *>(up) : tmp;
            sm72_tight_q4<Pair,Mode,Pack,Pipeline,Rows,Count>
                <<<m/Rows,dim3(32,2,Rows)>>>(data,act,packed,y,nb,nb*m);
        };
        CUDA_SAFE(cudaMemset(y,0xff,m*sizeof(float)));
        runner.measure(label+suffix,m,k,1,ops,traffic*(sm72_tight_bytes(Mode)/144.),launch);
        validate(label);
    }
    void raw() {
        if (pair) return;
        auto launch=[&] {
            sm72_stream_q4<false,0,0,1,0,2,false,0><<<m/2,dim3(32,2,2)>>>(up,gate,act,packed,y,nb);
        };
        runner.measure("raw"+suffix,m,k,1,ops,traffic,launch);
        validate("raw");
    }
    template<bool Pair,int Count>
    void sweep(bool reverse) {
        check(Pair==pair && Count==nb && nb*m%16==0,"specialization");
        CUDA_SAFE(cudaMalloc(&tmp,size_t(traffic)));
        CUDA_SAFE(cudaMalloc(&invalid,sizeof(int)));
        control("before");
        raw();
        constexpr int cases = Pair ? 51 : 33;
        for (int i=0;i<cases;++i) {
            switch (reverse ? cases-1-i : i) {
                case 0: candidate<Pair,0,0,0,2>("checked"); break;
                case 1: candidate<Pair,0,0,0,1>("checked1"); break;
                case 2: candidate<Pair,0,1,0,2>("checkedx"); break;
                case 3: candidate<Pair,0,0,1,2>("checkedp"); break;
                case 4: candidate<Pair,0,0,0,2,Count>("checkedc"); break;
                case 5: candidate<Pair,1,0,0,2>("plain"); break;
                case 6: candidate<Pair,1,0,0,1>("one"); break;
                case 7: candidate<Pair,1,0,0,4>("four"); break;
                case 8: candidate<Pair,1,1,0,2>("pre"); break;
                case 9: candidate<Pair,1,0,1,2>("pipe"); break;
                case 10: candidate<Pair,1,0,2,2>("double"); break;
                case 11: candidate<Pair,1,0,0,2,Count>("const"); break;
                case 12: candidate<Pair,1,0,1,2,Count>("constp"); break;
                case 13: candidate<Pair,1,1,0,2,Count>("constx"); break;
                case 14: candidate<Pair,2,0,0,2>("lean"); break;
                case 15: candidate<Pair,2,0,0,1>("lean1"); break;
                case 16: candidate<Pair,2,0,0,4>("lean4"); break;
                case 17: candidate<Pair,2,1,0,2>("leanx"); break;
                case 18: candidate<Pair,2,0,1,2>("leanp"); break;
                case 19: candidate<Pair,2,0,2,2>("leand"); break;
                case 20: candidate<Pair,2,0,0,2,Count>("leanc"); break;
                case 21: candidate<Pair,2,1,0,2,Count>("leancx"); break;
                case 22: candidate<Pair,3,0,0,2>("natural"); break;
                case 23: candidate<Pair,3,0,2,2>("naturald"); break;
                case 24: candidate<Pair,4,0,0,2>("tile"); break;
                case 25: candidate<Pair,4,0,1,2>("tilep"); break;
                case 26: candidate<Pair,4,1,0,2>("tilex"); break;
                case 27: candidate<Pair,5,0,0,2>("inline"); break;
                case 28: candidate<Pair,5,0,1,2>("inlinep"); break;
                case 29: candidate<Pair,5,1,0,2>("inlinex"); break;
                case 30: candidate<Pair,6,0,0,2>("split"); break;
                case 31: candidate<Pair,6,0,1,2>("splitp"); break;
                case 32: candidate<Pair,6,1,0,2>("splitx"); break;
                case 33: if constexpr (Pair) candidate<Pair,7,0,0,2>("paired"); break;
                case 34: if constexpr (Pair) candidate<Pair,7,0,0,1>("paired1"); break;
                case 35: if constexpr (Pair) candidate<Pair,7,0,0,4>("paired4"); break;
                case 36: if constexpr (Pair) candidate<Pair,7,0,1,2>("pairedp"); break;
                case 37: if constexpr (Pair) candidate<Pair,7,1,0,2>("pairedx"); break;
                case 38: if constexpr (Pair) candidate<Pair,7,0,2,2>("pairedd"); break;
                case 39: if constexpr (Pair) candidate<Pair,7,0,0,2,Count>("pairedc"); break;
                case 40: if constexpr (Pair) candidate<Pair,7,0,1,2,Count>("pairedcp"); break;
                case 41: if constexpr (Pair) candidate<Pair,7,1,0,2,Count>("pairedcx"); break;
                case 42: if constexpr (Pair) candidate<Pair,8,0,0,2>("duo"); break;
                case 43: if constexpr (Pair) candidate<Pair,8,0,0,1>("duo1"); break;
                case 44: if constexpr (Pair) candidate<Pair,8,0,0,4>("duo4"); break;
                case 45: if constexpr (Pair) candidate<Pair,8,0,1,2>("duop"); break;
                case 46: if constexpr (Pair) candidate<Pair,8,1,0,2>("duox"); break;
                case 47: if constexpr (Pair) candidate<Pair,8,0,2,2>("duod"); break;
                case 48: if constexpr (Pair) candidate<Pair,8,0,0,2,Count>("duoc"); break;
                case 49: if constexpr (Pair) candidate<Pair,8,0,1,2,Count>("duocp"); break;
                case 50: if constexpr (Pair) candidate<Pair,8,1,0,2,Count>("duocx"); break;
            }
        }
        control("after");
        // Corrupt the very last block to ensure validation checks both
        // projections all the way to the end of the allocation.
        const uint32_t hdr=0x41010101u;
        CUDA_SAFE(cudaMemcpy((pair ? gate : up)[nb*m-1].header+1,&hdr,sizeof(hdr),cudaMemcpyHostToDevice));
        encode(current);
        check(!valid(),"mixed coefficients accepted");
        CUDA_SAFE(cudaFree(tmp));
        CUDA_SAFE(cudaFree(invalid));
        check(checked==cases+2+int(!Pair),"timing coverage");
        fprintf(stderr,"confirmed %s checked=%d floats=%d\n",suffix.c_str(),checked,checked*m);
    }

};

} // namespace

int main(int argc,char ** argv) try {
    check(argc==3 && (std::string(argv[1])=="time" || std::string(argv[1])=="profile"),
          "tight_probe time|profile WEIGHTS");
    const bool profile=std::string(argv[1])=="profile";
    auto * meta=gguf_init_from_file(argv[2],{true,nullptr});
    std::ifstream file(argv[2],std::ios::binary);
    check(meta && file.good(),"model");
    measurement runner(profile,32,M);
    if (profile) CUDA_SAFE(cudaProfilerStart());
    for (int pass=0;pass<2;pass++) {
        const int layer=pass ? 41 : 8;
        for(int k=0;k<6;++k) {
            switch(pass ? 5-k : k) {
                case 0:item(runner,meta,file,layer,"ffn_up",pass).sweep<true,26>(pass);break;
                case 1:item(runner,meta,file,layer,"ffn_down",pass).sweep<false,78>(pass);break;
                case 2:item(runner,meta,file,layer,"attn_q",pass).sweep<false,26>(pass);break;
                case 3:item(runner,meta,file,layer,"attn_output",pass).sweep<false,16>(pass);break;
                case 4:item(runner,meta,file,layer,"attn_k",pass).sweep<false,26>(pass);break;
                case 5:item(runner,meta,file,layer,"output",pass,65536).sweep<false,26>(pass);break;
            }
        }
    }
    if (profile) CUDA_SAFE(cudaProfilerStop());
    gguf_free(meta);
    return 0;
} catch(const std::exception & e) {
    fprintf(stderr,"tight_probe: %s\n",e.what());
    return 1;
}
