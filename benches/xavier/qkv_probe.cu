// Compare the Q8_0 dense projection beside the expert layers on SM72.
// Captured inputs must match the original layer and input length. Test the
// exact same model bytes throughout. The row INT8 paths round a second time.
#include "dense_packed.cuh"
#include <ggml.h>
#include <gguf.h>
#include <cstring>
#include <fstream>
#include <random>
#include <utility>

namespace {
constexpr int inner=2048, outputs=12288;
struct qblock {
    half d;
    int8_t q[32];
};
static_assert(sizeof(qblock) == 34);

std::vector<qblock> weights(const char * model, int layer) {
    auto * meta=gguf_init_from_file(model,{true,nullptr});
    check(meta,"GGUF metadata");
    auto name="blk."+std::to_string(layer)+".attn_qkv_gate.weight";
    auto index=gguf_find_tensor(meta,name.c_str());
    check(index>=0 && gguf_get_tensor_type(meta,index)==GGML_TYPE_Q8_0,"expected combined Q8_0 QKVZ");
    const auto * ne=gguf_get_tensor_ne(meta,index);
    std::vector<qblock> data(outputs*inner/32);
    auto size=data.size()*sizeof(qblock);
    check(ne[0]==inner && ne[1]==outputs && gguf_get_tensor_size(meta,index)==size,"matrix shape");
    std::ifstream src(model,std::ios::binary);
    src.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,index));
    check(bool(src.read(reinterpret_cast<char *>(data.data()),size)),"read weights");
    gguf_free(meta);
    return data;
}

template<class T>
T * buffer(size_t n) {
    T * out=nullptr;
    CUDA_SAFE(cudaMalloc(&out,sizeof(T)*n));
    return out;
}

__device__ __forceinline__ float4 decode4(const qblock * w, int i) {
    const auto & block=w[i/8];
    const float d=__half2float(block.d);
    const auto * q=block.q+(i%8)*4;
    char2 a=*reinterpret_cast<const char2 *>(q);
    char2 b=*reinterpret_cast<const char2 *>(q+2);
    return make_float4(d*int8_t(a.x),d*int8_t(a.y),d*int8_t(b.x),d*int8_t(b.y));
}

template<bool W>
__global__ void qkv_half(const qblock * w, const float4 * x, half2 * out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float4 v=W ? decode4(w,i) : x[i];
    out[2*i]=__floats2half2_rn(v.x,v.y);
    out[2*i+1]=__floats2half2_rn(v.z,v.w);
}

__device__ __forceinline__ float maximum(float v) {
#pragma unroll
    for (int i=16;i;i>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,i));
    return v;
}

__device__ __forceinline__ unsigned codes(float4 x,float gain) {
    const int a=__float2int_rn(x.x*gain);
    const int b=__float2int_rn(x.y*gain);
    const int c=__float2int_rn(x.z*gain);
    const int d=__float2int_rn(x.w*gain);
    unsigned result;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(result) : "r"(d),"r"(c));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %0;" : "+r"(result) : "r"(b),"r"(a));
    return result;
}

// The three layouts differ only in how the four-byte words are stored.
// Standard, COL32 and COL4_4R2_8C all use one scale per row of 2,048.
template<bool W, int Layout>
__global__ void qkv_pack(const qblock * w,const float4 * x,unsigned * out,float * factors) {
    __shared__ float sums[8];
    const int t=threadIdx.x,r=blockIdx.x;
    float4 v[2];
    float high=0;
#pragma unroll
    for (int j=0;j<2;++j) {
        int i=r*(inner/4)+256*j+t;
        float4 a=W ? decode4(w,i) : x[i];
        high=fmaxf(high,fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(a.z),fabsf(a.w))));
        v[j]=a;
    }
    high=maximum(high);
    if ((t%32)==0) sums[t/32]=high;
    __syncthreads();
    high=maximum(t%32<8 ? sums[t%32] : 0.0f);
    const float inv=high==0 ? 0.0f : __fdiv_rn(127.f,high);
    if (!t) factors[r]=high*(1.f/127.f);
#pragma unroll
    for (int j=0;j<2;++j) {
        int i=256*j+t;
        int offset=r*(inner/4)+i;
        if (Layout==1) offset=(i/8*gridDim.x+r)*8+i%8;
        if (Layout==2) offset=(i/8*gridDim.x+(r&~7))*8+((r%2)*8+i%8)*4+r%8/2;
        out[offset]=codes(v[j],inv);
    }
}

// A packed matrix product can be written in either orientation. Convert
// the INT32 output and apply weight and activation scales in one pass.
template<int Layout>
__global__ void qkv_expand(const int * src,float * dst,const float * wg,const float * xg,int tokens) {
    const int lane=threadIdx.x,warp=threadIdx.y;
    const int r=blockIdx.x*32,t=blockIdx.y*32;
    if constexpr (Layout==1) {
        __shared__ int block[32][33];
#pragma unroll
        for (int j=0;j<32;j+=8) block[warp+j][lane]=src[t*outputs+(r+warp+j)*32+lane];
        __syncthreads();
#pragma unroll
        for (int j=0;j<32;j+=8) {
            const int token=t+warp+j;
            dst[token*outputs+r+lane]=float(block[lane][warp+j])*(wg[r+lane]*xg[token]);
        }
    } else {
#pragma unroll
        for (int j=0;j<32;j+=8) {
            const int token=t+warp+j;
            const int at=token*outputs+r+lane;
            const int in=Layout==0 ? at : r*tokens+token*32+lane;
            dst[at]=float(src[in])*(wg[r+lane]*xg[token]);
        }
    }
}

struct projection {
    int layer,n;
    bool profile;
    cublasHandle_t h;
    cudaEvent_t begin,end;
    qblock * w;
    float * x,* y,* weights_scale,* x_scale;
    half * hw,* hx;
    unsigned * qw,* qx;
    int * acc;
    std::vector<int> indices;
    std::vector<double> ref;
    std::vector<float> control[2];

    projection(const char * model,const char * dir,int l,int tokens,bool capture)
        : layer(l),n(tokens),profile(capture) {
        auto blocks=weights(model,layer);
        std::vector<float> input(inner*n);
        const std::string name=std::string(dir)+"/qkvz"+std::to_string(n)+"-"+std::to_string(l)+".f32";
        std::ifstream f(name,std::ios::binary);
        check(bool(f.read(reinterpret_cast<char *>(input.data()),input.size()*4)) && f.peek()==EOF,"input file");
        check(std::all_of(input.begin(),input.end(),[](float a){return std::isfinite(a);}),"finite input");
        std::mt19937 engine(72+l+n);
        for (int i=0;i<4096;i++) {
            const int at=engine()%(outputs*n);
            const float * a=input.data()+(at/outputs)*inner;
            const qblock * b=blocks.data()+(at%outputs)*(inner/32);
            double sum=0;
            for(int j=0;j<inner/32;++j) {
                double product=0;
                for(int k=0;k<32;++k) product+=double(b[j].q[k])*a[32*j+k];
                sum+=__half2float(b[j].d)*product;
            }
            indices.push_back(at);
            ref.push_back(sum);
        }
        BLAS_SAFE(cublasCreate(&h));
        BLAS_SAFE(cublasSetMathMode(h,CUBLAS_TENSOR_OP_MATH));
        CUDA_SAFE(cudaEventCreate(&begin));
        CUDA_SAFE(cudaEventCreate(&end));
        w=buffer<qblock>(blocks.size());
        x=buffer<float>(input.size());
        y=buffer<float>(n*outputs);
        CUDA_SAFE(cudaMemcpy(w,blocks.data(),blocks.size()*sizeof(qblock),cudaMemcpyHostToDevice));
        CUDA_SAFE(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
        hw=buffer<half>(outputs*inner);
        hx=buffer<half>(n*inner);
        qw=buffer<unsigned>(outputs*inner/4);
        qx=buffer<unsigned>(n*inner/4);
        weights_scale=buffer<float>(outputs);
        x_scale=buffer<float>(n);
        acc=buffer<int>(n*outputs);
    }
    ~projection() {
        cudaFree(acc);cudaFree(x_scale);cudaFree(weights_scale);cudaFree(qx);cudaFree(qw);
        cudaFree(hx);cudaFree(hw);cudaFree(y);cudaFree(x);cudaFree(w);
        cudaEventDestroy(begin);cudaEventDestroy(end);cublasDestroy(h);
    }

    template<class PackW,class PackX,class GEMM,class Expand>
    void measure(int pass,const std::string & kind,bool integer,bool cached,bool core,
                 PackW pw, PackX px, GEMM gemm, Expand expand) {
        const std::string tag=kind+"_"+(core?"core":cached?"saved":"all")+"_l"+
               std::to_string(layer)+"n"+std::to_string(n)+"p"+std::to_string(pass);
        auto launch=[&]() {
            if (!cached) pw();
            if (!core) px();
            gemm();
            if (!core) expand();
        };
        if (cached) pw();
        if (core) px();
        for(int i=0;i<3;i++)launch();
        CUDA_SAFE(cudaGetLastError());
        CUDA_SAFE(cudaDeviceSynchronize());
        std::vector<float> times(profile?1:11);
        if (profile) nvtxRangePushA(tag.c_str());
        for (auto & t : times) {
            CUDA_SAFE(cudaEventRecord(begin));
            launch();
            CUDA_SAFE(cudaEventRecord(end));
            CUDA_SAFE(cudaEventSynchronize(end));
            CUDA_SAFE(cudaEventElapsedTime(&t,begin,end));
            check(std::isfinite(t) && t>0,"timing");
        }
        if (profile) nvtxRangePop();
        if (core) expand();
        CUDA_SAFE(cudaGetLastError());
        std::sort(times.begin(),times.end());
        std::vector<float> result(outputs*n);
        CUDA_SAFE(cudaMemcpy(result.data(),y,result.size()*4,cudaMemcpyDeviceToHost));
        auto & expected=control[integer?1:0];
        if (expected.empty()) {
            check(std::all_of(result.begin(),result.end(),[](float a){return std::isfinite(a);}),"finite output");
            expected=result;
        } else {
            check(!std::memcmp(expected.data(),result.data(),result.size()*4),"different output in matching math");
        }
        double sq=0,diff=0,peak=0;
        uint64_t hash=14695981039346656037ULL;
        for (size_t i=0;i<ref.size();++i) {
            float got=result[indices[i]];
            double e=double(got)-ref[i];
            sq+=ref[i]*ref[i];
            diff+=e*e;
            peak=std::max(peak,std::abs(e));
            uint32_t u;
            std::memcpy(&u,&got,4);
            hash=(hash^u)*1099511628211ULL;
        }
        check(sq>0 && diff<sq*0.01,"reference mismatch");
        std::printf("%s,%d,%d,%d,%s,%d,%d,%016llx,%.12g,%.12g,%.4f,%.4f\n",
                    tag.c_str(),pass,layer,n,kind.c_str(),int(cached),int(core),
                    (unsigned long long)hash,std::sqrt(diff/sq),peak,
                    times[times.size()/2]*1000.,times[times.size()*9/10]*1000.);
        std::fflush(stdout);
    }

    void fp16(int pass,int mode) {
        const float one=1.f,zero=0.f;
        measure(pass,"fp16",false,mode>0,mode==2,
            [&] {qkv_half<true><<<outputs*inner/1024,256>>>(w,nullptr,reinterpret_cast<half2 *>(hw));},
            [&] {qkv_half<false><<<n*inner/1024,256>>>(nullptr,(float4*)x,reinterpret_cast<half2 *>(hx));},
            [&] {BLAS_SAFE(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,outputs,n,inner,
                          &one,hw,CUDA_R_16F,inner,hx,CUDA_R_16F,inner,&zero,y,CUDA_R_32F,outputs,
                          CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));},
            [] {});
    }

    void plain(int pass,int mode) {
        const int one=1,zero=0;
        measure(pass,"int8",true,mode>0,mode==2,
            [&] {qkv_pack<true,0><<<outputs,256>>>(w,nullptr,qw,weights_scale);},
            [&] {qkv_pack<false,0><<<n,256>>>(nullptr,(float4*)x,qx,x_scale);},
            [&] {BLAS_SAFE(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,outputs,n,inner,
                          &one,qw,CUDA_R_8I,inner,qx,CUDA_R_8I,inner,&zero,acc,CUDA_R_32I,outputs,
                          CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));},
            [&] {qkv_expand<0><<<dim3(outputs/32,n/32),dim3(32,8)>>>(acc,y,weights_scale,x_scale,n);});
    }

    template<bool Flip>
    void tensor(int pass,bool reorder) {
        packed_lt p(Flip?n:outputs,inner,Flip?outputs:n);
        if (reorder) {
            const uint32_t swizzle=1;
            cublasLtMatmulHeuristicResult_t test{};
            if (cublasLtMatmulAlgoConfigSetAttribute(&p.alg,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                    &swizzle,sizeof(swizzle))!=CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoCheck(p.lt,p.desc,p.a,p.b,p.c,p.c,&p.alg,&test)!=CUBLAS_STATUS_SUCCESS ||
                test.state || test.workspaceSize) return;
        }
        const std::string kind=std::string(Flip?"reverse":"packed")+(reorder?"Sw":"");
        auto * weight=static_cast<unsigned *>(Flip?p.x:p.w);
        auto * input=static_cast<unsigned *>(Flip?p.w:p.x);
        for (int i=0;i<3;++i) {
            int mode=pass ? 2-i : i;
            measure(pass,kind,true,mode>0,mode==2,
                [&] {qkv_pack<true,Flip?2:1><<<outputs,256>>>(w,nullptr,weight,weights_scale);},
                [&] {qkv_pack<false,Flip?1:2><<<n,256>>>(nullptr,(float4*)x,input,x_scale);},
                [&] {p.run();},
                [&] {qkv_expand<Flip?2:1><<<dim3(outputs/32,n/32),dim3(32,8)>>>(
                        static_cast<const int *>(p.y),y,weights_scale,x_scale,n);});
        }
    }

    void run(int pass) {
        for(int j=0;j<6;j++) {
            switch(pass?5-j:j) {
                case 0: for(int i=0;i<3;i++) fp16(pass,pass?2-i:i); break;
                case 1: for(int i=0;i<3;i++) plain(pass,pass?2-i:i); break;
                case 2: tensor<false>(pass,false);break;
                case 3: tensor<true>(pass,false);break;
                case 4: tensor<false>(pass,true);break;
                case 5: tensor<true>(pass,true);break;
            }
        }
    }
};
} // namespace

int main(int argc,char ** argv) try {
    check(argc==4 && (std::string(argv[1])=="time" || std::string(argv[1])=="profile"),
          "qkv_probe time|profile MODEL CAPTURE_DIR");
    bool capture=std::string(argv[1])=="profile";
    cudaDeviceProp prop{};
    CUDA_SAFE(cudaGetDeviceProperties(&prop,0));
    check(prop.major==7 && prop.minor==2 && prop.multiProcessorCount==8,"requires SM72 Xavier");
    std::puts("case,pass,layer,n,kind,cached,core,check,rel_l2,max_abs,median_us,p90_us");
    if (capture) CUDA_SAFE(cudaProfilerStart());
    for (int pass : {0,1}) for (int l : {0,20}) for (int n : {512,2048}) {
        projection test(argv[2],argv[3],pass?20-l:l,pass?2560-n:n,capture);
        test.run(pass);
    }
    if (capture) CUDA_SAFE(cudaProfilerStop());
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"QKV projection: %s\n",e.what());
    return 1;
}
