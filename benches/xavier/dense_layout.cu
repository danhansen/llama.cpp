// Change the working set of translations per warp without changing the GPU
// page size. Measure conversion separately. Never modify model storage.
#include "dense_runner.cuh"
#include <cstring>
#include "layout_ref.cuh"

namespace {
__device__ uint32_t mix(uint32_t i) {
    i=(i^0xa58919adu)*0x9e3779b9u;
    i=(i^(i>>16))*0x85ebca6bu;
    return (i^(i>>13))*0xc2b2ae35u;
}

__global__ void sample_weights(uint4 * data,int count,unsigned seed,bool mixed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count*9) return;
    uint32_t z=4u*i+seed;
    uint4 v=make_uint4(mix(z),mix(z+1),mix(z+2),mix(z+3));
    if (i%9==0) {
        // Each 256-value block has its own FP16 scale and offset.
        unsigned m=v.z&63;
        v.x=(v.x&0x03ff03ffu)|0x18002000u;
        v.y=0x01010101u;
        v.z=(m|((m>>4)<<6))*0x01010101u;
        v.w=(1u|((m&15)<<4))*0x01010101u;
        if (mixed && i==9*(count-1)) v.y ^= 0x01000000u;
    }
    data[i]=v;
}

__global__ void sample_input(float * data,int count,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) data[i]=(int(mix(i+seed)>>12)-524288)*(1.f/1048576);
}

// One warp owns 16 rows at one K block. Order 0 only changes the stride
// across rows. Order 1 also groups the words read by one WMMA load. Both
// are permutations of the original bytes and support all Q4_K blocks.
// Order 2 stores the same floating-point scale and minimum used by the
// verifier once per row. It must reject non-uniform blocks.
template<int Stripe,int Order>
__global__ void layout_convert(const block_q4_K * __restrict__ src, uint4 * __restrict__ dst,
                              int blocks, int * rejected) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    int lane=threadIdx.x, g=lane/4, p=lane%4;
    int row=(blockIdx.x*4+threadIdx.y)*16, j=blockIdx.y;
    const auto & u=src[(row+g)*blocks+j], & v=src[(row+g+8)*blocks+j];
    const uint4 lh=*reinterpret_cast<const uint4 *>(&u);
    const uint4 rh=*reinterpret_cast<const uint4 *>(&v);
    bool valid=sm72_dense_shared(lh) && sm72_dense_shared(rh);
    if (!__all_sync(0xffffffffu,valid) && !lane) atomicExch(rejected,1);
    if constexpr (Order==0) {
        for (int i=lane; i<16*9; i+=32) {
            int r=row+i/9;
            int next=(r/Stripe*Stripe)*blocks+j*Stripe+r%Stripe;
            dst[next*9+i%9]=reinterpret_cast<const uint4 *>(src+(r*blocks+j))[i%9];
        }
    } else {
        uint4 * tile=dst+((row/16)*blocks+j)*(Order==1 ? 144 : 136);
        const unsigned * a=reinterpret_cast<const unsigned *>(u.qs)+2*p;
        const unsigned * b=reinterpret_cast<const unsigned *>(v.qs)+2*p;
#pragma unroll
        for (int pair=0; pair<4; ++pair) {
            tile[pair*32+lane]=sm72_dense_words(a,b,pair);
        }
        if (!p) {
            if constexpr (Order==1) {
                tile[128+g]=lh;
                tile[136+g]=rh;
            } else {
                const float2 d0=sm72_dense_dm(lh,0), d1=sm72_dense_dm(rh,0);
                reinterpret_cast<float4 *>(tile+128)[g]=make_float4(d0.x,d0.y,d1.x,d1.y);
            }
        }
    }
#endif
}

struct test_case {
    measurement & r;
    block_q4_K * w;
    uint4 * dst;
    sm72_dense_inputs * tmp;
    float * x;
    float * y;
    float * ref;
    int * rejected;
    int m,k,n,nb;
    size_t size;
    double work;
    std::string suffix;
    bool mixed=false;
    int checked=0;

    test_case(measurement & measurement_,int rows,int inner,int cols) :
            r(measurement_), m(rows), k(inner), n(cols), nb(k/256) {
        check(m%256==0 && k%256==0 && m<=M && k<=M && n>0 && n<=16,"shape");
        size=size_t(m)*nb*144;
        work=2.*m*k*n;
        check(size<200u<<20 && sizeof(sm72_dense_inputs)*nb<(1u<<20),"buffer bounds");
        suffix="_"+std::to_string(m)+"_"+std::to_string(k)+"_"+std::to_string(n);
        auto * pool=static_cast<unsigned char *>(r.a);
        w=reinterpret_cast<block_q4_K *>(pool);
        tmp=reinterpret_cast<sm72_dense_inputs *>(pool+(210u<<20));
        rejected=reinterpret_cast<int *>(pool+(212u<<20));
        dst=reinterpret_cast<uint4 *>(pool+(256u<<20));
        x=static_cast<float *>(r.b);
        y=static_cast<float *>(r.c);
        ref=y+M*16;
        sample_input<<<(k*n+255)/256,256>>>(x,k*n,m+72);
        sm72_dense_pack<32><<<dim3(nb,4),dim3(32,4)>>>(reinterpret_cast<const float4 *>(x),tmp,nb,n);
    }

    void reference(bool mix) {
        mixed=mix;
        sample_weights<<<(m*nb*9+255)/256,256>>>(reinterpret_cast<uint4 *>(w),m*nb,k+19,mixed);
        sm72_dense_imma<32,1,5><<<m/64,dim3(32,4)>>>(w,tmp,ref,nb,m,n);
        CUDA_SAFE(cudaGetLastError());
    }

    void check_output() {
        std::vector<float> a(m*n), b(m*n);
        CUDA_SAFE(cudaMemcpy(a.data(),y,a.size()*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA_SAFE(cudaMemcpy(b.data(),ref,b.size()*sizeof(float),cudaMemcpyDeviceToHost));
        check(std::all_of(a.begin(),a.end(),[](float v){return std::isfinite(v);}),"nonfinite output");
        check(std::count(a.begin(),a.end(),0.f)<int(a.size()/2),"zero test");
        check(!std::memcmp(a.data(),b.data(),a.size()*sizeof(float)),"layout changed output bits");
        checked++;
    }

    void control(const std::string & name) {
        auto launch=[&] { sm72_dense_imma<32,1,5><<<m/64,dim3(32,4)>>>(w,tmp,y,nb,m,n); };
        r.measure(name+suffix,m,k,n,work,size,launch);
        check_output();
    }

    template<int Stripe,int Order,bool Verified>
    void compare(const std::string & name,bool materialize=true) {
        using shape=std::integral_constant<int,Stripe>;
        static_assert(shape::value>0 && 256%Stripe==0);
        const size_t actual=Order==2 ? size/144*136 : size;
        if (materialize) {
            CUDA_SAFE(cudaMemset(rejected,0,sizeof(int)));
            auto convert=[&] {
                layout_convert<Stripe,Order><<<dim3(m/64,nb),dim3(32,4)>>>(w,dst,nb,rejected);
            };
            if (!mixed) r.measure("pack_"+name+suffix,m,k,n,0,size,convert);
            else convert();
            int bad=-1;
            CUDA_SAFE(cudaMemcpy(&bad,rejected,sizeof(int),cudaMemcpyDeviceToHost));
            check(bad==int(mixed),"uniformity detection");
            if (bad && Verified) return;
        }
        check(!mixed || !Verified,"metadata cannot be elided");
        const void * source=Stripe==1 && Order==0 ? static_cast<void *>(w) : static_cast<void *>(dst);
        auto launch=[&] {
            sm72_order_imma<Stripe,Order,Verified><<<m/64,dim3(32,4)>>>(source,tmp,y,nb,m,n);
        };
        CUDA_SAFE(cudaMemset(y,0xff,m*n*sizeof(float)));
        if (mixed) launch();
        else r.measure(name+suffix,m,k,n,work,actual,launch);
        CUDA_SAFE(cudaGetLastError());
        check_output();
    }

    void run() {
        reference(true);
        compare<16,0,false>("block16");
        compare<1,1,false>("words");
        compare<1,2,true>("compact");
        check(checked==2,"mixed block coverage");
        reference(false);
        control("original");
        compare<1,0,true>("validated",false);
        compare<16,0,false>("block16");
        compare<16,0,true>("valid16",false);
        compare<64,0,false>("block64");
        compare<256,0,false>("block256");
        compare<1,1,false>("words");
        compare<1,1,true>("validwords",false);
        compare<1,2,true>("compact");
        control("again");
        check(checked==12,"comparison coverage");
        std::fprintf(stderr,"exact m=%d k=%d n=%d checks=%d floats=%d\n",m,k,n,checked,checked*m*n);
    }
};
} // namespace

int main(int argc,char ** argv) try {
    check(argc==2 && (std::string(argv[1])=="profile" || std::string(argv[1])=="time"),"time|profile");
    measurement runner(std::string(argv[1])=="profile",32,M);
    if (runner.profile) CUDA_SAFE(cudaProfilerStart());
    for (int n : {16,4}) {
        for (int repeat=0; repeat<2; ++repeat) {
            std::vector<std::pair<int,int>> shapes={{M,K},{K,M},{4096,K},{K,4096},{256,K},{K,K}};
            if (repeat) std::reverse(shapes.begin(),shapes.end());
            for (auto shape : shapes) test_case(runner,shape.first,shape.second,n).run();
        }
    }
    if (runner.profile) CUDA_SAFE(cudaProfilerStop());
    return 0;
} catch (const std::exception & ex) {
    std::fprintf(stderr,"dense_layout failed %s\n",ex.what());
    return 1;
}
