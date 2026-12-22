// Real GGUF input rows. Verify every output bit before trusting timings.
#include "dense_runner.cuh"
#include "ggml.h"
#include "gguf.h"
#include <cooperative_groups.h>
#include <cstring>
#include <fstream>
#include <utility>
#include "layout_ref.cuh"
#include "verify_q4.cuh"
#include "tile_q4.cuh"
// The standalone probe has no CUDA backend dependency. Keep its scalar
// SiLU consistent with unary.cuh and compare to a separate pointwise pass.
__device__ __forceinline__ float ggml_cuda_op_silu_single(float x) {
    return x / (1.0f + expf(-x));
}

static __global__ void pair_reference(float * up, const float * gate, int count) {
    const int i = 256*blockIdx.x + threadIdx.x;
    if (i < count) {
        up[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
    }
}

#include "../../ggml/src/ggml-cuda/sm72-verify.cuh"
#include "../../ggml/src/ggml-cuda/sm72-verify-n8.cuh"
#include "../../ggml/src/ggml-cuda/sm72-verify-m8.cuh"
#include "../../ggml/src/ggml-cuda/sm72-verify-mixed.cuh"

namespace {
static __global__ void init_vector(float * data,int count,int k) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    uint32_t v=uint32_t(i+173)*0x9e3779b9u;
    v=(v^(v>>16))*0x85ebca6bu;
    // Signed, unbalanced magnitudes across columns. Include zero and
    // extrema to exercise integer conversion and activation rounding.
    const float x=float(int((v>>8)%32767)-16383)/8192.f;
    data[i]=i/k==0 ? 0.f : i/k==1 ? -1.f : i/k==2 ? 1.f : x;
}

// Check the whole 16-column tile outside the measurement interval. Active
// columns must agree bitwise. The inactive tail must retain its poison.
static void check_projection(const std::string & label, const char * stage, const float * device,
                             const std::vector<float> & expected, std::vector<float> & observed,
                             int m, int n, bool zero = false) {
    const size_t active = size_t(m)*n;
    const size_t count = size_t(m)*16;
    check(n > 0 && n <= 16 && expected.size() >= active, "projection extent");
    observed.resize(count);
    CUDA_SAFE(cudaMemcpy(observed.data(), device, count*sizeof(float), cudaMemcpyDeviceToHost));
    if (!zero && n == 16 && !std::memcmp(observed.data(), expected.data(), count*sizeof(float))) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        unsigned want = 0xffffffffu, got;
        static_assert(sizeof(got) == sizeof(float));
        std::memcpy(&got, &observed[i], sizeof(got));
        if (i < active) {
            if (zero) {
                if (observed[i] == 0.0f) continue; // either sign of zero
                want = 0;
            } else {
                std::memcpy(&want, &expected[i], sizeof(want));
            }
        }
        if (got != want) {
            fprintf(stderr, "fail %s n=%d zero=%d i=%zu stage=%s expected=%08x actual=%08x\n",
                    label.c_str(), n, int(zero), i, stage, want, got);
            throw std::runtime_error("projection mismatch");
        }
    }
}

struct shape {
    measurement & r;
    int m,k,n,nb;
    block_q4_K * w;
    uint4 * table;
    int * rejected;
    sm72_dense_inputs * act;
    float * y;
    float * ref;
    std::vector<float> observed,expected;
    std::string suffix;
    double work,weight;
    int checked=0;

    shape(measurement & runner,gguf_context * meta,std::ifstream & model,int layer,std::string name,int rep) : r(runner) {
        const auto tag=(name=="output" ? "" : "blk."+std::to_string(layer)+".")+name+".weight";
        const int id=gguf_find_tensor(meta,tag.c_str());
        check(id>=0 && gguf_get_tensor_type(meta,id)==GGML_TYPE_Q4_K,"tensor type");
        const auto * dims=gguf_get_tensor_ne(meta,id);
        m=std::min<int>(65536,dims[1]); k=dims[0]; nb=k/256; n=16;
        check(m>0 && k>0 && k<=M && m%128==0 && k%256==0,"shape");
        uint8_t * pool=static_cast<uint8_t *>(runner.a);
        w=reinterpret_cast<block_q4_K *>(pool);
        act=reinterpret_cast<sm72_dense_inputs *>(pool+(320u<<20));
        y=reinterpret_cast<float *>(pool+(400u<<20));
        ref=reinterpret_cast<float *>(pool+(416u<<20));
        float * input=static_cast<float *>(runner.b);
        const size_t size=size_t(m)*nb*sizeof(block_q4_K);
        check(size<(320u<<20) && size<=gguf_get_tensor_size(meta,id) &&
              nb*sizeof(sm72_dense_inputs)<(32u<<20) && size_t(k)*n*4<=size_t(M)*32*2 &&
              size_t(m)*n*4<=(16u<<20) && (432u<<20)<=bytes,"buffers");
        model.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,id));
        std::vector<block_q4_K> data(m*nb);
        check(bool(model.read(reinterpret_cast<char *>(data.data()),size)),"weights");
        for (const auto & u:data) {
            const auto * h=u.header;
            const unsigned t=h[2]&63;
            check(h[1]==0x01010101u && h[2]==(t|((t>>4)<<6))*0x01010101u &&
                  h[3]==(1u|((t&15u)<<4))*0x01010101u,"validated variant requires uniform headers");
        }
        CUDA_SAFE(cudaMemcpy(w,data.data(),size,cudaMemcpyHostToDevice));
        init_vector<<<(k*n+255)/256,256>>>(input,k*n,k);
        suffix="_"+name+"_l"+std::to_string(layer)+"p"+std::to_string(rep);
        work=2.*m*n*k; weight=size;
        rejected=reinterpret_cast<int *>(pool+(450u<<20));
        CUDA_SAFE(cudaMalloc(&table,size));
        init(n);
    }

    ~shape() { cudaFree(table); }
    void init(int cols, int first = 0) {
        check(cols > 0 && cols <= 16 && first >= 0 && first <= 16-cols, "input columns");
        n=cols;
        const float4 * input = static_cast<const float4 *>(r.b) + first*(k/4);
        sm72_dense_pack<32><<<dim3(nb,4),dim3(32,4)>>>(input,act,nb,n);
        original(ref);
        expected.resize(m*n);
        CUDA_SAFE(cudaMemcpy(expected.data(),ref,m*n*4,cudaMemcpyDeviceToHost));
        check(std::all_of(expected.begin(),expected.end(),[](float v){return std::isfinite(v);}),"reference");
        check(std::count(expected.begin(),expected.end(),0.f)<m*n/2,"degenerate inputs");
    }
    void original(float * out) {
        sm72_dense_imma<32,1,5><<<m/64,dim3(32,4)>>>(w,act,out,nb,m,n);
    }
    void poison() {
        CUDA_SAFE(cudaMemset(y, 0xff, size_t(m)*16*sizeof(float)));
    }
    void validate(const std::string & label) {
        CUDA_SAFE(cudaGetLastError());
        check_projection(label+suffix, "output", y, expected, observed, m, n);
        ++checked;
    }
    void control(const std::string & label) {
        poison();
        r.measure(label+suffix,m,k,n,work,weight,[&]{original(y);});
        validate(label);
    }
    template<int Bits,int Stripe,int Order>
    void prepare(const char * label,bool timed=true,bool mixed=false) {
        check((m/16)%Stripe==0,"stripe");
        CUDA_SAFE(cudaMemset(rejected,0,4));
        auto launch=[&]{
            sm72_t_prepare<Bits,Stripe,Order><<<dim3(m/64,nb),dim3(32,4)>>>(w,table,nb,rejected);
        };
        if(timed) r.measure(std::string(label)+suffix,m,k,n,0,weight,launch);
        else launch();
        int flag=-1;
        CUDA_SAFE(cudaMemcpy(&flag,rejected,4,cudaMemcpyDeviceToHost));
        check(flag==int(mixed),"uniform validation");
    }

    template<int W,int R,int Bits,int Convert,int Stripe,int Order,int Preload>
    void attempt(const char * label,bool timed=true) {
        const double read=double(m)*nb*136;
        auto launch=[&]{
            sm72_tile_q4<W,R,Bits,Convert,Stripe,Order,Preload>
                    <<<m/(16*W),dim3(32,W)>>>(w,table,act,y,nb,m,n);
        };
        poison();
        if (timed) r.measure(std::string(label)+suffix,m,k,n,work,read,launch);
        else launch();
        validate(label);
    }

    template<int Warps, int Residency, int Preload, bool Single = false>
    void split(bool timed) {
        check(!Single || n == 1, "one live column");
        const std::string label = (Single ? "one_w" : "split_w")+std::to_string(Warps)+"r"+std::to_string(Residency)+
                                  "p"+std::to_string(Preload);
        auto launch = [&] {
            sm72_split_q4<Warps, Residency, Preload, Single><<<m/16, dim3(32, Warps), nb*(Single ? 16 : 256)*sizeof(float)>>>(
                    table, act, y, nb, m, n);
        };
        check(nb > 0 && nb <= 32 && m%16 == 0, "split dimensions");
        poison();
        if (timed) {
            r.measure(label+suffix, m, k, n, work, double(m)*nb*136, launch);
        } else {
            launch();
        }
        validate(label);
    }

    void single(bool reverse) {
        prepare<15,1,0>("prepare", false);
        // The first three columns are constant fixtures (0, -1, +1).
        // Use distinct signed inputs for the two single-column trials.
        init(1, reverse ? 4 : 3);
        work = 2.0*m*n*k;
        using trial = void (shape::*)(bool);
        static const trial splits[] = {
            &shape::split<13,2,1>,      &shape::split<13,2,1,true>, &shape::split<13,2,2,true>,
            &shape::split<13,2,4,true>, &shape::split<13,3,1,true>, &shape::split<13,3,2,true>,
            &shape::split<8,2,1,true>,  &shape::split<8,3,1,true>,  &shape::split<7,2,1,true>,
            &shape::split<9,2,1,true>,  &shape::split<16,1,1,true>, &shape::split<12,2,1,true>,
        };
        constexpr int count = sizeof(splits)/sizeof(*splits);
        for (int i = 0; i < count; ++i) {
            (this->*splits[reverse ? count-1-i : i])(true);
        }
        check(checked == count, "single-column checks");
        fprintf(stderr, "confirmed %s checked=%d\n", suffix.c_str(), checked);
    }

    void narrow(bool reverse) {
        prepare<15,1,0>("prepare", false);
        for (int cols : {16, 4, 7, 13, 15}) {
            const int before = checked;
            init(cols);
            const bool timed = cols == 16;
            attempt<4,5,15,1,1,0,-1>("resident_before", timed);
            using trial = void (shape::*)(bool);
            static const trial splits[] = {
                &shape::split<4,3,1>,  &shape::split<4,5,1>, &shape::split<6,2,1>,
                &shape::split<7,2,1>,  &shape::split<8,1,1>, &shape::split<8,2,1>,
                &shape::split<8,2,2>,  &shape::split<8,2,4>, &shape::split<9,2,1>,
                &shape::split<12,1,1>, &shape::split<13,1,1>, &shape::split<13,2,1>,
                &shape::split<13,1,4>, &shape::split<16,1,1>,
            };
            constexpr int count = sizeof(splits)/sizeof(*splits);
            for (int i = 0; i < count; ++i) {
                (this->*splits[reverse ? count-1-i : i])(timed);
            }
            attempt<1,8,15,1,1,0,-1>("w1r8", timed);
            attempt<1,12,15,1,1,0,-1>("w1r12", timed);
            attempt<2,5,15,1,1,0,-1>("w2r5", timed);
            attempt<2,6,15,1,1,0,-1>("w2r6", timed);
            attempt<4,3,15,1,1,0,-1>("w4r3", timed);
            attempt<4,5,15,1,1,0,-1>("resident_after", timed);
            check(checked - before == count+7, "checks");
        }
        fprintf(stderr, "confirmed %s checked=%d\n", suffix.c_str(), checked);
    }

    void sweep(bool reverse) {
        control("before");
        for(int c=0;c<18;++c){
            switch(reverse?17-c:c){
            case 0: {
                prepare<0,1,0>("prepare0s1o0");
                for (int pos=0;pos<34;++pos) {
                    switch(reverse?33-pos:pos) {
                        case 0:attempt<4,3,0,0,1,0,-1>("meta0r3"); break;
                        case 1:attempt<4,4,0,0,1,0,-1>("meta0r4"); break;
                        case 2:attempt<4,5,0,0,1,0,-1>("meta0r5"); break;
                        case 3:attempt<4,6,0,0,1,0,-1>("meta0r6"); break;
                        case 4:attempt<4,7,0,0,1,0,-1>("meta0r7"); break;
                        case 5:attempt<1,16,0,0,1,0,-1>("meta0w1r16"); break;
                        case 6:attempt<1,20,0,0,1,0,-1>("meta0w1r20"); break;
                        case 7:attempt<2,8,0,0,1,0,-1>("meta0w2r8"); break;
                        case 8:attempt<2,10,0,0,1,0,-1>("meta0w2r10"); break;
                        case 9:attempt<8,2,0,0,1,0,-1>("meta0w8r2"); break;
                        case 10:attempt<8,3,0,0,1,0,-1>("meta0w8r3"); break;
                        case 11:attempt<4,4,0,0,1,0,1>("meta0earlyr4"); break;
                        case 12:attempt<4,5,0,0,1,0,1>("meta0earlyr5"); break;
                        case 13:attempt<4,4,0,0,1,0,-2>("meta0p2r4"); break;
                        case 14:attempt<4,5,0,0,1,0,-2>("meta0p2r5"); break;
                        case 15:attempt<4,4,0,0,1,0,-4>("meta0p4r4"); break;
                        case 16:attempt<4,5,0,0,1,0,-4>("meta0p4r5"); break;
                        case 17:attempt<4,3,0,1,1,0,-1>("meta1r3"); break;
                        case 18:attempt<4,4,0,1,1,0,-1>("meta1r4"); break;
                        case 19:attempt<4,5,0,1,1,0,-1>("meta1r5"); break;
                        case 20:attempt<4,6,0,1,1,0,-1>("meta1r6"); break;
                        case 21:attempt<4,7,0,1,1,0,-1>("meta1r7"); break;
                        case 22:attempt<1,16,0,1,1,0,-1>("meta1w1r16"); break;
                        case 23:attempt<1,20,0,1,1,0,-1>("meta1w1r20"); break;
                        case 24:attempt<2,8,0,1,1,0,-1>("meta1w2r8"); break;
                        case 25:attempt<2,10,0,1,1,0,-1>("meta1w2r10"); break;
                        case 26:attempt<8,2,0,1,1,0,-1>("meta1w8r2"); break;
                        case 27:attempt<8,3,0,1,1,0,-1>("meta1w8r3"); break;
                        case 28:attempt<4,4,0,1,1,0,1>("meta1earlyr4"); break;
                        case 29:attempt<4,5,0,1,1,0,1>("meta1earlyr5"); break;
                        case 30:attempt<4,4,0,1,1,0,-2>("meta1p2r4"); break;
                        case 31:attempt<4,5,0,1,1,0,-2>("meta1p2r5"); break;
                        case 32:attempt<4,4,0,1,1,0,-4>("meta1p4r4"); break;
                        case 33:attempt<4,5,0,1,1,0,-4>("meta1p4r5"); break;
                    }
                }
                break;
            }
            case 1: {
                prepare<0,4,0>("prepare0s4o0");
                for (int pos=0;pos<2;++pos) {
                    switch(reverse?1-pos:pos) {
                        case 0:attempt<4,5,0,0,4,0,-1>("meta0s4"); break;
                        case 1:attempt<4,5,0,1,4,0,-1>("meta1s4"); break;
                    }
                }
                break;
            }
            case 2: {
                prepare<0,8,0>("prepare0s8o0");
                for (int pos=0;pos<2;++pos) {
                    switch(reverse?1-pos:pos) {
                        case 0:attempt<4,5,0,0,8,0,-1>("meta0s8"); break;
                        case 1:attempt<4,5,0,1,8,0,-1>("meta1s8"); break;
                    }
                }
                break;
            }
            case 3: {
                prepare<15,1,0>("prepare15s1o0");
                for (int pos=0;pos<34;++pos) {
                    switch(reverse?33-pos:pos) {
                        case 0:attempt<4,3,15,0,1,0,-1>("pack0r3"); break;
                        case 1:attempt<4,4,15,0,1,0,-1>("pack0r4"); break;
                        case 2:attempt<4,5,15,0,1,0,-1>("pack0r5"); break;
                        case 3:attempt<4,6,15,0,1,0,-1>("pack0r6"); break;
                        case 4:attempt<4,7,15,0,1,0,-1>("pack0r7"); break;
                        case 5:attempt<1,16,15,0,1,0,-1>("pack0w1r16"); break;
                        case 6:attempt<1,20,15,0,1,0,-1>("pack0w1r20"); break;
                        case 7:attempt<2,8,15,0,1,0,-1>("pack0w2r8"); break;
                        case 8:attempt<2,10,15,0,1,0,-1>("pack0w2r10"); break;
                        case 9:attempt<8,2,15,0,1,0,-1>("pack0w8r2"); break;
                        case 10:attempt<8,3,15,0,1,0,-1>("pack0w8r3"); break;
                        case 11:attempt<4,4,15,0,1,0,1>("pack0earlyr4"); break;
                        case 12:attempt<4,5,15,0,1,0,1>("pack0earlyr5"); break;
                        case 13:attempt<4,4,15,0,1,0,-2>("pack0p2r4"); break;
                        case 14:attempt<4,5,15,0,1,0,-2>("pack0p2r5"); break;
                        case 15:attempt<4,4,15,0,1,0,-4>("pack0p4r4"); break;
                        case 16:attempt<4,5,15,0,1,0,-4>("pack0p4r5"); break;
                        case 17:attempt<4,3,15,1,1,0,-1>("pack1r3"); break;
                        case 18:attempt<4,4,15,1,1,0,-1>("pack1r4"); break;
                        case 19:attempt<4,5,15,1,1,0,-1>("pack1r5"); break;
                        case 20:attempt<4,6,15,1,1,0,-1>("pack1r6"); break;
                        case 21:attempt<4,7,15,1,1,0,-1>("pack1r7"); break;
                        case 22:attempt<1,16,15,1,1,0,-1>("pack1w1r16"); break;
                        case 23:attempt<1,20,15,1,1,0,-1>("pack1w1r20"); break;
                        case 24:attempt<2,8,15,1,1,0,-1>("pack1w2r8"); break;
                        case 25:attempt<2,10,15,1,1,0,-1>("pack1w2r10"); break;
                        case 26:attempt<8,2,15,1,1,0,-1>("pack1w8r2"); break;
                        case 27:attempt<8,3,15,1,1,0,-1>("pack1w8r3"); break;
                        case 28:attempt<4,4,15,1,1,0,1>("pack1earlyr4"); break;
                        case 29:attempt<4,5,15,1,1,0,1>("pack1earlyr5"); break;
                        case 30:attempt<4,4,15,1,1,0,-2>("pack1p2r4"); break;
                        case 31:attempt<4,5,15,1,1,0,-2>("pack1p2r5"); break;
                        case 32:attempt<4,4,15,1,1,0,-4>("pack1p4r4"); break;
                        case 33:attempt<4,5,15,1,1,0,-4>("pack1p4r5"); break;
                    }
                }
                break;
            }
            case 4: {
                prepare<15,4,0>("prepare15s4o0");
                for (int pos=0;pos<2;++pos) {
                    switch(reverse?1-pos:pos) {
                        case 0:attempt<4,5,15,0,4,0,-1>("pack0s4"); break;
                        case 1:attempt<4,5,15,1,4,0,-1>("pack1s4"); break;
                    }
                }
                break;
            }
            case 5: {
                prepare<15,8,0>("prepare15s8o0");
                for (int pos=0;pos<2;++pos) {
                    switch(reverse?1-pos:pos) {
                        case 0:attempt<4,5,15,0,8,0,-1>("pack0s8"); break;
                        case 1:attempt<4,5,15,1,8,0,-1>("pack1s8"); break;
                    }
                }
                break;
            }
            case 6: {
                prepare<15,1,1>("prepare15s1o1");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,15,0,1,1,-1>("pack0o1r4"); break;
                        case 1:attempt<4,5,15,0,1,1,-1>("pack0o1r5"); break;
                        case 2:attempt<4,4,15,1,1,1,-1>("pack1o1r4"); break;
                        case 3:attempt<4,5,15,1,1,1,-1>("pack1o1r5"); break;
                    }
                }
                break;
            }
            case 7: {
                prepare<15,1,2>("prepare15s1o2");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,15,0,1,2,-1>("pack0o2r4"); break;
                        case 1:attempt<4,5,15,0,1,2,-1>("pack0o2r5"); break;
                        case 2:attempt<4,4,15,1,1,2,-1>("pack1o2r4"); break;
                        case 3:attempt<4,5,15,1,1,2,-1>("pack1o2r5"); break;
                    }
                }
                break;
            }
            case 8: {
                prepare<1,1,0>("prepare1s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,1,0,1,0,-1>("mix1c0r4"); break;
                        case 1:attempt<4,5,1,0,1,0,-1>("mix1c0r5"); break;
                        case 2:attempt<4,4,1,1,1,0,-1>("mix1c1r4"); break;
                        case 3:attempt<4,5,1,1,1,0,-1>("mix1c1r5"); break;
                    }
                }
                break;
            }
            case 9: {
                prepare<2,1,0>("prepare2s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,2,0,1,0,-1>("mix2c0r4"); break;
                        case 1:attempt<4,5,2,0,1,0,-1>("mix2c0r5"); break;
                        case 2:attempt<4,4,2,1,1,0,-1>("mix2c1r4"); break;
                        case 3:attempt<4,5,2,1,1,0,-1>("mix2c1r5"); break;
                    }
                }
                break;
            }
            case 10: {
                prepare<4,1,0>("prepare4s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,4,0,1,0,-1>("mix4c0r4"); break;
                        case 1:attempt<4,5,4,0,1,0,-1>("mix4c0r5"); break;
                        case 2:attempt<4,4,4,1,1,0,-1>("mix4c1r4"); break;
                        case 3:attempt<4,5,4,1,1,0,-1>("mix4c1r5"); break;
                    }
                }
                break;
            }
            case 11: {
                prepare<8,1,0>("prepare8s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,8,0,1,0,-1>("mix8c0r4"); break;
                        case 1:attempt<4,5,8,0,1,0,-1>("mix8c0r5"); break;
                        case 2:attempt<4,4,8,1,1,0,-1>("mix8c1r4"); break;
                        case 3:attempt<4,5,8,1,1,0,-1>("mix8c1r5"); break;
                    }
                }
                break;
            }
            case 12: {
                prepare<3,1,0>("prepare3s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,3,0,1,0,-1>("mix3c0r4"); break;
                        case 1:attempt<4,5,3,0,1,0,-1>("mix3c0r5"); break;
                        case 2:attempt<4,4,3,1,1,0,-1>("mix3c1r4"); break;
                        case 3:attempt<4,5,3,1,1,0,-1>("mix3c1r5"); break;
                    }
                }
                break;
            }
            case 13: {
                prepare<12,1,0>("prepare12s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,12,0,1,0,-1>("mix12c0r4"); break;
                        case 1:attempt<4,5,12,0,1,0,-1>("mix12c0r5"); break;
                        case 2:attempt<4,4,12,1,1,0,-1>("mix12c1r4"); break;
                        case 3:attempt<4,5,12,1,1,0,-1>("mix12c1r5"); break;
                    }
                }
                break;
            }
            case 14: {
                prepare<9,1,0>("prepare9s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,9,0,1,0,-1>("mix9c0r4"); break;
                        case 1:attempt<4,5,9,0,1,0,-1>("mix9c0r5"); break;
                        case 2:attempt<4,4,9,1,1,0,-1>("mix9c1r4"); break;
                        case 3:attempt<4,5,9,1,1,0,-1>("mix9c1r5"); break;
                    }
                }
                break;
            }
            case 15: {
                prepare<6,1,0>("prepare6s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,6,0,1,0,-1>("mix6c0r4"); break;
                        case 1:attempt<4,5,6,0,1,0,-1>("mix6c0r5"); break;
                        case 2:attempt<4,4,6,1,1,0,-1>("mix6c1r4"); break;
                        case 3:attempt<4,5,6,1,1,0,-1>("mix6c1r5"); break;
                    }
                }
                break;
            }
            case 16: {
                prepare<7,1,0>("prepare7s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,7,0,1,0,-1>("mix7c0r4"); break;
                        case 1:attempt<4,5,7,0,1,0,-1>("mix7c0r5"); break;
                        case 2:attempt<4,4,7,1,1,0,-1>("mix7c1r4"); break;
                        case 3:attempt<4,5,7,1,1,0,-1>("mix7c1r5"); break;
                    }
                }
                break;
            }
            case 17: {
                prepare<14,1,0>("prepare14s1o0");
                for (int pos=0;pos<4;++pos) {
                    switch(reverse?3-pos:pos) {
                        case 0:attempt<4,4,14,0,1,0,-1>("mix14c0r4"); break;
                        case 1:attempt<4,5,14,0,1,0,-1>("mix14c0r5"); break;
                        case 2:attempt<4,4,14,1,1,0,-1>("mix14c1r4"); break;
                        case 3:attempt<4,5,14,1,1,0,-1>("mix14c1r5"); break;
                    }
                }
                break;
            }
            }
        }
        control("after");
        init(13);
        prepare<0,1,0>("prepare",false);
        attempt<4,5,0,1,1,0,-1>("meta",false);
        prepare<8,1,0>("prepare",false);
        attempt<4,4,8,1,1,0,-1>("mix",false);
        prepare<15,1,0>("prepare",false);
        attempt<4,5,15,0,1,0,-1>("pack",false);
        const uint32_t mixed[3]={0x53f21705u,0x17fd3e91u,0xe7563102u};
        CUDA_SAFE(cudaMemcpy(w[nb*m-1].header+1,mixed,sizeof(mixed),cudaMemcpyHostToDevice));
        prepare<0,1,0>("reject",false,true);
        prepare<8,1,0>("reject",false,true);
        prepare<15,1,0>("reject",false,true);
        check(checked==129,"checks");
        fprintf(stderr,"confirmed %s checked=%d floats=%d\n",suffix.c_str(),checked,
                m*(16*126+3*13));
    }
};

#include "ffn_grid.cuh"

#include "weight_cache.cuh"

struct pair_trial {
    int warps, residency, mode;
    void (*launch)(const shape &, const shape &);
};

template<int W, int R, int P>
constexpr pair_trial make_pair_trial() {
    return { W, R, P, [](const shape & up, const shape & gate) {
        const int grid = gate.m/(16*(P == 2 ? W/2 : W));
        sm72_pair_q4<W,R,P><<<grid,dim3(32,W)>>>(up.table, gate.table, gate.act, gate.y, gate.nb, gate.m, gate.n);
    }};
}

// The two tables own separate allocations. The staging and output buffers
// are reused, so keep each original IMMA result on the host before loading
// the next matrix. Prefixes of these independent columns cover the tails.
void pair_sweep(measurement & runner, gguf_context * meta, std::ifstream & model, int layer, bool reverse) {
    shape up(runner, meta, model, layer, "ffn_up", reverse);
    up.prepare<15,1,0>("up", false);
    shape gate(runner, meta, model, layer, "ffn_gate", reverse);
    gate.prepare<15,1,0>("gate", false);
    check(up.m == gate.m && up.nb == gate.nb && up.m%128 == 0, "paired dimensions");
    const int m = up.m, nb = up.nb;
    const auto oracle = gate.expected;
    const auto * input = static_cast<const float4 *>(runner.b);
    static constexpr pair_trial trials[] = {
        make_pair_trial<2,6,0>(), make_pair_trial<2,8,0>(), make_pair_trial<2,10,0>(),
        make_pair_trial<4,3,0>(), make_pair_trial<4,4,0>(),
        make_pair_trial<4,5,0>(), make_pair_trial<8,2,0>(),
        make_pair_trial<2,6,1>(), make_pair_trial<2,8,1>(), make_pair_trial<2,10,1>(),
        make_pair_trial<4,3,1>(), make_pair_trial<4,4,1>(),
        make_pair_trial<4,5,1>(), make_pair_trial<8,2,1>(),
        make_pair_trial<2,6,2>(), make_pair_trial<4,3,2>(), make_pair_trial<4,4,2>(),
        make_pair_trial<4,5,2>(), make_pair_trial<8,2,2>(),
    };
    constexpr int count = sizeof(trials)/sizeof(*trials);
    constexpr int widths[] = {16, 4, 7, 13, 15};
    for (int n : widths) {
        gate.n = n;
        const size_t size = m*n*sizeof(float);
        CUDA_SAFE(cudaMemcpy(gate.y, up.expected.data(), size, cudaMemcpyHostToDevice));
        CUDA_SAFE(cudaMemcpy(gate.ref, oracle.data(), size, cudaMemcpyHostToDevice));
        pair_reference<<<(m*n+255)/256,256>>>(gate.y, gate.ref, m*n);
        gate.expected.resize(m*n);
        CUDA_SAFE(cudaMemcpy(gate.expected.data(), gate.y, size, cudaMemcpyDeviceToHost));
        check(std::all_of(gate.expected.begin(), gate.expected.end(), [](float x){return std::isfinite(x);}),
              "pair reference");
        auto pack = [&] {
            sm72_dense_pack<32><<<dim3(nb,4),dim3(32,4)>>>(input, gate.act, nb, n);
        };
        auto run = [&](const std::string & label, auto launch) {
            gate.poison();
            if (n == 16) {
                runner.measure(label+gate.suffix, m, up.k, n, 2*up.work, 2.0*m*nb*136, launch);
            } else {
                launch();
            }
            gate.validate(label);
        };
        auto baseline = [&] {
            pack();
            sm72_tile_q4<4,5,15,1,1,0,-1><<<m/64,dim3(32,4)>>>(gate.w, up.table, gate.act, gate.y, nb, m, n);
            pack();
            sm72_tile_q4<4,5,15,1,1,0,-1><<<m/64,dim3(32,4)>>>(gate.w, gate.table, gate.act, gate.ref, nb, m, n);
            pair_reference<<<(m*n+255)/256,256>>>(gate.y, gate.ref, m*n);
        };
        run("before", baseline);
        for (int i = 0; i < count; ++i) {
            const auto & t = trials[reverse ? count-1-i : i];
            const std::string label = "pair_m"+std::to_string(t.mode)+"w"+std::to_string(t.warps)+
                                      "r"+std::to_string(t.residency);
            run(label, [&] { pack(); t.launch(up, gate); });
        }
        run("after", baseline);
    }
    constexpr int expected = (count + 2)*(sizeof(widths)/sizeof(*widths));
    check(gate.checked == expected, "pair sweep");
    fprintf(stderr, "confirmed %s checked=%d\n",gate.suffix.c_str(),gate.checked);
}
// The occupancy API reports the resource ceiling for this compiled
// kernel. It does not sample active warps or cache hits.
template<typename Kernel>
void resources(const std::string & label, Kernel fn, int warps) {
    cudaFuncAttributes attr{};
    int blocks = 0;
    CUDA_SAFE(cudaFuncGetAttributes(&attr,fn));
    CUDA_SAFE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,warps*32,0));
    std::fprintf(stderr,"resources,%s,%d,%d,%zu,%zu,%d\n",label.c_str(),warps,attr.numRegs,
                 attr.sharedSizeBytes,attr.localSizeBytes,blocks);
}

#include "activation_panels.cuh"
#include "verification_mixed.cuh"
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__*100 + __CUDACC_VER_MINOR__ >= 1206)
#define SM72_PROBE_CAPS
#include "verification_caps.cuh"
#endif

template<int Groups, bool Pair, int Halves, int Warps, int Target>
void m8_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    constexpr int stride = 8*Halves*Warps/(Pair ? 2 : 1);
    check(n == 32*Groups && a.m%stride == 0, "8x32 projection");
    auto fn = sm72_m8_q4<Groups,Pair,Halves,Warps,Target>;
    if (describe) return resources(label,fn,Warps);
    fn<<<a.m/stride,dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m);
}

void device_limits() {
    cudaDeviceProp p{};
    CUDA_SAFE(cudaGetDeviceProperties(&p,0));
    std::fprintf(stderr,"limits,%d,%d,%d,%d,%d,%zu,%zu,%d,%d,%zu,%zu\n",p.multiProcessorCount,
                 p.warpSize,p.maxThreadsPerMultiProcessor,p.regsPerMultiprocessor,p.regsPerBlock,
                 p.sharedMemPerMultiprocessor,p.sharedMemPerBlockOptin,p.l2CacheSize,p.memoryBusWidth,
                 sizeof(sm72_dense_inputs),sizeof(uint4)*sm72_t_size<15>::words);
}

template<int Groups, bool Pair, int Warps, int Minimum>
void n8_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    const int stride = Warps*(Pair ? 16 : 32);
    auto kernel = sm72_n8_q4<Groups,Pair,Warps,Minimum>;
    if (describe) return resources(label,kernel,Warps);
    kernel<<<(a.m+stride-1)/stride,dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m,n);
}

// Compare against independent launches of the shipping 16-column kernels.
// The input allocation for this sweep holds 64 FP32 columns.
enum class sweep_kind { wide, m8, mixed, caps };

template<int n, bool Pair, sweep_kind Sweep = sweep_kind::wide>
void wide_trial(shape & a, shape * b, bool reverse) {
    constexpr int Tiles = (n+15)/16, Groups = (n+7)/8;
    const int k = a.k, m = a.m, nb = a.nb;
    check((!Pair || (b && b->m == m && b->k == k)) && m%64 == 0 && k <= M &&
          sizeof(sm72_dense_inputs)*Tiles*nb < (32u<<20) && size_t(16*Tiles)*m*sizeof(float) <= (16u<<20),
          "wide dimensions");
    const uint4 * gate = Pair ? b->table : nullptr;
    init_vector<<<(k*n+255)/256,256>>>(static_cast<float *>(a.r.b),k*n,k);
    sm72_dense_pack<32><<<dim3(nb,Tiles*4),dim3(32,4)>>>(static_cast<const float4 *>(a.r.b),a.act,nb,n);
    for (int t = 0; t < Tiles; ++t) {
        if constexpr (Pair) {
            sm72_pair_q4<2,6,0><<<m/32,dim3(32,2)>>>(a.table,gate,a.act+t*nb,a.ref+t*16*m,nb,m,16);
        } else {
            sm72_tile_q4<4,5,15,1,1,0,-1><<<m/64,dim3(32,4)>>>(a.w,a.table,a.act+t*nb,a.ref+t*16*m,nb,m,16);
        }
    }
    const size_t bytes_out = size_t(n)*m*sizeof(float);
    a.expected.resize(n*m);
    a.observed.resize(n*m);
    CUDA_SAFE(cudaMemcpy(a.expected.data(),a.ref,bytes_out,cudaMemcpyDeviceToHost));
    check(std::all_of(a.expected.begin(),a.expected.end(),[](float x){return std::isfinite(x);}),"wide reference");
    // Use the same row count, pack and reference for each compiled schedule.
    // Vary the requested warp residency around each observed register limit.
    using trial = void (*)(shape &,const uint4 *,int,const std::string &,bool);
    struct entry { std::string label; trial launch; };
    std::vector<entry> trials;
    if constexpr (Sweep == sweep_kind::caps) {
#ifdef SM72_PROBE_CAPS
        static_assert(n%16 == 0);
        if constexpr (n == 16 && !Pair) {
            add_caps<Tiles,Pair>(trials,std::integer_sequence<int,72,80,88,96,104,112,120,128>{});
        } else if constexpr (n == 64) {
            add_caps<Tiles,Pair>(trials,std::integer_sequence<int,120,128,136,144,152,160,176,192>{});
        } else {
            add_caps<Tiles,Pair>(trials,std::integer_sequence<int,112,120,128,136,144,152,160,168>{});
        }
        if constexpr (Tiles > 1) {
            trials.push_back({"bound4x",bounded_trial<Tiles,Pair,4>});
            if constexpr (Tiles == 2) trials.push_back({"bound5x",bounded_trial<Tiles,Pair,5>});
            if constexpr (Tiles == 3) trials.push_back({"bound2x",bounded_trial<Tiles,Pair,2>});
            if constexpr (Tiles == 4) trials.push_back({"bound3x",bounded_trial<Tiles,Pair,3>});
        }
        // Repeat a rectangular alternative in the same run as the square
        // controls. The labels retain both warp count and residency target.
        if constexpr (n == 32) trials.push_back({"n8w2r8x",n8_trial<4,Pair,2,8>});
        if constexpr (n == 48 && Pair) trials.push_back({"mixw2r8x",mixed_trial<48,Pair,2,8>});
        if constexpr (n == 48 && !Pair) trials.push_back({"mixw4r16x",mixed_trial<48,Pair,4,16>});
        if constexpr (n == 64 && Pair) trials.push_back({"m8h2w2r12x",m8_trial<2,Pair,2,2,12>});
        if constexpr (n == 64 && !Pair) trials.push_back({"m8h2w4r12x",m8_trial<2,Pair,2,4,12>});
#endif
    } else if constexpr (Sweep == sweep_kind::mixed && n == 16) {
        static_assert(Pair);
        // The square control already uses two warps, six blocks and mode zero.
        trials = {
            {"regw2b7m0x",pair_trial<2,7,0>}, {"regw2b8m0x",pair_trial<2,8,0>},
            {"regw4b3m0x",pair_trial<4,3,0>}, {"regw4b4m0x",pair_trial<4,4,0>},
            {"regw2b6m1x",pair_trial<2,6,1>}, {"regw2b7m1x",pair_trial<2,7,1>},
            {"regw2b8m1x",pair_trial<2,8,1>}, {"regw4b3m1x",pair_trial<4,3,1>},
            {"regw4b4m1x",pair_trial<4,4,1>},
        };
    } else if constexpr (Sweep == sweep_kind::mixed) {
        static_assert(n == 20 || n == 24 || n == 48);
        constexpr int span = n <= 24 ? 24 : 48;
        trials = {
            {"mixw2r8x",mixed_trial<span,Pair,2,8>},   {"mixw4r8x",mixed_trial<span,Pair,4,8>},
            {"mixw2r12x",mixed_trial<span,Pair,2,12>}, {"mixw4r12x",mixed_trial<span,Pair,4,12>},
            {"mixw2r16x",mixed_trial<span,Pair,2,16>}, {"mixw4r16x",mixed_trial<span,Pair,4,16>},
        };
        if constexpr (n <= 24) {
            trials.push_back({"n8w2r12x",n8_trial<3,Pair,2,12>});
            trials.push_back({"n8w4r12x",n8_trial<3,Pair,4,12>});
        }
    } else if constexpr (Sweep == sweep_kind::m8) {
        static_assert(n == 32 || n == 64);
        constexpr int span = n/32;
        trials = {
            {"m8h1w2r8x",m8_trial<span,Pair,1,2,8>},   {"m8h1w4r8x",m8_trial<span,Pair,1,4,8>},
            {"m8h1w2r12x",m8_trial<span,Pair,1,2,12>}, {"m8h1w4r12x",m8_trial<span,Pair,1,4,12>},
            {"m8h1w2r16x",m8_trial<span,Pair,1,2,16>}, {"m8h1w4r16x",m8_trial<span,Pair,1,4,16>},
            {"m8h2w2r8x",m8_trial<span,Pair,2,2,8>},   {"m8h2w4r8x",m8_trial<span,Pair,2,4,8>},
            {"m8h2w2r12x",m8_trial<span,Pair,2,2,12>}, {"m8h2w4r12x",m8_trial<span,Pair,2,4,12>},
            {"m8h2w2r16x",m8_trial<span,Pair,2,2,16>}, {"m8h2w4r16x",m8_trial<span,Pair,2,4,16>},
        };
        if constexpr (n == 32) trials.push_back({"n8w2r8x",n8_trial<4,Pair,2,8>});
    } else if constexpr (Groups <= 4) {
        constexpr int minimum = Groups == 1 ? 16 : Groups == 2 ? 12 : 8;
        auto add = [&](int minimum_warps, trial two, trial four) {
            const std::string suffix = "r"+std::to_string(minimum_warps)+"x";
            trials.push_back({"n8w2"+suffix,two});
            trials.push_back({"n8w4"+suffix,four});
        };
        add(minimum,   n8_trial<Groups,Pair,2,minimum>,   n8_trial<Groups,Pair,4,minimum>);
        add(minimum+4, n8_trial<Groups,Pair,2,minimum+4>, n8_trial<Groups,Pair,4,minimum+4>);
        add(minimum+8, n8_trial<Groups,Pair,2,minimum+8>, n8_trial<Groups,Pair,4,minimum+8>);
    }
    constexpr int controls = Tiles > 1 ? 2 : 1;
    const int cases = controls + int(trials.size());
    for (int pass = 0; pass < cases; ++pass) {
        const int mode = reverse ? cases-1-pass : pass;
        const int variant = mode-controls;
        const std::string kind = variant >= 0 ? trials[variant].label : mode == 0 ? "tiles" : "reuse";
        const std::string label = kind + std::to_string(n) + a.suffix;
        auto run = [&](bool describe) {
            if (variant >= 0) return trials[variant].launch(a,gate,n,label,describe);
            if constexpr (Tiles > 1) {
                if (mode == 1) {
                    auto kernel = sm72_multi_q4<Tiles,Pair>;
                    if (describe) return resources(label,kernel,4);
                    kernel<<<m/(Pair ? 32 : 64),dim3(32,4)>>>(a.table,gate,a.act,a.y,nb,m,n);
                    return;
                }
            }
            if constexpr (Pair) {
                auto kernel = sm72_pair_q4<2,6,0,false,(Tiles>1)>;
                if (describe) return resources(label,kernel,2);
                kernel<<<dim3(m/32,Tiles),dim3(32,2)>>>(a.table,gate,a.act,a.y,nb,m,n);
            } else {
                auto kernel = sm72_tile_q4<4,5,15,1,1,0,-1,false,false,(Tiles>1)>;
                if (describe) return resources(label,kernel,4);
                kernel<<<dim3(m/64,Tiles),dim3(32,4)>>>(a.w,a.table,a.act,a.y,nb,m,n);
            }
        };
        run(true);
        auto launch = [&] { run(false); };
        auto validate = [&] {
            CUDA_SAFE(cudaMemcpy(a.observed.data(),a.y,bytes_out,cudaMemcpyDeviceToHost));
            check(std::memcmp(a.expected.data(),a.observed.data(),bytes_out)==0,"wide arithmetic");
            if (n < 16*Tiles) {
                std::vector<unsigned> guard((16*Tiles-n)*m);
                CUDA_SAFE(cudaMemcpy(guard.data(), a.y+n*m, guard.size()*sizeof(unsigned), cudaMemcpyDeviceToHost));
                check(std::all_of(guard.begin(),guard.end(),[](unsigned v){ return v == ~0u; }),"wide tail store");
            }
        };
        CUDA_SAFE(cudaMemset(a.y,0xff,size_t(16*Tiles)*m*sizeof(float)));
        launch();
        validate();
        const double weights = double(m)*nb*136*(Pair ? 2 : 1);
        a.r.measure(label,m,k,n,2.*m*k*n*(Pair ? 2 : 1),weights,launch);
        validate();
    }
}

template<bool Pair>
void wide_trials(shape & a, shape * b, bool reverse, sweep_kind sweep) {
    if (sweep == sweep_kind::caps) {
#ifdef SM72_PROBE_CAPS
        wide_trial<16,Pair,sweep_kind::caps>(a,b,reverse);
        wide_trial<32,Pair,sweep_kind::caps>(a,b,reverse);
        wide_trial<48,Pair,sweep_kind::caps>(a,b,reverse);
        wide_trial<64,Pair,sweep_kind::caps>(a,b,reverse);
#else
        check(false,"--caps requires nvcc 12.6 or newer");
#endif
        return;
    }
    if (sweep == sweep_kind::mixed) {
        if constexpr (Pair) wide_trial<16,Pair,sweep_kind::mixed>(a,b,reverse);
        wide_trial<20,Pair,sweep_kind::mixed>(a,b,reverse);
        wide_trial<24,Pair,sweep_kind::mixed>(a,b,reverse);
        wide_trial<48,Pair,sweep_kind::mixed>(a,b,reverse);
        return;
    }
    if (sweep == sweep_kind::m8) {
        wide_trial<32,Pair,sweep_kind::m8>(a,b,reverse);
        wide_trial<64,Pair,sweep_kind::m8>(a,b,reverse);
        return;
    }
    wide_trial<8,Pair>(a,b,reverse);
    wide_trial<12,Pair>(a,b,reverse);
    wide_trial<16,Pair>(a,b,reverse);
    wide_trial<20,Pair>(a,b,reverse);
    wide_trial<24,Pair>(a,b,reverse);
    wide_trial<28,Pair>(a,b,reverse);
    wide_trial<32,Pair>(a,b,reverse);
    wide_trial<48,Pair>(a,b,reverse);
    wide_trial<64,Pair>(a,b,reverse);
}

// The narrow K/V projections split K across warps. Check that the last
// few columns are retired exactly once with no writes past the logical end.
void wide_split_check(shape & a) {
    const int m = a.m, nb = a.nb;
    const size_t scratch = nb*256*sizeof(float);
    check(m <= 256 && nb >= 13 && nb <= 32, "split dimensions");
    for (int n : {20, 24, 28, 32, 48, 64}) {
        const int tiles = (n+15)/16;
        const size_t bytes = size_t(m)*tiles*16*sizeof(float);
        init_vector<<<(a.k*n+255)/256,256>>>(static_cast<float *>(a.r.b),a.k*n,a.k);
        sm72_dense_pack<32><<<dim3(nb,tiles*4),dim3(32,4)>>>(static_cast<const float4 *>(a.r.b),a.act,nb,n);
        CUDA_SAFE(cudaMemset(a.ref,0xff,bytes));
        CUDA_SAFE(cudaMemset(a.y,0xff,bytes));
        for (int t = 0; t < tiles; ++t) {
            sm72_split_q4<13,2,1><<<m/16,dim3(32,13),scratch>>>(
                a.table,a.act+t*nb,a.ref+t*16*m,nb,m,std::min(n-t*16,16));
        }
        sm72_split_q4<13,2,1,false,true><<<dim3(m/16,tiles),dim3(32,13),scratch>>>(
            a.table,a.act,a.y,nb,m,n);
        CUDA_SAFE(cudaGetLastError());
        a.expected.resize(bytes/sizeof(float));
        a.observed.resize(a.expected.size());
        CUDA_SAFE(cudaMemcpy(a.expected.data(),a.ref,bytes,cudaMemcpyDeviceToHost));
        CUDA_SAFE(cudaMemcpy(a.observed.data(),a.y,bytes,cudaMemcpyDeviceToHost));
        check(std::all_of(a.expected.begin(),a.expected.begin()+n*m,[](float v){return std::isfinite(v);}),
              "split reference");
        // A shared store-guard bug could overwrite both tails identically.
        // Require the reference padding to retain its original byte pattern
        // before comparing the complete tile, including the candidate tail.
        const auto * ref = reinterpret_cast<const unsigned char *>(a.expected.data());
        check(std::all_of(ref+size_t(n)*m*sizeof(float),ref+bytes,[](unsigned char v){return v == 0xff;}),
              "split reference tail store");
        check(std::memcmp(a.expected.data(),a.observed.data(),bytes)==0,"split arithmetic or tail");
    }
}

void wide_sweep(measurement & runner, gguf_context * meta, std::ifstream & model, int layer, bool reverse, sweep_kind sweep) {
    if (sweep != sweep_kind::m8) {
        shape kv(runner,meta,model,layer,reverse ? "attn_v" : "attn_k",reverse);
        kv.prepare<15,1,0>("kv",false);
        wide_split_check(kv);
    }
    {
        shape up(runner,meta,model,layer,"ffn_up",reverse);
        up.prepare<15,1,0>("up",false);
        shape gate(runner,meta,model,layer,"ffn_gate",reverse);
        gate.prepare<15,1,0>("gate",false);
        wide_trials<true>(up,&gate,reverse,sweep);
    }
    for (const char * name : {"ffn_down","attn_q","output"}) {
        shape matrix(runner,meta,model,layer,name,reverse);
        matrix.prepare<15,1,0>(name,false);
        wide_trials<false>(matrix,nullptr,reverse,sweep);
    }
    if (sweep == sweep_kind::m8) {
        std::fprintf(stderr,"confirmed m8 layer=%d checked=116\n",layer);
        return;
    }
    std::fprintf(stderr,"confirmed split layer=%d checked=6\n",layer);
    if (sweep == sweep_kind::caps) std::fprintf(stderr,"confirmed caps layer=%d checked=192\n",layer);
    else if (sweep == sweep_kind::mixed) std::fprintf(stderr,"confirmed mixed layer=%d checked=122\n",layer);
    else std::fprintf(stderr,"confirmed wide layer=%d checked=228\n",layer);
}
} // namespace

int main(int argc,char ** argv) try {
    const bool m8 = argc == 4 && std::string(argv[3]) == "--m8";
    const bool mixed = argc == 4 && std::string(argv[3]) == "--mixed";
    const bool caps = argc == 4 && std::string(argv[3]) == "--caps";
    const bool wide = caps || m8 || mixed || (argc == 4 && std::string(argv[3]) == "--wide");
    const bool routes = argc == 4 && std::string(argv[3]) == "--routes";
    const bool ordered = argc == 4 && std::string(argv[3]) == "--ordered";
    const bool panels = routes || ordered || (argc == 4 && std::string(argv[3]) == "--panels");
    const bool single = argc == 4 && std::string(argv[3]) == "--one";
    const bool narrow = argc == 4 && std::string(argv[3]) == "--narrow";
    const bool cache = argc == 4 && std::string(argv[3]) == "--cache";
    const bool pairs = argc == 4 && std::string(argv[3]) == "--pairs";
    const bool even = argc == 4 && std::string(argv[3]) == "--grid-even";
    const bool grid = even || (argc == 4 && std::string(argv[3]) == "--grid");
    check((argc == 3 || narrow || single || pairs || grid || cache || wide || panels) && (std::string(argv[1]) == "time" || std::string(argv[1]) == "profile"),
            "time|profile MODEL [--narrow|--one|--pairs|--grid|--grid-even|--cache|--wide|--panels|--routes|--ordered|--m8|--mixed|--caps]");
    const bool profile=std::string(argv[1])=="profile";
    auto * meta=gguf_init_from_file(argv[2],{true,nullptr});
    std::ifstream model(argv[2],std::ios::binary);
    check(meta && model.good(),"GGUF");
    measurement runner(profile,wide ? 128 : 32,M);
    if (wide || panels) device_limits();
    if (profile) CUDA_SAFE(cudaProfilerStart());
    for (int r=0;r<2;++r) {
        const int layer=r?41:8;
        if (panels) {
            const auto mode = ordered ? panel_mode::ordered : routes ? panel_mode::routes : panel_mode::original;
            panel_sweep(runner,meta,model,layer,r,mode);
            continue;
        }
        if (wide) {
            const auto sweep = caps ? sweep_kind::caps : m8 ? sweep_kind::m8 :
                               mixed ? sweep_kind::mixed : sweep_kind::wide;
            wide_sweep(runner,meta,model,layer,r,sweep);
            continue;
        }
        if (cache) {
            cache_projections(runner,meta,model,layer,r);
            continue;
        }
        if (grid) {
            grid_sweep(runner, meta, model, layer, r, even);
            continue;
        }
        if (pairs) {
            pair_sweep(runner, meta, model, layer, r);
            continue;
        }
        if (narrow || single) {
            shape trial(runner,meta,model,layer,r ? "attn_v" : "attn_k",r);
            if (single) trial.single(r);
            else trial.narrow(r);
            continue;
        }
        for (int j=0;j<6;++j) {
            switch (r?5-j:j) {
                case 0:shape(runner,meta,model,layer,"ffn_up",r).sweep(r);break;
                case 1:shape(runner,meta,model,layer,"ffn_down",r).sweep(r);break;
                case 2:shape(runner,meta,model,layer,"attn_q",r).sweep(r);break;
                case 3:shape(runner,meta,model,layer,"attn_output",r).sweep(r);break;
                case 4:shape(runner,meta,model,layer,"attn_k",r).sweep(r);break;
                case 5:shape(runner,meta,model,layer,"output",r).sweep(r);break;
            }
        }
    }
    if (profile) CUDA_SAFE(cudaProfilerStop());
    gguf_free(meta);
    return 0;
} catch(const std::exception & e) {
    fprintf(stderr,"tile_probe: %s\n",e.what());
    return 1;
}
