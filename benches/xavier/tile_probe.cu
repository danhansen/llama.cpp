// Real GGUF input rows. Verify every output bit before trusting timings.
#include "dense_runner.cuh"
#include "ggml.h"
#include "gguf.h"
#include <cstring>
#include <fstream>
#include "layout_ref.cuh"
#include "verify_q4.cuh"
#include "tile_q4.cuh"
#include "pair_q4.cuh"

namespace {
// K and V can have only a few 16-row output tiles. Distribute the
// quantization blocks of each tile across a CTA. Retire the contributions
// in their original order, including when the last round is incomplete.
template<int Warps, int Residency, int Preload>
static __global__ void __launch_bounds__(Warps*32, Residency) sm72_split_q4(
        const uint4 * __restrict__ table, const sm72_dense_inputs * __restrict__ x,
        float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Warps >= 1 && Warps <= 16 && (Preload == 1 || Preload == 2 || Preload == 4));
    const int lane = threadIdx.x, warp = threadIdx.y, g = lane/4, p = lane%4;
    const int tile = blockIdx.x;
    extern __shared__ float sums[];
    for (int j = warp; j < blocks; j += Warps) {
        const uint4 * codes = table + (tile*blocks+j)*sm72_t_size<15>::words;
        const auto & inp = x[j];
        float partial[8] = {};
#pragma unroll
        for (int z = 0; z < 4; z += Preload) {
            uint4 raw[Preload];
#pragma unroll
            for (int t = 0; t < Preload; ++t) {
                raw[t] = codes[(z+t)*32+lane];
            }
#pragma unroll
            for (int t = 0; t < Preload; ++t) {
                const int d = 2*(z+t);
                sm72_v_group<0,1>(raw[t], inp.x[d][lane], inp.scale[d][p], partial);
                sm72_v_group<4,1>(raw[t], inp.x[d+1][lane], inp.scale[d+1][p], partial);
            }
        }
        const float4 dm = reinterpret_cast<const float4 *>(codes + 128)[g];
        const float4 sum = inp.sum_block[p];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d = (i&2) ? dm.z : dm.x;
            const float t = (i&2) ? dm.w : dm.y;
            sums[(j*8+i)*32+lane] = d*partial[i] - t*sm72_dense_lane(sum, 2*(i/4)+i%2);
        }
    }
    __syncthreads();
    for (int i = warp; i < 8; i += Warps) {
        const int col = 2*p + 8*(i/4) + i%2;
        if (col < n) {
            float acc = 0.0f;
#pragma unroll 4
            for (int j = 0; j < blocks; ++j) {
                acc += sums[(j*8+i)*32+lane];
            }
            y[col*m + tile*16 + g + 8*((i/2)%2)] = acc;
        }
    }
#endif
}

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
    void init(int cols) {
        n=cols;
        sm72_dense_pack<32><<<dim3(nb,4),dim3(32,4)>>>(static_cast<const float4 *>(r.b),act,nb,n);
        original(ref);
        expected.resize(m*n);
        observed.resize(m*n);
        CUDA_SAFE(cudaMemcpy(expected.data(),ref,m*n*4,cudaMemcpyDeviceToHost));
        check(std::all_of(expected.begin(),expected.end(),[](float v){return std::isfinite(v);}),"reference");
        check(std::count(expected.begin(),expected.end(),0.f)<m*n/2,"degenerate inputs");
    }
    void original(float * out) {
        sm72_dense_imma<32,1,5><<<m/64,dim3(32,4)>>>(w,act,out,nb,m,n);
    }
    void validate(const std::string & label) {
        CUDA_SAFE(cudaGetLastError());
        CUDA_SAFE(cudaMemcpy(observed.data(),y,m*n*4,cudaMemcpyDeviceToHost));
        if (std::memcmp(observed.data(),expected.data(),m*n*4)) {
            for(int i=0;i<m*n;++i) if(std::memcmp(&observed[i],&expected[i],4)){
                fprintf(stderr,"fail %s%s n=%d idx=%d expected=%.9g actual=%.9g\n",label.c_str(),suffix.c_str(),
                        n,i,expected[i],observed[i]);
                break;
            }
            throw std::runtime_error("changed arithmetic");
        }
        ++checked;
    }
    void control(const std::string & label) {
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
        CUDA_SAFE(cudaMemset(y,0xff,m*n*4));
        if (timed) r.measure(std::string(label)+suffix,m,k,n,work,read,launch);
        else launch();
        validate(label);
    }

    template<int Warps, int Residency, int Preload>
    void split(bool timed) {
        const std::string label = "split_w"+std::to_string(Warps)+"r"+std::to_string(Residency)+
                                  "p"+std::to_string(Preload);
        auto launch = [&] {
            sm72_split_q4<Warps, Residency, Preload><<<m/16, dim3(32, Warps), nb*256*sizeof(float)>>>(
                    table, act, y, nb, m, n);
        };
        check(nb > 0 && nb <= 32 && m%16 == 0, "split dimensions");
        CUDA_SAFE(cudaMemset(y, 0xff, m*n*sizeof(float)));
        if (timed) {
            r.measure(label+suffix, m, k, n, work, double(m)*nb*136, launch);
        } else {
            launch();
        }
        validate(label);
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
    for (int n : {16, 4, 7, 13, 15}) {
        gate.n = n;
        const size_t size = m*n*sizeof(float);
        CUDA_SAFE(cudaMemcpy(gate.y, up.expected.data(), size, cudaMemcpyHostToDevice));
        CUDA_SAFE(cudaMemcpy(gate.ref, oracle.data(), size, cudaMemcpyHostToDevice));
        pair_reference<<<(m*n+255)/256,256>>>(gate.y, gate.ref, m*n);
        gate.expected.resize(m*n);
        gate.observed.resize(m*n);
        CUDA_SAFE(cudaMemcpy(gate.expected.data(), gate.y, size, cudaMemcpyDeviceToHost));
        check(std::all_of(gate.expected.begin(), gate.expected.end(), [](float x){return std::isfinite(x);}),
              "pair reference");
        auto pack = [&] {
            sm72_dense_pack<32><<<dim3(nb,4),dim3(32,4)>>>(input, gate.act, nb, n);
        };
        auto run = [&](const std::string & label, auto launch) {
            CUDA_SAFE(cudaMemset(gate.y, 0xff, m*16*sizeof(float)));
            if (n == 16) {
                runner.measure(label+gate.suffix, m, up.k, n, 2*up.work, 2.0*m*nb*136, launch);
            } else {
                launch();
            }
            gate.validate(label);
            if (n < 16) {
                std::vector<unsigned> padding(m*(16-n));
                CUDA_SAFE(cudaMemcpy(padding.data(), gate.y + m*n, padding.size()*sizeof(unsigned), cudaMemcpyDeviceToHost));
                check(std::all_of(padding.begin(), padding.end(), [](unsigned x){return x==0xffffffffu;}), "tail");
            }
        };
        auto baseline = [&] {
            pack();
            sm72_tile_q4<4,5,15,1,1,0,-1><<<m/64,dim3(32,4)>>>(gate.w, up.table, gate.act, gate.y, nb, m, n);
            pack();
            sm72_tile_q4<4,5,15,1,1,0,-1><<<m/64,dim3(32,4)>>>(gate.w, gate.table, gate.act, gate.ref, nb, m, n);
            pair_reference<<<(m*n+255)/256,256>>>(gate.y, gate.ref, m*n);
        };
        run("before", baseline);
        static constexpr pair_trial trials[] = {
            make_pair_trial<2,6,0>(), make_pair_trial<4,3,0>(), make_pair_trial<4,4,0>(),
            make_pair_trial<4,5,0>(), make_pair_trial<8,2,0>(),
            make_pair_trial<2,6,1>(), make_pair_trial<4,3,1>(), make_pair_trial<4,4,1>(),
            make_pair_trial<4,5,1>(), make_pair_trial<8,2,1>(),
            make_pair_trial<2,6,2>(), make_pair_trial<4,3,2>(), make_pair_trial<4,4,2>(),
            make_pair_trial<4,5,2>(), make_pair_trial<8,2,2>(),
        };
        constexpr int count = sizeof(trials)/sizeof(*trials);
        for (int i = 0; i < count; ++i) {
            const auto & t = trials[reverse ? count-1-i : i];
            const std::string label = "pair_m"+std::to_string(t.mode)+"w"+std::to_string(t.warps)+
                                      "r"+std::to_string(t.residency);
            run(label, [&] { pack(); t.launch(up, gate); });
        }
        run("after", baseline);
    }
    check(gate.checked == 85, "pair sweep");
    fprintf(stderr, "confirmed %s checked=%d\n",gate.suffix.c_str(),gate.checked);
}
} // namespace

int main(int argc,char ** argv) try {
    const bool narrow = argc == 4 && std::string(argv[3]) == "--narrow";
    const bool pairs = argc == 4 && std::string(argv[3]) == "--pairs";
    check((argc == 3 || narrow || pairs) && (std::string(argv[1]) == "time" || std::string(argv[1]) == "profile"),
            "time|profile MODEL [--narrow|--pairs]");
    const bool profile=std::string(argv[1])=="profile";
    auto * meta=gguf_init_from_file(argv[2],{true,nullptr});
    std::ifstream model(argv[2],std::ios::binary);
    check(meta && model.good(),"GGUF");
    measurement runner(profile,32,M);
    if (profile) CUDA_SAFE(cudaProfilerStart());
    for (int r=0;r<2;++r) {
        const int layer=r?41:8;
        if (pairs) {
            pair_sweep(runner, meta, model, layer, r);
            continue;
        }
        if (narrow) {
            shape(runner,meta,model,layer,r ? "attn_v" : "attn_k",r).narrow(r);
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
