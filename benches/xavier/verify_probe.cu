// Real GGUF input rows. Verify every output bit before trusting timings.
#include "dense_runner.cuh"
#include "ggml.h"
#include "gguf.h"
#include <cstring>
#include <fstream>
#include "layout_ref.cuh"
#include "verify_q4.cuh"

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

struct shape {
    measurement & r;
    int m,k,n,nb;
    block_q4_K * w;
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
        init(n);
    }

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
    template<int W,int R,int Convert,int Move,int Issue,bool Validated,int Hint=0,int Count=0>
    void attempt(const char * label,bool timed=true) {
        check(!Count||Count==nb,"fixed width");
        auto launch=[&]{
            sm72_v16_q4<W,R,Convert,Move,Issue,Validated,Hint,Count>
                    <<<m/(16*W),dim3(32,W)>>>(w,act,y,nb,m,n);
        };
        CUDA_SAFE(cudaMemset(y,0xff,m*n*4));
        if (timed) r.measure(label+suffix,m,k,n,work,weight,launch);
        else launch();
        validate(label);
    }

    template<int Count>
    void sweep(bool reverse) {
        control("before");
        for (int c=0;c<49;++c) {
            switch (reverse ? 48-c : c) {
                case 0:attempt<4,5,0,0,1,false,0,0>("base"); break;
                case 1:attempt<4,3,0,0,1,false,0,0>("four3"); break;
                case 2:attempt<4,4,0,0,1,false,0,0>("four4"); break;
                case 3:attempt<4,6,0,0,1,false,0,0>("four6"); break;
                case 4:attempt<4,7,0,0,1,false,0,0>("four7"); break;
                case 5:attempt<4,8,0,0,1,false,0,0>("four8"); break;
                case 6:attempt<4,9,0,0,1,false,0,0>("four9"); break;
                case 7:attempt<4,10,0,0,1,false,0,0>("four10"); break;
                case 8:attempt<1,12,0,0,1,false,0,0>("w1r12"); break;
                case 9:attempt<1,16,0,0,1,false,0,0>("w1r16"); break;
                case 10:attempt<1,20,0,0,1,false,0,0>("w1r20"); break;
                case 11:attempt<1,24,0,0,1,false,0,0>("w1r24"); break;
                case 12:attempt<2,6,0,0,1,false,0,0>("w2r6"); break;
                case 13:attempt<2,8,0,0,1,false,0,0>("w2r8"); break;
                case 14:attempt<2,10,0,0,1,false,0,0>("w2r10"); break;
                case 15:attempt<2,12,0,0,1,false,0,0>("w2r12"); break;
                case 16:attempt<8,2,0,0,1,false,0,0>("w8r2"); break;
                case 17:attempt<8,3,0,0,1,false,0,0>("w8r3"); break;
                case 18:attempt<8,4,0,0,1,false,0,0>("w8r4"); break;
                case 19:attempt<4,5,1,0,1,false,0,0>("bias"); break;
                case 20:attempt<4,4,1,0,1,false,0,0>("bias4"); break;
                case 21:attempt<4,6,1,0,1,false,0,0>("bias6"); break;
                case 22:attempt<2,10,1,0,1,false,0,0>("bias2w"); break;
                case 23:attempt<4,5,2,0,1,false,0,0>("biasmov"); break;
                case 24:attempt<4,4,2,0,1,false,0,0>("biasmov4"); break;
                case 25:attempt<4,5,0,1,1,false,0,0>("global"); break;
                case 26:attempt<4,5,0,2,1,false,0,0>("vector"); break;
                case 27:attempt<4,5,0,3,1,false,0,0>("readonly"); break;
                case 28:attempt<4,5,0,0,-1,false,0,0>("ahead"); break;
                case 29:attempt<4,5,0,0,2,false,0,0>("two"); break;
                case 30:attempt<4,5,0,0,4,false,0,0>("all"); break;
                case 31:attempt<4,4,0,0,4,false,0,0>("all4"); break;
                case 32:attempt<4,5,0,0,1,false,1,0>("hint1"); break;
                case 33:attempt<4,5,0,0,1,false,2,0>("hint2"); break;
                case 34:attempt<4,5,0,0,1,false,0,Count>("const"); break;
                case 35:attempt<4,4,0,0,1,false,0,Count>("const4"); break;
                case 36:attempt<1,20,0,0,1,false,0,Count>("constw1"); break;
                case 37:attempt<4,5,0,0,1,true,0,0>("valid"); break;
                case 38:attempt<4,4,0,0,1,true,0,0>("valid4"); break;
                case 39:attempt<4,6,0,0,1,true,0,0>("valid6"); break;
                case 40:attempt<4,7,0,0,1,true,0,0>("valid7"); break;
                case 41:attempt<1,16,0,0,1,true,0,0>("validw1"); break;
                case 42:attempt<2,8,0,0,1,true,0,0>("validw2"); break;
                case 43:attempt<4,5,1,0,1,true,0,0>("validb"); break;
                case 44:attempt<4,4,1,0,1,true,0,0>("validb4"); break;
                case 45:attempt<4,5,0,3,1,true,0,0>("validr"); break;
                case 46:attempt<4,5,0,0,-1,true,0,0>("validx"); break;
                case 47:attempt<4,5,0,0,2,true,0,0>("validt"); break;
                case 48:attempt<4,4,0,0,4,true,0,0>("validall"); break;
            }
        }
        control("after");
        const uint32_t mixed[3]={0x53f21705u,0x17fd3e91u,0xe7563102u};
        for (int i:{0,nb-1,nb*m-1}) CUDA_SAFE(cudaMemcpy(w[i].header+1,mixed,sizeof(mixed),cudaMemcpyHostToDevice));
        init(13);
        attempt<4,5,0,0,1,false>("mixed",false);
        attempt<4,5,1,0,1,false>("mixedadd",false);
        attempt<4,5,0,2,1,false>("mixedshuffle",false);
        check(checked==54,"checks");
        fprintf(stderr,"confirmed %s checked=%d floats=%d\n",suffix.c_str(),checked,
                m*(16*51+3*13));
    }
};
} // namespace

int main(int argc,char ** argv) try {
    check(argc==3 && (std::string(argv[1])=="time" || std::string(argv[1])=="profile"),"time|profile MODEL");
    const bool profile=std::string(argv[1])=="profile";
    auto * meta=gguf_init_from_file(argv[2],{true,nullptr});
    std::ifstream model(argv[2],std::ios::binary);
    check(meta && model.good(),"GGUF");
    measurement runner(profile,32,M);
    if (profile) CUDA_SAFE(cudaProfilerStart());
    for (int r=0;r<2;++r) {
        const int layer=r?41:8;
        for (int j=0;j<6;++j) {
            switch (r?5-j:j) {
                case 0:shape(runner,meta,model,layer,"ffn_up",r).sweep<26>(r);break;
                case 1:shape(runner,meta,model,layer,"ffn_down",r).sweep<78>(r);break;
                case 2:shape(runner,meta,model,layer,"attn_q",r).sweep<26>(r);break;
                case 3:shape(runner,meta,model,layer,"attn_output",r).sweep<16>(r);break;
                case 4:shape(runner,meta,model,layer,"attn_k",r).sweep<26>(r);break;
                case 5:shape(runner,meta,model,layer,"output",r).sweep<26>(r);break;
            }
        }
    }
    if (profile) CUDA_SAFE(cudaProfilerStop());
    gguf_free(meta);
    return 0;
} catch(const std::exception & e) {
    fprintf(stderr,"verify_probe: %s\n",e.what());
    return 1;
}
