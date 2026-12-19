// Controlled Gated DeltaNet tests for the SM72 checkpoint and history kernels.
// Use one sequence for the model path. The larger batches measure only ggml.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;
using Clock = chrono::steady_clock;
constexpr int D = 128, H = 32, G = 16, S = D*D*H, W = D*(2*G+H);
constexpr float eps = 1.e-6f;
const float scale = 1.f/sqrtf(float(D));
enum class method { plain, pending, history };

void check(bool ok, const char * s) {
    if (!ok) throw runtime_error(s);
}

uint64_t digest(const vector<float> & v) {
    uint64_t h = 14695981039346656037ULL;
    for (float x : v) {
        check(isfinite(x),"non-finite output");
        uint32_t bits;
        memcpy(&bits,&x,sizeof(bits));
        h = (h^bits)*1099511628211ULL;
    }
    return h;
}

int physical(int i, bool packed) {
    return packed ? (i/32)*32 + (i%8)*4 + i%32/8 : i;
}

void run(ggml_backend_t gpu, int batch, int n, int limit, method mode,
         const vector<int> & lengths, int layout, bool trace) {
    const bool raw = mode == method::pending, roll = mode == method::history;
    const int slots = roll ? 2*limit : n;
    const int masks = roll ? layout : 0;
    auto * c = ggml_init({4<<20,nullptr,true});
    auto * x = ggml_new_tensor_3d(c,GGML_TYPE_F32,W,n,batch);
    auto split = [&](int off, int h) {
        return ggml_view_4d(c,x,D,h,n,batch,4*D,4*W,4*W*n,4*off);
    };
    auto * qr = split(0,G), * kr = split(D*G,G), * v = split(2*D*G,H);
    auto * alpha = ggml_new_tensor_3d(c,GGML_TYPE_F32,H,n,batch);
    auto * bias = ggml_new_tensor_1d(c,GGML_TYPE_F32,H);
    auto * coef = ggml_new_tensor_1d(c,GGML_TYPE_F32,H);
    auto * logits = ggml_new_tensor_4d(c,GGML_TYPE_F32,1,H,n,batch);
    auto * s = ggml_new_tensor_4d(c,GGML_TYPE_F32,D,D,H,batch);
    auto * dest = ggml_view_3d(c,s,S,batch,1,S*4,S*batch*4,0);
    auto * pk = ggml_new_tensor_4d(c,GGML_TYPE_F32,D,G,slots,batch);
    auto * pv = ggml_new_tensor_4d(c,GGML_TYPE_F32,D,H,slots,batch);
    auto * gb = ggml_new_tensor_4d(c,GGML_TYPE_F32,1,H,2*slots,batch);
    auto * cursor = ggml_new_tensor_1d(c,GGML_TYPE_I32,batch);
    auto * q = ggml_scale(c,ggml_rms_norm(c,qr,eps),scale);
    auto * k = ggml_scale(c,ggml_rms_norm(c,kr,eps),scale);
    auto * a = ggml_mul(c,ggml_softplus(c,ggml_add(c,alpha,bias)),coef);
    auto * g = ggml_reshape_4d(c,a,1,H,n,batch);
    auto * b = ggml_sigmoid(c,logits);
    auto * out = raw || roll ? ggml_gated_delta_net_ext(c,q,k,v,g,b,s,pk,pv,gb,cursor,true) :
                               ggml_gated_delta_net_ext(c,q,k,v,g,b,s,nullptr,nullptr,nullptr,nullptr,false);
    if (roll) out->op_params[3] = 0x52534d31;
    auto * tail = ggml_view_1d(c,out,S*batch,4*n*D*H*batch);
    auto * copy = ggml_cpy(c,tail,dest);
    auto * graph = ggml_new_graph(c);
    for (auto * t : {qr,kr,v,dest,copy}) ggml_build_forward_expand(graph,t);
    if (raw) {
        for (auto * t : {k,v,g,b}) {
            auto * buf = ggml_dup_tensor(c,t);
            ggml_build_forward_expand(graph,ggml_cpy(c,t,buf));
        }
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c,gpu);
    check(buf,"allocation");
    vector<float> qkv(batch*n*W), al(batch*n*H), be(batch*n*H), dt(H), coef_h(H);
    vector<float> state(batch*S), key(batch*slots*G*D), val(batch*slots*H*D), factors(batch*slots*2*H);
    vector<float> scores(batch*n*D*H), next(batch*S);
    mt19937 rng(72+n);
    for (auto * data : {&qkv,&al,&be,&dt,&coef_h}) {
        for (float & z : *data) z = (int(rng()%65536)-32768)/16384.f;
    }
    for (float & z : coef_h) z = -.04f-.2f*fabsf(z);
    for (int i = 0; i < batch*S; ++i) {
        state[i/D*D+physical(i%D,masks&2)] = (int(rng()%65536)-32768)/65536.f;
    }
    for (int i = 0; i < int(key.size()); ++i) {
        key[i/D*D+physical(i%D,masks&1)] = (int(rng()%65536)-32768)/196608.f;
    }
    for (float & z : val) z = (int(rng()%65536)-32768)/65536.f;
    for (int i = 0; i < int(factors.size()); ++i) {
        const float z = (rng()%128)*.001f;
        factors[i] = raw ? (i/H% (slots*2) >= slots ? .75f : -z) : expf(-z);
    }
    const auto upload = [](ggml_tensor * target, const vector<float> & data) {
        check(ggml_nbytes(target)==data.size()*sizeof(float),"input size");
        ggml_backend_tensor_set(target,data.data(),0,ggml_nbytes(target));
    };
    upload(x,qkv);
    upload(alpha,al);
    upload(bias,dt);
    upload(coef,coef_h);
    upload(logits,be);
    const auto launch = [&]() {
        check(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS,"graph compute");
    };
    const auto sync = [&]() {ggml_backend_synchronize(gpu);};
    for (int count : lengths) {
        const int bank = roll ? count%2 : 0;
        const int base = bank*limit;
        const bool flush = roll && count+n>limit;
        upload(s,state);
        if (roll || raw) {
            upload(pk,key);
            upload(pv,val);
            upload(gb,factors);
            vector<int32_t> input(batch,count + 256*bank);
            ggml_backend_tensor_set(cursor,input.data(),0,ggml_nbytes(cursor));
        }
        launch();
        sync();
        ggml_backend_tensor_get(out,scores.data(),0,scores.size()*4);
        ggml_backend_tensor_get(s,next.data(),0,next.size()*4);
        double err=0, norm=0;
        auto compare = [&](double u,double reference) { err+=(u-reference)*(u-reference); norm+=reference*reference; };
        for (int seq : {0,batch-1}) for (int head : {0,15,31}) for (int col : {0,63,127}) {
            const int off = seq*S+(head*D+col)*D;
            array<double,D> st, saved;
            auto state_index = [&](int i) { return off+physical(i,masks&2); };
            for (int i = 0; i < D; ++i) st[i]=state[state_index(i)];
            saved=st;
            for (int j = base; j < base+count; ++j) {
                const int ki=((seq*slots+j)*G+head%G)*D;
                const int gi=(seq*slots*2+j)*H+head;
                const double decay=raw ? exp(double(factors[gi])) : factors[gi];
                double change=val[((seq*slots+j)*H+head)*D+col];
                if (raw) {
                    double kv=0;
                    for (int i=0; i<D; ++i) kv+=st[i]*key[ki+i];
                    change=(change-decay*kv)*factors[gi+slots*H];
                }
                for (int i=0; i<D; ++i) st[i]=decay*st[i]+key[ki+physical(i,masks&1)]*change;
            }
            if (raw || flush) saved=st;
            for (int j = 0; j < n; ++j) {
                const int t=seq*n+j;
                const float * u=qkv.data()+t*W+(head%G)*D, * w=u+G*D;
                double nq=0, nk=0;
                for (int i=0; i<D; ++i) {nq+=double(u[i])*u[i]; nk+=double(w[i])*w[i];}
                const double qs=scale/sqrt(nq/D+eps), ks=scale/sqrt(nk/D+eps);
                const double z=al[t*H+head]+dt[head];
                const double decay=exp((z>20 ? z : log1p(exp(z)))*coef_h[head]);
                double dot=0, y=0;
                for (int i=0; i<D; ++i) dot+=st[i]*(ks*w[i]);
                const float value=qkv[t*W+2*D*G+head*D+col];
                const double delta=(value-decay*dot)/(1.+exp(-double(be[t*H+head])));
                for (int i=0; i<D; ++i) {
                    st[i]=decay*st[i]+delta*(ks*w[i]);
                    y+=st[i]*(qs*u[i]);
                }
                compare(scores[(t*H+head)*D+col],y*scale);
            }
            if (!roll && !raw) saved=st;
            for (int i=0; i<D; ++i) compare(next[state_index(i)],saved[i]);
        }
        const double rel=sqrt(err/norm);
        check(isfinite(rel) && rel<.00005,"CPU reference mismatch");
        const string name=string(roll?"history":raw?"pending":"plain")+"_b"+to_string(batch)+"_n"+
                          to_string(n)+"_l"+to_string(limit)+"_h"+to_string(count);
        for (int i=0; i<4; ++i) launch();
        sync();
        if (trace) nvtxRangePushA(name.c_str());
        vector<double> times(trace?1:11);
        const int repeat = trace?1:max(2,64/batch);
        for (double & us : times) {
            auto start=Clock::now();
            for (int j=0; j<repeat; ++j) launch();
            sync();
            us=chrono::duration<double,micro>(Clock::now()-start).count()/repeat;
        }
        if (trace) nvtxRangePop();
        sort(times.begin(),times.end());
        printf("%s,%d,%d,%d,%d,%d,%d,%016llx,%.9g,%.5f\n",name.c_str(),batch,n,limit,count,bank,int(flush),
               (unsigned long long)digest(scores),rel,times[times.size()/2]);
        fflush(stdout);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}
} // namespace

int main(int argc, char ** argv) try {
    check(argc==4,"replay_lab time|profile 3 max_batch");
    const bool trace=string(argv[1])=="profile";
    const int layout=stoi(argv[2]), max_batch=stoi(argv[3]);
    check((trace || string(argv[1])=="time") && layout==3 && max_batch>=1 && max_batch<=64,"arguments");
    auto gpu=ggml_backend_cuda_init(0);
    check(gpu,"CUDA");
    auto * dev=ggml_backend_get_device(gpu);
    auto * reg=ggml_backend_dev_backend_reg(dev);
    using supports_fn=bool (*)(ggml_backend_dev_t);
    auto supports=(supports_fn)ggml_backend_reg_get_proc_address(reg,"ggml_cuda_sm72_replay_v1");
    check(supports && supports(dev),"matching SM72 backend required");
    puts("case,batch,tokens,limit,count,bank,flush,hash,relative_l2,median_us");
    if (trace) check(cudaProfilerStart()==cudaSuccess,"profile start");
    for (int b=1; b<=max_batch; b*=2) {
        run(gpu,b,1,0,method::plain,{0},layout,trace);
        run(gpu,b,3,3,method::pending,{1,2,3},layout,trace);
        for (int n : {1,3}) {
            run(gpu,b,n,8,method::history,{0,1,2,3,4,5,6,7,8},layout,trace);
            if (b==1) {
                run(gpu,b,n,16,method::history,{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16},layout,trace);
                for (int cap : {3,4,5,6,7,10,12}) {
                    run(gpu,b,n,cap,method::history,{cap},layout,trace);
                }
            }
        }
    }
    if (trace) check(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"replay_lab: %s\n",e.what());
    return 1;
}
