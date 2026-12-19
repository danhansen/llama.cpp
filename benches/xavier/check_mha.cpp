// Legacy Coder MHA with real K/V strides. Check the GPU result against
// a host double-precision softmax, including masks with padded tails.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
using namespace std;

static void check(ggml_backend_t gpu,int n,int kv,int past){
    constexpr int h=16,dk=192,dv=128;
    auto *ctx=ggml_init({4<<20,nullptr,true});
    auto *q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dk,h,n);
    auto *k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,dk,h,kv);
    auto *v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,dv,h,kv);
    auto *mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,kv,n);
    auto perm=[&](ggml_tensor *t){return ggml_permute(ctx,t,0,2,1,3);};
    const float scale=1.f/sqrtf(dk);
    auto *out=ggml_flash_attn_ext(ctx,perm(q),perm(k),perm(v),mask,scale,0,0);
    ggml_prec_set_acc(out,GGML_PREC_F32);
    if(!ggml_backend_supports_op(gpu,out))throw runtime_error("MHA not dispatched to CUDA");
    auto *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    if(!buf)throw runtime_error("buffer allocation");
    mt19937 rng(72+n+kv);
    vector<float> x(dk*h*n),result(dv*h*n);
    vector<ggml_fp16_t> a(dk*h*kv),b(dv*h*kv),m(n*kv);
    auto value=[&](){return (int(rng()%2049)-1024)/512.f;};
    for(auto &val:x)val=value();
    for(auto &val:a)val=ggml_fp32_to_fp16(value());
    for(auto &val:b)val=ggml_fp32_to_fp16(value());
    for(int i=0;i<n;i++)for(int j=0;j<kv;j++)
        m[i*kv+j]=ggml_fp32_to_fp16(j<=past+i?0.f:-INFINITY);
    ggml_backend_tensor_set(q,x.data(),0,x.size()*4);
    ggml_backend_tensor_set(k,a.data(),0,a.size()*2);
    ggml_backend_tensor_set(v,b.data(),0,b.size()*2);
    ggml_backend_tensor_set(mask,m.data(),0,m.size()*2);
    if(ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS)throw runtime_error("compute failed");
    ggml_backend_tensor_get(out,result.data(),0,result.size()*4);
    double err=0,norm=0,worst=0;
    for(int i=0;i<n;i++)for(int head=0;head<h;head++){
        vector<double> prob(past+i+1);
        for(int j=0;j<=past+i;j++){
            double dot=0;
            for(int l=0;l<dk;l++)dot+=double(x[(i*h+head)*dk+l])*ggml_fp16_to_fp32(a[(j*h+head)*dk+l]);
            prob[j]=dot*scale;
        }
        const double mx=*max_element(prob.begin(),prob.end());
        double sum=0;
        for(double &p:prob)sum+=(p=exp(p-mx));
        for(int l=0;l<dv;l++){
            double ref=0;
            for(int j=0;j<=past+i;j++)ref+=prob[j]*ggml_fp16_to_fp32(b[(j*h+head)*dv+l]);
            ref/=sum;
            double d=result[(i*h+head)*dv+l]-ref;
            worst=max(worst,abs(d));
            err+=d*d;norm+=ref*ref;
        }
    }
    printf("%d,%d,%d,%.8g,%.8g\n",n,kv,past,err/norm,worst);
    if(!(err/norm<5e-4))throw runtime_error("MHA exceeds ggml NMSE limit");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(){
    auto gpu=ggml_backend_cuda_init(0);
    if(!gpu)return 1;
    puts("queries,cache,past,nmse,max_abs");
    check(gpu,1,256,0);
    check(gpu,1,256,237);
    check(gpu,1,4096,4095);
    for(int n:{2,3,8,15,33,128,512})check(gpu,n,512,512-n);
    ggml_backend_free(gpu);
}
