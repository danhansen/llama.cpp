// Feed every byte value to each standalone program, inspect every output,
// then time repeated single-job calls with registered device-resident I/O.
#include "dla_roundtrip.cuh"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <fstream>
#include <cmath>
#include <array>
using namespace trip;
struct Probe {
    std::vector<unsigned char> blob;
    std::array<int,256> observed{};
    bool checked=false;
    Engine dev{0};
    Allocation x,y;
    Mapping in,out;
    cudlaTask job{};
    const uint64_t *input=nullptr;
    size_t n;
    string op;
    Probe(string op,size_t n,const string &path):n(n),op(op){
        std::ifstream src(path,std::ios::binary|std::ios::ate);
        require(bool(src) && src.tellg()>0 && src.tellg()<=(128<<20),"loadable "+path);
        blob.resize(size_t(src.tellg()));src.seekg(0);
        require(bool(src.read((char*)blob.data(),blob.size())),"read");
        RT_CHECK(cudlaModuleLoadFromMemory(dev.d,blob.data(),blob.size(),&dev.mod,0));
        for(int j=0;j<2;j++){
            cudlaModuleTensorDescriptor d{};cudlaModuleAttribute a{};
            RT_CHECK(cudlaModuleGetAttributes(dev.mod,j?CUDLA_NUM_OUTPUT_TENSORS:CUDLA_NUM_INPUT_TENSORS,&a));
            require((j?a.numOutputTensors:a.numInputTensors)==1,"tensor count");
            if(j)a.outputTensorDesc=&d;else a.inputTensorDesc=&d;
            RT_CHECK(cudlaModuleGetAttributes(dev.mod,j?CUDLA_OUTPUT_TENSOR_DESCRIPTORS:CUDLA_INPUT_TENSOR_DESCRIPTORS,&a));
            require(d.size==n && d.n==1 && d.c==32 && d.w==64 && d.h*2048ull==n &&
              d.dataFormat==CUDLA_DATA_FORMAT_NCxHWx && d.stride[1]==2048 && d.stride[2]==n && unsigned(d.dataType)==CUDLA_DATA_TYPE_INT8,"CHW32 shape");
        }
        x.create("device",n); y.create("device",n);
        in.reg(dev,x,n); out.reg(dev,y,n); input=in.p;
        job.moduleHandle=dev.mod; job.numInputTensors=job.numOutputTensors=1;
        job.inputTensor=&input;job.outputTensor=&out.p;
    }
    void run(){
        RT_CHECK(cudlaSubmitTask(dev.d,&job,1,dev.stream.s,0));
        dev.stream.sync();
        RT_CHECK(cudlaGetLastError(dev.d));
    }
    double reference(double z){
        if(op=="identity")return z;
        if(op=="relu")return std::max(z,0.);
        if(op=="sigmoid")return 1/(1+std::exp(-z));
        if(op=="tanh")return std::tanh(z);
        if(op=="silu" || op=="silu1")return z/(1+std::exp(-z));
        if(op=="quick")return z/(1+std::exp(-1.702*z));
        if(op=="gelu")return 0.5*z*std::erfc(-z/std::sqrt(2.0));
        throw std::runtime_error("op");
    }
    void verify(){
        std::vector<signed char> a(n),b(n);
        std::array<int,256> lut;lut.fill(999);
        for(int i=0;i<2;i++){
            for(size_t j=0;j<n;j++)a[j]=int((j*103+i*53)%256)-128;
            RT_CHECK(cudaMemcpyAsync(x.ptr,a.data(),n,cudaMemcpyHostToDevice,dev.stream.s));
            RT_CHECK(cudaMemsetAsync(y.ptr,0xa5,n,dev.stream.s));run();
            RT_CHECK(cudaMemcpy(b.data(),y.ptr,n,cudaMemcpyDeviceToHost));
            for(size_t j=0;j<n;j++){
                int &elem=lut[128+int(a[j])];
                if(elem==999)elem=b[j];
                require(elem==b[j],"inconsistent element");
            }
        }
        require(!checked || lut==observed,"changed result for "+op);
        observed=lut;
        checked=true;
        double scale=(op=="sigmoid" || op=="tanh")?1.:8.;
        double max_abs=0,sq=0; int exact=0,worst=0;
        for(int q=-128;q<128;q++){
            int o=lut[q+128];double ref=reference(q*8./127.);
            double err=o*scale/127.-ref;max_abs=std::max(max_abs,std::abs(err));sq+=err*err;
            int ideal=std::max(-128,std::min(127,int(std::nearbyint(ref*127./scale))));
            worst=std::max(worst,std::abs(o-ideal));
            exact+=(o==ideal);
            std::fprintf(stderr,"VALUE,%s,%d,%d,%d,%.9g,%.9g\n",op.c_str(),q,o,ideal,ref,err);
        }
        std::fprintf(stderr,"CHECK,%s,%d,%d,%.9g,%.9g\n",op.c_str(),exact,worst,max_abs,std::sqrt(sq/256));
        require(worst<=3,"excess error for "+op);
    }
};
int main(int argc,char **argv)try{
    require(argc==3 || argc==4,"usage: DIR check|time|trace [tables]");
    const string action=argv[2];
    const bool trace=action=="trace";
    require(trace || action=="time" || action=="check","action");
    require(argc==3 || string(argv[3])=="tables","mode");
    constexpr size_t n=65536;
    std::vector<string> keys={"identity","relu","sigmoid","tanh","silu"};
    if(argc==4) keys.insert(keys.end(),{"silu1","quick","gelu"});
    std::vector<std::unique_ptr<Probe>> modes;
    for(const auto &key:keys){
        modes.emplace_back(new Probe(key,n,string(argv[1])+"/"+key+"-"+to_string(n)+".dla"));
        modes.back()->verify();
    }
    if(action=="check") return 0;
    puts("mode,bytes,rep,us");
    for(auto &v:modes)v->run();
    if(trace)RT_CHECK(cudaProfilerStart());
    for(int i=0;i<(trace?4:40);i++){
        const int count=int(modes.size());
        for(int a=0;a<count;++a){
            auto &v=*modes[(i+(i%2?count-1-a:a))%count];
            nvtxRangePushA((v.op+"_"+to_string(i)).c_str());
            auto start=Clock::now();v.run();
            double duration=us(start);nvtxRangePop();
            printf("%s,%zu,%d,%.3f\n",v.op.c_str(),n,i,duration);
        }
    }
    if(trace)RT_CHECK(cudaProfilerStop());
    for(auto &v:modes)v->verify();
    return 0;
}catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return 1;}
