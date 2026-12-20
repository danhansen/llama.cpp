// Check rounding and saturation in the output of a compiled INT8 projection.
// This measures the whole standalone path. Internal conversions may vary.
#include "dla_roundtrip.cuh"
#include <fstream>
#include <cmath>
#include <array>
#include <cfenv>

using namespace trip;
struct Probe {
    std::vector<unsigned char> blob;
    Engine dev;
    Allocation x,y;
    Mapping in,out;
    cudlaTask job{};
    const uint64_t *input=nullptr;
    static constexpr int n=65536;
    Probe(unsigned core,const string &path):dev(core){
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
            require(d.size==n && d.n==1 && d.c==32 && d.w==256 && d.h*8192ull==n &&
              d.dataFormat==CUDLA_DATA_FORMAT_NCxHWx && d.stride[1]==8192 && d.stride[2]==n && unsigned(d.dataType)==CUDLA_DATA_TYPE_INT8,"CHW32 shape");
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
    void compare(unsigned divisor) {
        require(std::fegetround()==FE_TONEAREST,"host ties-to-even control");
        constexpr int gain[8]={1,-1,3,-3,7,-7,15,-15};
        int codes[8][256];
        for(auto &r:codes)std::fill(std::begin(r),std::end(r),999);
        std::vector<signed char> a(n),b(n);
        for(int trial=0; trial<2; ++trial) {
            for(int i=0;i<n;++i) {
                int c=i%32;
                a[i]=c==31?0:(((i/32*103+c*67+trial*53)&255)-128);
            }
            RT_CHECK(cudaMemcpyAsync(x.ptr,a.data(),n,cudaMemcpyHostToDevice,dev.stream.s));
            RT_CHECK(cudaMemsetAsync(y.ptr,0xa5,n,dev.stream.s));
            run();
            RT_CHECK(cudaMemcpyAsync(b.data(),y.ptr,n,cudaMemcpyDeviceToHost,dev.stream.s));
            dev.sync();
            for(int i=0;i<n;++i) {
                int c=i%32;
                int q=a[i-c+(c%31)];
                int &z=codes[c%8][q+128];
                if(z==999)z=b[i];
                require(z==int(b[i]),"inconsistent result");
            }
        }
        int ties=0,saturated=0,away=0,even=0,up=0,trunc=0,max_delta=0;
        auto code=[](double v){return std::clamp(int(v),-128,127);};
        for(int k=0;k<8;++k)for(int i=0;i<256;++i) {
            int z=codes[k][i];
            require(z>=-128 && z<=127,"missing output");
            double ideal=double((i-128)*gain[k])/divisor;
            int a0=code(std::round(ideal)),e=code(std::nearbyint(ideal));
            ties+=a0!=e;
            saturated+=ideal>127 || ideal < -128;
            away+=a0==z;
            even+=e==z;
            up+=code(std::floor(ideal+0.5))==z;
            trunc+=code(std::trunc(ideal))==z;
            max_delta=std::max(max_delta,std::abs(a0-z));
            std::printf("%u,%d,%d,%d,%d,%d\n",divisor,gain[k],i-128,z,a0,e);
        }
        std::fprintf(stderr,"div=%u distinct_ties=%d clipped=%d matches/2048 away=%d even=%d half_up=%d trunc=%d worst=%d\n",
                     divisor,ties,saturated,away,even,up,trunc,max_delta);
        require(max_delta<=1,"projection exceeds one code of error");
    }
};
int main(int argc,char **argv) try {
    require(argc==4,"precision FILE.dla DIVISOR CORE");
    unsigned divisor=std::stoul(argv[2]),core=std::stoul(argv[3]);
    require(core<2 && divisor>0 && divisor<=64 && !(divisor&(divisor-1)),"parameters");
    Probe probe(core,argv[1]);
    std::puts("divisor,gain,input,actual,away,even");
    probe.compare(divisor);
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"precision: %s\n",e.what());
    return 1;
}
