// Compare TensorRT's native activation, product and clipped paths with fallback disabled.
// Input and output are direct INT8 for all modes. Internal sigmoid may be promoted.
#include <NvInfer.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
using namespace nvinfer1;
struct Logger final : ILogger {
    void log(Severity s, const char *msg) noexcept override {
        if (s<=Severity::kINFO || std::getenv("VERBOSE")) std::fprintf(stderr,"%d %s\n",int(s),msg);
    }
};
static void need(bool v,const char *what){if(!v)throw std::runtime_error(what);}
int main(int argc,char **argv) try {
    need(argc==5,"usage: compile bytes sram_KiB mode output.dla");
    const int bytes=std::stoi(argv[1]),sram=std::stoi(argv[2]);
    const std::string mode=argv[3];
    need(bytes>=1024 && bytes<=32*1024*1024 && !(bytes%1024),"size");
    need(sram>=4 && sram<=4096 && !(sram&(sram-1)),"sram");
    need(mode=="identity" || mode=="relu" || mode=="tanh" || mode=="sigmoid" || mode=="silu" || mode=="hard" || mode=="erf" || mode=="lut", "mode");
    const int w=std::min(64,bytes/32),h=bytes/(w*32);
    need(h<=8192 && w*h*32==bytes,"shape");
    Logger log;
    std::unique_ptr<IBuilder> builder(createInferBuilder(log));
    need(builder && builder->getNbDLACores()==2,"Xavier DLA");
    std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(1U<<unsigned(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
    std::unique_ptr<IBuilderConfig> cfg(builder->createBuilderConfig());
    need(cfg && net,"builder config");
    cfg->setDefaultDeviceType(DeviceType::kDLA);
    cfg->setDLACore(0);
    cfg->setEngineCapability(EngineCapability::kDLA_STANDALONE);
    cfg->setFlag(BuilderFlag::kINT8);
    cfg->setFlag(BuilderFlag::kFP16);
    cfg->setFlag(BuilderFlag::kDIRECT_IO);
    cfg->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
    cfg->clearFlag(BuilderFlag::kGPU_FALLBACK);
    cfg->setMemoryPoolLimit(MemoryPoolType::kDLA_MANAGED_SRAM,size_t(sram)<<10);
    cfg->setMemoryPoolLimit(MemoryPoolType::kDLA_LOCAL_DRAM,128ULL<<20);
    need(cfg->getMemoryPoolLimit(MemoryPoolType::kDLA_MANAGED_SRAM)==(size_t(sram)<<10),"SRAM limit was not set");
    const auto type=DataType::kINT8;
    auto *x=net->addInput("x",type,Dims4{1,32,h,w});
    need(x && x->setDynamicRange(-8.f,8.f),"input");
    x->setAllowedFormats(1U<<unsigned(TensorFormat::kCHW32));
    std::array<float,32*32> weights{};
    for(int c=0;c<32;++c)weights[c*32+c]=1.f;
    {
        Weights kernel{DataType::kFLOAT,weights.data(),int64_t(weights.size())};
        auto *op=net->addConvolutionNd(*x,32,DimsHW{1,1},kernel,Weights{DataType::kFLOAT,nullptr,0});
        need(op,"conv");
        op->setName("identity");
        op->setPrecision(type);
        op->setOutputType(0,type);
        x=op->getOutput(0);
        need(x->setDynamicRange(-8.f,8.f),"range");
        cfg->setDeviceType(op,DeviceType::kDLA);
        need(cfg->canRunOnDLA(op),"DLA unsupported");
    }
    auto set_layer=[&](ILayer *layer, const char *name, float range, bool force){
        need(layer,"no operation");
        cfg->setDeviceType(layer,DeviceType::kDLA);
        layer->setName(name);
        if(force){layer->setPrecision(type);layer->setOutputType(0,type);}
        std::fprintf(stderr,"support %s=%d\n",name,(int)cfg->canRunOnDLA(layer));
        auto *y=layer->getOutput(0);
        need(y && y->setDynamicRange(-range,range),"layer range");
        return y;
    };
    const bool prod=mode=="silu" || mode=="hard";
    if(mode=="erf"){
        x=set_layer(net->addUnary(*x,UnaryOperation::kERF),"erf",1.f,false);
    } else if(mode!="identity"){
        auto fn = mode=="tanh" ? ActivationType::kTANH :
                  mode=="relu" ? ActivationType::kRELU :
                  mode=="hard" ? ActivationType::kHARD_SIGMOID : ActivationType::kSIGMOID;
        IActivationLayer *a=net->addActivation(*x,fn);
        need(a,"activation");
        if(mode=="hard"){a->setAlpha(1.f/6);a->setBeta(0.5f);}
        ITensor *value=set_layer(a,"activation",mode=="relu"?8.f:1.f,mode=="lut");
        if(prod)value=set_layer(net->addElementWise(*x,*value,ElementWiseOperation::kPROD),"product",8.f,false);
        x=value;
    }
    x->setName("y");
    net->markOutput(*x);
    x->setType(type);
    x->setAllowedFormats(1U<<unsigned(TensorFormat::kCHW32));
    std::unique_ptr<IHostMemory> blob(builder->buildSerializedNetwork(*net,*cfg));
    need(blob && blob->size()>0,"no standalone blob");
    std::ofstream dest(argv[4],std::ios::binary);
    need(bool(dest.write(static_cast<const char*>(blob->data()),blob->size())),"output");
    std::printf("bytes=%d h=%d w=%d SRAM_KiB=%d op=%s loadable=%zu\n",bytes,h,w,sram,mode.c_str(),blob->size());
    return 0;
} catch (const std::exception &e){std::fprintf(stderr,"error: %s\n",e.what());return 1;}
