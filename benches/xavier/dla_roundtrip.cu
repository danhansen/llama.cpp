// Measure complete GPU -> DLA -> GPU passes with changing contents.
// Bytes reported are logical DLA input plus output, not measured DRAM traffic.
#include "dla_roundtrip.cuh"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <set>
#include <cmath>
#include <numeric>
#ifdef TRIP_SCI
#include "dla_roundtrip_sci.cuh"
#endif

namespace trip {
using std::vector;
using std::unique_ptr;
using std::make_unique;
static __device__ __forceinline__ uint4 pattern(unsigned index, unsigned epoch) {
    // Bounded nonnegative values. Both halves change every iteration.
    unsigned x=0x9e3779b9u*(index+1u)+0x035a2d97u*epoch;
    x ^= x>>16;
    unsigned y=x*0x85ebca6bu;
    auto bits=[](unsigned v){return (v&0x7f7f7f7fu)^0x40404040u;};
    return make_uint4(bits(x),bits(y),bits(0xd2383cafu*x),bits(0x7ed55d17u*y));
}
__global__ void produce(uint4 *x, uint4 *other,unsigned n,unsigned epoch) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        auto v=pattern(i,epoch);
        x[i]=v;
        if(other) other[i]=v;
    }
}
__global__ void consume(const uint4 *x,const uint4 *other,unsigned n,unsigned epoch,unsigned swap,unsigned *errors){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        const uint4 g=pattern(i^swap,epoch), a=x[i];
        unsigned bad=(a.x^g.x)|(a.y^g.y)|(a.z^g.z)|(a.w^g.w);
        if(other){
            const uint4 b=other[i];
            bad|=(b.x^g.x)|(b.y^g.y)|(b.z^g.z)|(b.w^g.w);
        }
        if(bad)atomicAdd(errors,1u);
    }
}
static vector<unsigned char> load(const string &file){
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    auto n=f.tellg();
    require(n>0 && n<=(8<<20),"blob "+file);
    vector<unsigned char> data(static_cast<size_t>(n));
    f.seekg(0);
    require(bool(f.read(reinterpret_cast<char*>(data.data()),n)),"read "+file);
    return data;
}
static void program(Engine &e,const vector<unsigned char> &data,size_t bytes) {
    RT_CHECK(cudlaModuleLoadFromMemory(e.d,data.data(),data.size(),&e.mod,0));
    for(int side=0;side<2;++side) {
        cudlaModuleTensorDescriptor t{};
        cudlaModuleAttribute a{};
        RT_CHECK(cudlaModuleGetAttributes(e.mod,side?CUDLA_NUM_OUTPUT_TENSORS:CUDLA_NUM_INPUT_TENSORS,&a));
        require((side?a.numOutputTensors:a.numInputTensors)==1,"tensor count");
        if(side)a.outputTensorDesc=&t;else a.inputTensorDesc=&t;
        RT_CHECK(cudlaModuleGetAttributes(e.mod,side?CUDLA_OUTPUT_TENSOR_DESCRIPTORS:CUDLA_INPUT_TENSOR_DESCRIPTORS,&a));
        require(t.n==1 && t.c==32 && t.h*t.w*32==bytes && t.size==bytes &&
            t.dataType==CUDLA_DATA_TYPE_INT8 && t.dataFormat==CUDLA_DATA_FORMAT_NCxHWx,"dense INT8 tensor");
    }
}
struct Slot:Owner{
    Allocation x[2],y[2],tmp[2];
    Mapping in[2],out[2];
    Event ready,complete[2],idle;
    cudlaTask t[2]{};
    const uint64_t *src[2]{};
    uint64_t *dst[2]{};
#ifdef TRIP_SCI
    SciSlot external;
#endif
};
struct Scenario:Owner {
    string storage,mode;
    int bytes,cores,slots,depth;
    bool same,host,shared,staged,skip,noop,control,ext;
    unique_ptr<Engine> e[2];
    Stream pre,post;
    Allocation errors;
#ifdef TRIP_SCI
    SciContext sci;
#endif
    vector<unique_ptr<Slot>> ring;
    double setup=0,alloc=0,bind=0;
    unsigned epoch=0;
    Scenario(const string &dir,const string &kind,const string &schedule,int b,int layers,int sram,int buffers):
        storage(kind),mode(schedule),bytes(b),slots(buffers),depth(layers) {
        const std::set<string> modes{"direct","events","host","staged","gpu","noop","unlocked","fanout","duplicate","serial2","second"};
        require(modes.count(mode)>0,"unknown scheduling mode");
        cores=mode=="fanout"||mode=="duplicate"||mode=="serial2"?2:1;
        shared=mode!="duplicate";
        same=mode=="direct" || mode=="unlocked" || mode=="second" || mode=="noop" || mode=="gpu" || mode=="serial2";
        staged=mode=="staged";
        host=mode=="host";skip=mode=="unlocked";noop=mode=="noop";control=mode=="gpu";
        ext=storage.compare(0,3,"sci")==0;
        const auto blob=load(dir+"/B"+to_string(bytes)+"-S"+to_string(sram)+"-L"+to_string(layers)+".dla");
        const auto engine_begin=Clock::now();
        for(int i=0;i<cores;++i){
            e[i]=make_unique<Engine>(mode=="second"?1:i,ext?CUDLA_STANDALONE:CUDLA_CUDA_DLA);
            program(*e[i],blob,bytes);
        }
        setup=us(engine_begin);
        errors.create("device",sizeof(unsigned));
        RT_CHECK(cudaMemset(errors.ptr,0,sizeof(unsigned)));
        if(ext){
#ifdef TRIP_SCI
            require(mode=="events" || mode=="fanout" || mode=="direct","external scheduling");
            sci.init(storage,e,cores);
#else
            throw std::runtime_error("build with TRIP_SCI to enable NvSci");
#endif
        }
        for(int k=0;k<slots;k++) {
            auto q=make_unique<Slot>();
            if(!ext){
                auto a=Clock::now();
                for(int i=0;i<cores;i++){
                    if(!shared || !i)q->x[i].create(storage,bytes);
                    q->y[i].create(storage,bytes);
                }
                if(staged)for(auto &p:q->tmp)p.create("device",bytes);
                alloc+=us(a);
                a=Clock::now();
                for(int i=0;i<cores;i++){
                    q->in[i].reg(*e[i],q->x[shared?0:i],bytes);
                    q->out[i].reg(*e[i],q->y[i],bytes);
                    q->src[i]=q->in[i].p;
                    q->dst[i]=q->out[i].p;
                }
                bind+=us(a);
            }
#ifdef TRIP_SCI
            else q->external.init(sci,e,cores,bytes,q->src,q->dst,alloc,bind);
#endif
            for(int i=0;i<cores;i++){
                auto &t=q->t[i];
                t.moduleHandle=e[i]->mod;
                t.numInputTensors=t.numOutputTensors=1;
                t.inputTensor=&q->src[i];
                t.outputTensor=&q->dst[i];
            }
            ring.push_back(std::move(q));
        }
        RT_CHECK(cudaDeviceSynchronize());
    }
    ~Scenario(){cudaDeviceSynchronize();}
    void enqueue(int k){
        Slot &q=*ring.at(k%slots);
        ++epoch;
        auto a=same?e[0]->stream.s:pre.s;
        auto b=same?e[0]->stream.s:post.s;
        if(!same && k>=slots)q.idle.wait(a);
        auto *x=static_cast<uint4*>(q.x[0].ptr);
        auto *x1=static_cast<uint4*>(q.x[1].ptr);
        auto *y=static_cast<uint4*>(q.y[0].ptr);
        auto *y1=static_cast<uint4*>(q.y[1].ptr);
#ifdef TRIP_SCI
        if(ext)q.external.pointers(x,y,y1);
#endif
        const unsigned count=bytes/16, blocks=(count+255)/256;
        auto *first=staged?static_cast<uint4*>(q.tmp[0].ptr):x;
        produce<<<blocks,256,0,a>>>(first,staged?nullptr:x1,count,epoch);
        if(staged) {
            RT_CHECK(cudaMemcpyAsync(x,first,bytes,cudaMemcpyDeviceToDevice,a));
            if(x1)RT_CHECK(cudaMemcpyAsync(x1,first,bytes,cudaMemcpyDeviceToDevice,a));
        }
        if(host)pre.sync();
        else if(!same&&!ext)q.ready.record(a);
        for(int i=0;i<cores;++i){
            if(control)break;
            if(ext){
#ifdef TRIP_SCI
                q.external.submit(sci,*e[i],i,a,b,q.t[i]);
#endif
                continue;
            }
            auto s=same?a:e[i]->stream.s;
            if(!same&&!host)q.ready.wait(s);
            const unsigned flags=skip?unsigned(CUDLA_SUBMIT_SKIP_LOCK_ACQUIRE):noop?unsigned(CUDLA_SUBMIT_NOOP):0u;
            RT_CHECK(cudlaSubmitTask(e[i]->d,&q.t[i],1,s,flags));
            if(host)e[i]->stream.sync();
            else if(!same)q.complete[i].record(s);
        }
        if(!same&&!host&&!ext) for(int i=0;i<cores;++i)q.complete[i].wait(b);
        if(control||noop)y=x;
        if(staged){
            auto *out=static_cast<uint4*>(q.tmp[1].ptr);
            RT_CHECK(cudaMemcpyAsync(out,y,bytes,cudaMemcpyDeviceToDevice,b));
            y=out;
        }
        consume<<<blocks,256,0,b>>>(y,y1,count,epoch,(control||noop)?0u:unsigned(depth&1),
                                  static_cast<unsigned*>(errors.ptr));
        if(!same)q.idle.record(b);
    }
    void sync(){
        if(same)e[0]->stream.sync();
        else post.sync();
        RT_CHECK(cudaGetLastError());
        for(int i=0;i<cores;++i)RT_CHECK(cudlaGetLastError(e[i]->d));
    }
    void validate(){
        unsigned bad=0;
        RT_CHECK(cudaMemcpy(&bad,errors.ptr,sizeof(bad),cudaMemcpyDeviceToHost));
        require(!bad,"validation failed on "+to_string(bad)+" vectors");
    }
};
// Read counters only during a single powered interval. They can reset on
// power transitions. Checking residency outside a timed window also keeps
// sysfs traffic out of the latency samples.
static const string cvnas_path="/sys/bus/platform/devices/14000000.cvnas/";

static bool cvnas_active() {
    std::ifstream f(cvnas_path+"power/runtime_status");
    string s;
    require(bool(f >> s) && (s=="active" || s=="suspended"),"CVNAS power state");
    return s=="active";
}

struct SliceCounters {
    uint32_t value[4][4]{};

    explicit SliceCounters(bool active) {
        require(cvnas_active()==active,"unexpected CVNAS residency");
        if (!active) return;

        std::ifstream f(cvnas_path+"counters");
        string header;
        require(bool(std::getline(f,header)) &&
                header=="slice reads writes stalled_reads stalled_writes","CVNAS counter header");
        for (int i=0;i<4;++i) {
            int slice;
            require(bool(f >> slice) && slice==i,"CVNAS slice order");
            for (auto &count : value[i]) require(bool(f >> count),"CVNAS counter value");
        }
    }
};

struct Row {
    string tag,storage,mode;
    int bytes,layers,sram,slots,queued,reps;
    void observe(const string &dir) const {
        require(storage=="device" && (mode=="direct" || mode=="second" || mode=="fanout"),
                "cvsram expects direct, second or fanout with device memory");
        require(layers>=2 && !cvnas_active(),"cvsram needs a chain and an idle CVNAS");
        {
            Scenario test(dir,storage,mode,bytes,layers,sram,1);
            // This test plan pairs a 4 KiB budget with a larger one that
            // should fit one or more complete intermediate activations.
            const bool active=sram>4;
            SliceCounters last(active);
            for (int count : {1,4,16}) {
                for (int j=0;j<count;++j) {
                    test.enqueue(0);
                    test.sync();
                }
                test.validate();
                const SliceCounters now(active);
                uint64_t deltas[4]{};
                for (int i=0;i<4;++i) {
                    for (int k=0;k<4;++k) {
                        deltas[k]+=uint32_t(now.value[i][k]-last.value[i][k]);
                    }
                }
                require(!active || (deltas[0] && deltas[1]),"missing CVNAS reads or writes");
                std::printf("%s,%s,%d,%d,%d,%d,%d",tag.c_str(),mode.c_str(),bytes,layers,sram,test.cores,count);
                for (auto v : deltas) std::printf(",%llu",static_cast<unsigned long long>(v));
                std::puts(",0");
                last=now;
            }
        }
        for (int i=0;i<50 && cvnas_active();++i) usleep(10000);
        require(!cvnas_active(),"CVNAS stayed active after module release");
    }
    void run(const string &dir,bool profile,bool probe) const{
        require(bytes>=1024 && bytes<=(32<<20) && bytes%1024==0 && slots>=1 && slots<=8 &&
            queued>=1 && queued<=128 && reps>0 && reps<=2000 && layers>=1 && layers<=4 &&
            sram>=4 && sram<=4096 && (sram&(sram-1))==0,"case limits");
        std::fprintf(stderr,"case %s %s %s %d\n",tag.c_str(),storage.c_str(),mode.c_str(),bytes);
        if (probe) return observe(dir);
        Scenario test(dir,storage,mode,bytes,layers,sram,slots);
        const int trials=profile?1:reps;
        const int batch=profile?std::min(queued,std::max(4,slots*2)):queued;
        for(int j=0;j<(profile?0:3);++j){
            for(int i=0;i<std::min(queued,slots+1);++i)test.enqueue(i);
            test.sync();
        }
        test.validate();
        vector<double> total,submit;
        total.reserve(trials);
        submit.reserve(trials);
        if(profile)nvtxRangePushA(("trip_"+tag).c_str());
        for(int j=0;j<trials;j++){
            auto a=Clock::now();
            for(int i=0;i<batch;++i)test.enqueue(i);
            double send=us(a)/batch;
            test.sync();
            total.push_back(us(a)/batch);
            submit.push_back(send);
        }
        if(profile)nvtxRangePop();
        test.validate();
        for(int j=0;j<trials;++j)
            std::printf("%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.5f,%.5f,%.3f,%.3f,%.3f,%d\n",
                tag.c_str(),storage.c_str(),mode.c_str(),bytes,layers,sram,test.cores,slots,batch,j,
                total[j],submit[j],test.setup,test.alloc,test.bind,0);
        std::fflush(stdout);
    }
};
} // namespace trip

int main(int argc,char**argv) try {
    using namespace trip;
    require(argc==4,"usage: roundtrip DIRECTORY plan.tsv check|time|profile|cvsram");
    const string action=argv[3];
    bool prof=action=="profile";
    const bool probe=action=="cvsram";
    require(prof || probe || action=="time" || action=="check","bad action");
    std::ifstream plan(argv[2]);
    require(bool(plan),"open plan");
    RT_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    RT_CHECK(cudaSetDevice(0));
    RT_CHECK(cudaFree(nullptr));
    std::set<string> tags;
    string line;
    if(prof)RT_CHECK(cudaProfilerStart());
    if(probe) std::puts("tag,mode,bytes,layers,sram_kib,cores,passes,reads,writes,stalled_reads,stalled_writes,errors");
    else std::puts("tag,storage,mode,bytes,layers,sram_kib,cores,slots,batch,trial,wall_us,enqueue_us,module_us,alloc_us,bind_us,errors");
    while(std::getline(plan,line)){
        if(line.empty()||line[0]=='#')continue;
        std::istringstream input(line);
        Row row;
        require(bool(input>>row.tag>>row.storage>>row.mode>>row.bytes>>row.layers>>row.sram>>row.slots>>row.queued>>row.reps),"bad row");
        input>>std::ws;
        require(input.eof() && tags.insert(row.tag).second,"duplicate or malformed row");
        if(action=="check")row.reps=2;
        row.run(argv[1],prof,probe);
    }
    if(prof)RT_CHECK(cudaProfilerStop());
    require(!tags.empty(),"empty plan");
    return 0;
} catch(const std::exception &e){
    std::fprintf(stderr,"failure: %s\n",e.what());
    return 1;
}
