// Independent CUDA stream benchmark for two T194 engines. Compare scheduling
// choices with the same one-producer, one-consumer launch geometry.
#include "fixture.cuh"
#include "dla_submitter.hpp"
using xavier_dla::Submitter;
#include <cudla.h>
#include <cuda_runtime_api.h>
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#else
// The CUDA 12.6 runtime on a minimal system exports both public
// functions but omits the optional profiler API development package.
// https://docs.nvidia.com/cuda/archive/12.6.3/cuda-runtime-api/group__CUDART__PROFILER.html
extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);
extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);
#endif
#include <nvtx3/nvToolsExt.h>
#include <chrono>
#include <algorithm>

namespace bench {
using namespace lab;
using Clock = std::chrono::steady_clock;

struct Unique {
    Unique() = default;
    Unique(const Unique &) = delete;
    Unique &operator=(const Unique &) = delete;
};
struct Stream : Unique {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
};
struct Event : Unique {
    cudaEvent_t e{};
    Event() { check(cudaEventCreateWithFlags(&e,cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(e); }
    void record(cudaStream_t s) { check(cudaEventRecord(e,s)); }
    void wait(cudaStream_t s) { check(cudaStreamWaitEvent(s,e,0)); }
};
struct Range : Unique {
    explicit Range(const char *name) { nvtxRangePushA(name); }
    ~Range() { nvtxRangePop(); }
};

struct Storage : Unique {
    dlaBuffer_t mem{};
    uint4 *p=nullptr;
    void allocate(size_t n,bool native) {
        if (native) {
            check(dlaMalloc(&mem,n));
            void *gpu=nullptr;
            check(dlaBufferGetDevicePointer(&gpu,mem));
            p=static_cast<uint4 *>(gpu);
        } else {
            check(cudaMalloc(&p,n));
        }
    }
    ~Storage() {
        if (mem) dlaFree(mem);
        else if (p) cudaFree(p);
    }
};

#define vendor(call) check_vendor((call), #call)
inline void check_vendor(cudlaStatus code, const char *call) {
    if (code!=cudlaSuccess) throw std::runtime_error("cuDLA status "+std::to_string(int(code))+" at "+call);
}
struct Lane : Unique {
    Stream stream;
    Event completed;
    dlaExec_t exec{};
    dlaResetView view{};
    cudlaDevHandle device{};
    cudlaModule module{};
    std::vector<uint64_t*> registered;
    std::vector<const uint64_t*> inputs;
    std::vector<uint64_t*> outputs;
    std::vector<cudlaTask> tasks;

    void init(unsigned i,const Module &m,const std::vector<uint8_t> &data,Storage &x,Storage &y,
              unsigned depth,unsigned group) {
        if (x.mem) {
            dlaExecConfig c{i,depth,group};
            check(dlaExecCreate(&exec,m.handle,&c,x.mem,y.mem));
            check(dlaExecGetResetView(&view,exec));
            require(dlaResetCount(view)<=depth*4096,"reset coverage");
            return;
        }
        vendor(cudlaCreateDevice(i,&device,CUDLA_CUDA_DLA));
        vendor(cudlaModuleLoadFromMemory(device,data.data(),data.size(),&module,0));
        registered.resize(2*depth);
        inputs.resize(depth);
        outputs.resize(depth);
        tasks.resize(depth);
        for (unsigned j=0;j<depth;j++) {
            // cuDLA expects an exact registration for each tile pointer.
            auto pin=[&](uint4 *base, unsigned slot) {
                auto *p=reinterpret_cast<uint64_t *>(base+j*4096);
                vendor(cudlaMemRegister(device,p,65536,&registered[slot],0));
                return registered[slot];
            };
            inputs[j]=pin(x.p,2*j);
            outputs[j]=pin(y.p,2*j+1);
            auto &t=tasks[j];
            t.moduleHandle=module;
            t.numInputTensors=t.numOutputTensors=1;
            t.inputTensor=&inputs[j];
            t.outputTensor=&outputs[j];
        }
    }
    ~Lane() {
        if (exec && dlaExecDestroy(exec)!=dlaSuccess) std::fputs("exec teardown failed\n",stderr);
        if (device) {
            cudaStreamSynchronize(stream.s);
            for (auto p:registered) if (p) cudlaMemUnregister(device,p);
            if (module) cudlaModuleUnload(module,0);
            cudlaDestroyDevice(device);
        }
    }
};

enum class Mode { cuda_one, cuda_pair, cuda_shared, simple, split, paired, shared };
struct Trial : Unique {
    unsigned depth,group,words,swap,epoch=0;
    bool shared,native;
    Storage x[2],y[2];
    Lane lanes[2];
    Event ready;
    Stream main;
    unsigned *bad=nullptr;
    Trial(const Module &m,const std::vector<uint8_t> &data,unsigned n,unsigned batch,bool custom,bool one):
          depth(n),group(batch),words(n*4096),swap(m.swap),shared(one),native(custom) {
        for (unsigned i=0;i<2;++i) {
            if (!shared || !i) x[i].allocate(depth*65536,native);
            y[i].allocate(depth*65536,native);
            lanes[i].init(i,m,data,x[shared ? 0 : i],y[i],depth,group);
        }
        check(cudaMalloc(&bad,sizeof(unsigned)));
        check(cudaMemsetAsync(bad,0,sizeof(unsigned),main.s));
        check(cudaStreamSynchronize(main.s));
    }
    ~Trial() { if (bad) cudaFree(bad); }
    void validate() {
        unsigned result=0;
        check(cudaMemcpy(&result,bad,sizeof(result),cudaMemcpyDeviceToHost));
        require(result==0,"bad vectors "+std::to_string(result));
        for (auto &l:lanes) {
            if (native) check(dlaExecQuery(l.exec)); else vendor(cudlaGetLastError(l.device));
        }
    }
    void run(Mode mode, Submitter &worker) {
        const bool simple=mode==Mode::simple;
        const bool fused=native && !simple;
        const bool dual=mode==Mode::paired || mode==Mode::shared || mode==Mode::cuda_pair;
        auto s=main.s;
        fill<<<words/256,256,0,s>>>(x[0].p,x[1].p,words,++epoch,
                                  fused?lanes[0].view:dlaResetView{},fused?lanes[1].view:dlaResetView{});
        check(cudaGetLastError());
        if (fused) {
            for (auto &l:lanes) check(dlaExecRecordInput(l.exec,s,dlaResetInProducer));
        } else {
            ready.record(s);
            for (auto &l:lanes) ready.wait(l.stream.s);
        }
        auto fire=[&](unsigned i) {
            auto &l=lanes[i];
            if (simple) check(dlaLaunchAsync(l.exec,l.stream.s));
            else if (fused) check(dlaExecSubmit(l.exec));
            else {
                // The lock optimization is valid only for distinct streams,
                // device handles and tensors. Shared input uses one thread.
                for (unsigned j=0;j<depth;j+=group) {
                    Range tag(i?"caller1":"caller0");
                    auto flags=dual?unsigned(CUDLA_SUBMIT_SKIP_LOCK_ACQUIRE):0u;
                    vendor(cudlaSubmitTask(l.device,l.tasks.data()+j,std::min(depth-j,group),l.stream.s,flags));
                }
            }
        };
        if (dual) worker.run(fire);
        else {fire(0);fire(1);}
        for (auto &l:lanes) {
            if (fused) check(dlaStreamWaitExec(s,l.exec));
            else {
                l.completed.record(l.stream.s);
                l.completed.wait(s);
            }
        }
        verify<<<words/256,256,0,s>>>(y[0].p,y[1].p,words,epoch,swap,bad);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
    }
};

int run(int argc,char **argv) {
    require(argc==6,"usage: compare FILE.dla DEPTH GROUP_SIZE ORDER check|time|trace");
    const unsigned depth=std::stoul(argv[2]),group=std::stoul(argv[3]),order=std::stoul(argv[4]);
    // Limit the mixed stress test to small waves. See README.md.
    require(depth>=1 && depth<=4 && group>0 && group<=4 && group<=depth && order<=1,"arguments");
    const std::string action=argv[5];
    const bool profile=action=="trace";
    require(action=="check" || action=="time" || profile,"action");
    check(cudaSetDevice(0));
    Module m(argv[1]);
    require(m.swap==1,"use the one-stage swap");
    const auto &blob=m.blob;
    Trial cu(m,blob,depth,group,false,false), cu_shared(m,blob,depth,group,false,true);
    Trial api(m,blob,depth,group,true,false), api_shared(m,blob,depth,group,true,true);
    Submitter worker;
    struct Case {const char *name; Mode mode; Trial &test;};
    Case cases[]={
        {"cu", Mode::cuda_one, cu}, {"cuPair",Mode::cuda_pair,cu},
        {"cuShared",Mode::cuda_shared,cu_shared}, {"simple",Mode::simple,api},
        {"split",Mode::split,api}, {"pair",Mode::paired,api}, {"shared",Mode::shared,api_shared},
    };
    constexpr unsigned count=sizeof(cases)/sizeof(cases[0]);
    auto validate=[&]{for(auto *t:{&cu,&cu_shared,&api,&api_shared})t->validate();};
    for(unsigned k=0;k<5;k++) for(auto &c:cases)c.test.run(c.mode,worker);
    validate();
    if(action!="check") {
        const unsigned reps=profile?4:56;
        std::puts("depth,group,order,mode,rep,total_us");
        if(profile) check(cudaProfilerStart());
        for(unsigned k=0;k<reps;k++) for(unsigned j=0;j<count;j++) {
            unsigned i=(k/2+((k+order)%2 ? count-1-j : j))%count;
            auto &c=cases[i];
            auto name=std::string("pass_")+c.name+"_"+std::to_string(k);
            double us;
            {
                Range mark(name.c_str());
                auto start=Clock::now();
                c.test.run(c.mode,worker);
                us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            }
            std::printf("%u,%u,%u,%s,%u,%.3f\n",depth,group,order,c.name,k,us);
        }
        if(profile) check(cudaProfilerStop());
        validate();
    }
    std::fprintf(stderr,"PASS %s depth=%u group=%u order=%u\n",action.c_str(),depth,group,order);
    return 0;
}
} // namespace bench
int main(int argc,char **argv) try {
    return bench::run(argc,argv);
} catch (const std::exception &e) {
    std::fprintf(stderr,"compare: %s\n",e.what());
    return 1;
}
