// Optional standalone cuDLA path. Build with the target NvSci headers and ABI.
// Keep each imported buffer and its synchronization objects alive through drain.
#pragma once
#include <nvscisync.h>
#include <nvscibuf.h>
#include <cstring>
namespace trip {
inline void check(NvSciError e,const char *what){
    if(e!=NvSciError_Success)throw std::runtime_error(string(what)+" NvSci="+to_string(uint32_t(e)));
}
struct SciChannel:Owner {
    cudaExternalSemaphore_t sem=nullptr;
    uint64_t *reg=nullptr;
    cudlaDevHandle dev=nullptr;
    NvSciSyncAttrList a[2]{},common=nullptr,conflict=nullptr;
    NvSciSyncObj obj=nullptr;
    NvSciSyncFence fence=NvSciSyncFenceInitializer;
    CudlaFence cf{};
    uint64_t value=0,id=0;
    bool fixed=false;
    void create(NvSciSyncModule mod,Engine& e,bool from_gpu,bool deterministic){
        dev=e.d;
        fixed=deterministic;
        for(auto &v:a)RT_CHECK(NvSciSyncAttrListCreate(mod,&v));
        RT_CHECK(cudaDeviceGetNvSciSyncAttributes(a[from_gpu?0:1],0,
            from_gpu?cudaNvSciSyncAttrSignal:cudaNvSciSyncAttrWait));
        RT_CHECK(cudlaGetNvSciSyncAttributes(reinterpret_cast<uint64_t*>(a[from_gpu?1:0]),
            from_gpu?CUDLA_NVSCISYNC_ATTR_WAIT:CUDLA_NVSCISYNC_ATTR_SIGNAL));
        if(fixed){
            const NvSciSyncAttrKeyValuePair attr{NvSciSyncAttrKey_RequireDeterministicFences,&fixed,sizeof(fixed)};
            RT_CHECK(NvSciSyncAttrListSetAttrs(a[1],&attr,1));
        }
        RT_CHECK(NvSciSyncAttrListReconcile(a,2,&common,&conflict));
        RT_CHECK(NvSciSyncObjAlloc(common,&obj));
        cudlaExternalSemaphoreHandleDesc m{};
        m.extSyncObject=obj;
        RT_CHECK(cudlaImportExternalSemaphore(dev,&m,&reg,0));
        cudaExternalSemaphoreHandleDesc gpu{};
        gpu.type=cudaExternalSemaphoreHandleTypeNvSciSync;
        gpu.handle.nvSciSyncObj=obj;
        RT_CHECK(cudaImportExternalSemaphore(&sem,&gpu));
        cf.type=CUDLA_NVSCISYNC_FENCE;
        cf.fence=&fence;
        if(fixed){
            RT_CHECK(NvSciSyncFenceUpdateFence(obj,0,0,&fence));
            RT_CHECK(NvSciSyncFenceExtractFence(&fence,&id,&value));
        }
    }
    void next(){
        if(fixed)RT_CHECK(NvSciSyncFenceUpdateFence(obj,id,++value,&fence));
        else NvSciSyncFenceClear(&fence);
    }
    ~SciChannel(){
        if(sem)cudaDestroyExternalSemaphore(sem);
        if(reg)cudlaMemUnregister(dev,reg);
        if(obj){NvSciSyncFenceClear(&fence);NvSciSyncObjFree(obj);}
        if(conflict)NvSciSyncAttrListFree(conflict);
        if(common)NvSciSyncAttrListFree(common);
        for(auto v:a)if(v)NvSciSyncAttrListFree(v);
    }
};
struct SciContext:Owner {
    NvSciBufModule mem=nullptr;
    NvSciSyncModule sync=nullptr;
    struct Lane:Owner{
        SciChannel before,after;
        cudlaWaitEvents wait{};
        cudlaSignalEvents signal{};
    };
    std::unique_ptr<Lane> lane[2];
    bool uncached=false,skip=false;
    void init(const string &kind,std::unique_ptr<Engine>*e,int cores){
        bool fixed=kind=="scifixed";
        uncached=kind=="scinc" || kind=="scifast";
        skip=kind=="scifast";
        require(kind=="sci" || fixed || uncached,"bad NvSci mode");
        bool buffer=false,events=false;
        RT_CHECK(NvSciBufCheckVersionCompatibility(NvSciBufMajorVersion,NvSciBufMinorVersion,&buffer));
        RT_CHECK(NvSciSyncCheckVersionCompatibility(NvSciSyncMajorVersion,NvSciSyncMinorVersion,&events));
        require(buffer && events,"NvSci ABI version mismatch");
        RT_CHECK(NvSciBufModuleOpen(&mem));
        RT_CHECK(NvSciSyncModuleOpen(&sync));
        for(int i=0;i<cores;++i){
            lane[i]=std::make_unique<Lane>();
            auto &l=*lane[i];
            l.before.create(sync,*e[i],true,fixed);
            l.after.create(sync,*e[i],false,fixed);
            l.wait.preFences=&l.before.cf;
            l.wait.numEvents=1;
            l.signal.devPtrs=&l.after.reg;
            l.signal.eofFences=&l.after.cf;
            l.signal.numEvents=1;
        }
    }
    ~SciContext(){
        for(auto &l:lane)l.reset();
        if(sync)NvSciSyncModuleClose(sync);
        if(mem)NvSciBufModuleClose(mem);
    }
};
struct SciBuffer:Owner {
    NvSciBufAttrList attrs=nullptr,common=nullptr,conflict=nullptr;
    NvSciBufObj buffer=nullptr;
    cudaExternalMemory_t mem=nullptr;
    void *ptr=nullptr;
    Mapping physical[2];
    void create(SciContext &ctx,uint64_t n){
        RT_CHECK(NvSciBufAttrListCreate(ctx.mem,&attrs));
        CUuuid uuid{};
        RT_CHECK(cuDeviceGetUuid(&uuid,0));
        NvSciBufType raw=NvSciBufType_RawBuffer;
        NvSciBufAttrValAccessPerm access=NvSciBufAccessPerm_ReadWrite;
        bool cpu=false;
        NvSciBufAttrValGpuCache cache{};
        static_assert(sizeof(cache.gpuId)==sizeof(uuid));
        std::memcpy(&cache.gpuId,&uuid,sizeof(uuid));
        cache.cacheability=false;
        NvSciBufAttrKeyValuePair keys[]={
            {NvSciBufGeneralAttrKey_Types,&raw,sizeof(raw)},
            {NvSciBufGeneralAttrKey_RequiredPerm,&access,sizeof(access)},
            {NvSciBufGeneralAttrKey_NeedCpuAccess,&cpu,sizeof(cpu)},
            {NvSciBufRawBufferAttrKey_Size,&n,sizeof(n)},
            {NvSciBufGeneralAttrKey_GpuId,&uuid,sizeof(uuid)},
            {NvSciBufGeneralAttrKey_EnableGpuCache,&cache,sizeof(cache)}
        };
        RT_CHECK(NvSciBufAttrListSetAttrs(attrs,keys,ctx.uncached?6:5));
        RT_CHECK(NvSciBufAttrListReconcile(&attrs,1,&common,&conflict));
        RT_CHECK(NvSciBufObjAlloc(common,&buffer));
        NvSciBufAttrKeyValuePair query[]={
            {NvSciBufGeneralAttrKey_EnableGpuCache,nullptr,0},
            {NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency,nullptr,0}
        };
        RT_CHECK(NvSciBufAttrListGetAttrs(common,query,2));
        int status[2]={-1,-1};
        for(int k=0;k<2;k++){
            if(query[k].value && query[k].len==sizeof(cache)){
                std::memcpy(&cache,query[k].value,sizeof(cache));
                require(!std::memcmp(&cache.gpuId,&uuid,sizeof(uuid)),"cache gpu id");
                status[k]=int(cache.cacheability);
            }
        }
        std::fprintf(stderr,"nvsci bytes=%lu cache=%d needs_coherency=%d\n",
                static_cast<unsigned long>(n),status[0],status[1]);
        if(ctx.uncached)require(status[0]==0,"GPU cache still enabled");
        if(ctx.skip)require(status[0]==0 && status[1]==0,"skip requires uncached coherent buffer");
        cudaExternalMemoryHandleDesc d{};
        d.type=cudaExternalMemoryHandleTypeNvSciBuf;
        d.handle.nvSciBufObject=buffer;
        d.size=n;
        RT_CHECK(cudaImportExternalMemory(&mem,&d));
        cudaExternalMemoryBufferDesc b{};
        b.size=n;
        RT_CHECK(cudaExternalMemoryGetMappedBuffer(&ptr,mem,&b));
    }
    uint64_t* bind(Engine &e,int i,uint64_t n){
        cudlaExternalMemoryHandleDesc d{};
        d.extBufObject=buffer;
        d.size=n;
        auto &p=physical[i];
        p.dev=e.d;
        RT_CHECK(cudlaImportExternalMemory(e.d,&d,&p.p,0));
        return p.p;
    }
    ~SciBuffer(){
        for(auto &p:physical)if(p.p){cudlaMemUnregister(p.dev,p.p);p.p=nullptr;}
        if(ptr)cudaFree(ptr);
        if(mem)cudaDestroyExternalMemory(mem);
        if(buffer)NvSciBufObjFree(buffer);
        if(common)NvSciBufAttrListFree(common);
        if(conflict)NvSciBufAttrListFree(conflict);
        if(attrs)NvSciBufAttrListFree(attrs);
    }
};
struct SciSlot:Owner {
    SciBuffer in,out[2];
    void init(SciContext &ctx,std::unique_ptr<Engine>*e,int cores,int n,
              const uint64_t **src,uint64_t **dst,double &alloc,double &bind) {
        auto t=Clock::now();
        in.create(ctx,n);
        for(int i=0;i<cores;++i)out[i].create(ctx,n);
        alloc+=us(t);
        t=Clock::now();
        for(int i=0;i<cores;++i){
            src[i]=in.bind(*e[i],i,n);
            dst[i]=out[i].bind(*e[i],i,n);
        }
        bind+=us(t);
    }
    void pointers(uint4 *&x,uint4 *&y,uint4 *&other){
        x=static_cast<uint4*>(in.ptr); y=static_cast<uint4*>(out[0].ptr);
        other=static_cast<uint4*>(out[1].ptr);
    }
    void submit(SciContext &ctx,Engine &e,int i,cudaStream_t pre,cudaStream_t post,cudlaTask &task){
        auto &l=*ctx.lane[i];
        l.before.next();
        l.after.next();
        cudaExternalSemaphoreSignalParams signal{};
        signal.params.nvSciSync.fence=&l.before.fence;
        if(ctx.skip)signal.flags=cudaExternalSemaphoreSignalSkipNvSciBufMemSync;
        RT_CHECK(cudaSignalExternalSemaphoresAsync(&l.before.sem,&signal,1,pre));
        task.waitEvents=&l.wait;
        task.signalEvents=&l.signal;
        RT_CHECK(cudlaSubmitTask(e.d,&task,1,nullptr,0));
        cudaExternalSemaphoreWaitParams wait{};
        wait.params.nvSciSync.fence=&l.after.fence;
        if(ctx.skip)wait.flags=cudaExternalSemaphoreWaitSkipNvSciBufMemSync;
        RT_CHECK(cudaWaitExternalSemaphoresAsync(&l.after.sem,&wait,1,post));
    }
};
} // namespace trip
