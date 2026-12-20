// Exercise registration on each physical engine before any workload.
#include "dla_roundtrip.cuh"
#include <dlfcn.h>
using namespace trip;
int main(int argc,char **argv) try {
    require(argc==2,"storage name required");
    RT_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    RT_CHECK(cudaSetDevice(0));
    RT_CHECK(cudaFree(nullptr));
    const string kind=argv[1];
    if(kind=="features"){
        cudaDeviceProp p{}; RT_CHECK(cudaGetDeviceProperties(&p,0));
        printf("GPU=%s cc=%d%d page=%ld managed=%d pool=%d mapped=%d UVA=%d host_register=%d\n",
          p.name,p.major,p.minor,sysconf(_SC_PAGESIZE),p.managedMemory,p.memoryPoolsSupported,
          p.canMapHostMemory,p.unifiedAddressing,p.hostRegisterSupported);
        for(auto lib:{"libnvscibuf.so","libnvscisync.so","libnvsciipc.so"}) {
            auto h=dlopen(lib,RTLD_NOW|RTLD_LOCAL);
            printf("%s %s\n",lib,h?"present":dlerror());
            if(h)dlclose(h);
        }
        cudlaDevHandle d=nullptr;
        auto status=cudlaCreateDevice(0,&d,CUDLA_STANDALONE);
        printf("standalone device create %d\n",int(status));
        if(d)cudlaDestroyDevice(d);
        return 0;
    }
    Engine a(0),b(1);
    const size_t n=1<<20;
    Allocation buffer;
    buffer.create(kind,n);
    RT_CHECK(cudaMemset(buffer.ptr,0x3e,n));
    RT_CHECK(cudaDeviceSynchronize());
    Mapping map[2];
    map[0].reg(a,buffer,n);
    map[1].reg(b,buffer,n);
    cudaPointerAttributes info{};
    RT_CHECK(cudaPointerGetAttributes(&info,buffer.ptr));
    printf("registered %s both size=%zu cuda_type=%u\n",kind.c_str(),n,unsigned(info.type));
    return 0;
} catch(const std::exception &e){std::fprintf(stderr,"unavailable %s %s\n",argv[1],e.what());return 3;}
