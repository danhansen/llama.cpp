// Correctness only. Exercise one or more differently sized, live buffers.
// Fill all device words, then read through the runtime API and check every
// result on the CPU. Compare device allocations and pinned, aligned THP.
#include <cuda_runtime.h>
#include <cuda.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <string>
#define CHECK(f) do{cudaError_t c=(f); if(c!=cudaSuccess)throw std::runtime_error(std::string(#f)+": "+cudaGetErrorString(c));}while(0)
constexpr size_t MiB=1UL<<20;
using Word=uint32_t;

__host__ __device__ Word expected(Word i,Word seed) {
    Word a=i*0x9e3779b1u^seed;
    a=(a^(a>>16))*0x7feb352du;
    return (a^(a>>15))*0x846ca68bu;
}
__global__ void fill(Word *p,int n,Word seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)p[i]=expected(i,seed);
}
__global__ void transform(Word *p,int n,Word seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n)p[i]^=expected(i,seed);
}
static long mapped(void *ptr) {
    std::ifstream src("/proc/self/smaps");
    std::string line;
    bool hit=false;
    while(getline(src,line)) {
        unsigned long begin,end;
        long kb;
        if(sscanf(line.c_str(),"%lx-%lx ",&begin,&end)==2)
            hit=begin<=(uintptr_t)ptr&&(uintptr_t)ptr<end;
        if(hit&&sscanf(line.c_str(),"AnonHugePages: %ld kB",&kb)==1)return kb;
    }
    return -1;
}
// Probe how the Tegra CUDA driver chooses fixed GPU offsets. Keep both
// spacers alive until after the last buffer to prevent VA reuse in the gap.
// A successful check needs a matching GMMU trace, not just pointer bits.
struct Aligner {
    void *anchor=nullptr,*gap=nullptr;
    explicit Aligner(bool active) {
        if (!active) return;
        const size_t align=2*MiB;
        const size_t base=16*MiB;
        CHECK(cudaMalloc(&anchor,base));
        size_t padding=(-(uintptr_t(anchor)+base))&(align-1);
        if (padding) CHECK(cudaMalloc(&gap,base+padding));
        printf("anchor_mod=%zu padding=%zu gap_mod=%zu\n",
               uintptr_t(anchor)%align,padding,uintptr_t(gap)%align);
    }
    ~Aligner(){
        if(gap)cudaFree(gap);
        if(anchor)cudaFree(anchor);
    }
};
struct Buffer {
    Word *cpu=nullptr,*gpu=nullptr;
    size_t bytes;
    Word seed;
    long before=0,after=0;
    explicit Buffer(size_t n,int id,bool host,bool huge):bytes(n),seed(id+72) {
        if(!host)CHECK(cudaMalloc(&gpu,n));
        else {
            const size_t align=2*MiB;
            void *raw=mmap(nullptr,n+align,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
            if(raw==MAP_FAILED)throw std::runtime_error("mmap");
            uintptr_t base=(uintptr_t)raw,addr=(base+align-1)&~(align-1);
            if(addr!=base && munmap(raw,addr-base)!=0)throw std::runtime_error("prefix");
            if(munmap((void*)(addr+n),base+align-addr)!=0)throw std::runtime_error("suffix");
            cpu=(Word*)addr;
            if(madvise(cpu,n,huge?MADV_HUGEPAGE:MADV_NOHUGEPAGE))throw std::runtime_error("madvise");
            for(size_t i=0;i<n/sizeof(Word);++i)cpu[i]=expected(i,seed);
            before=mapped(cpu);
            CHECK(cudaHostRegister(cpu,n,cudaHostRegisterMapped));
            CHECK(cudaHostGetDevicePointer((void**)&gpu,cpu,0));
            after=mapped(cpu);
        }
        const int count=n/sizeof(Word);
        if(!host)fill<<<(count+255)/256,256>>>(gpu,count,seed);
        transform<<<(count+255)/256,256>>>(gpu,count,seed+113);
        CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
        printf("allocated=%zu id=%d thp_kib=%ld pinned_thp_kib=%ld device_mod_2m=%llu\n",
               bytes,id,before,after,(unsigned long long)((uintptr_t)gpu%(2*MiB)));
        fflush(stdout);
    }
    Buffer(const Buffer &)=delete;
    void verify() {
        std::vector<Word> chunk(MiB/sizeof(Word));
        for(size_t start=0;start<bytes/sizeof(Word);start+=chunk.size()) {
            const size_t step=std::min(bytes/sizeof(Word)-start,chunk.size());
            const Word *src=cpu?cpu+start:chunk.data();
            if(!cpu)CHECK(cudaMemcpy(chunk.data(),gpu+start,step*sizeof(Word),cudaMemcpyDeviceToHost));
            for(size_t j=0;j<step;++j){
                Word i=start+j;
                if(src[j]!=(expected(i,seed)^expected(i,seed+113)))
                    throw std::runtime_error("Incorrect word "+std::to_string(i));
            }
        }
    }
    ~Buffer(){
        if(cpu){cudaHostUnregister(cpu);munmap(cpu,bytes);}
        else cudaFree(gpu);
    }
};
int main(int argc,char **argv)try{
    if(argc!=2)throw std::runtime_error("device, thp, small, pad, padthp, or padsmall");
    std::string mode=argv[1];
    bool pad=mode=="pad"||mode=="padsmall"||mode=="padthp";
    if(!pad&&mode!="device"&&mode!="thp"&&mode!="small")throw std::runtime_error("mode");
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p,0));
    const long os_page=sysconf(_SC_PAGESIZE);
    if(p.major!=7||p.minor!=2||!p.integrated||(os_page!=4096 && os_page!=65536))
        throw std::runtime_error("Requires Xavier 4 or 64 KiB host");
    printf("os_page=%ld\n",os_page);
    bool h=mode!="device"&&mode!="pad",b=mode=="thp"||mode=="padthp";
    // Pinned-host tail must be an OS-page multiple for munmap. Keep the
    // original ragged 4096-byte tail for device allocations on either OS.
    const size_t tail=h ? size_t(os_page) : 4096;
    int supported=-1;
    if(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,0)!=CUDA_SUCCESS)
        throw std::runtime_error("cuDeviceGetAttribute");
    printf("VMM=%d\n",supported);
    printf("mode=%s driver=%s\n",mode.c_str(),p.name);
    {
      Aligner placement(pad);
      for(int pass=0;pass<2;++pass){
        Buffer first(130*MiB,pass*4,h,b);
        Buffer second(16*MiB+(pad?0:tail),pass*4+1,h,b);
        {
            Buffer third(258*MiB,pass*4+2,h,b);
            third.verify();
        }
        Buffer last(244*MiB+(pad?tail:0),pass*4+3,h,b);
        second.verify();last.verify();first.verify();
      }
    }
    CHECK(cudaDeviceReset());
    puts("PASS all 8 allocations");
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
