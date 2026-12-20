// Exercise the public API. All device-side results are checked, including
// every reuse of the same slots on a new ticket.
#include "fixture.cuh"
using namespace lab;

int main(int argc,char **argv) try {
    require(argc==5,"usage: check FILE.dla CORE TILES GROUP_SIZE");
    Module m(argv[1]);
    const unsigned core=std::stoul(argv[2]), tiles=std::stoul(argv[3]), group=std::stoul(argv[4]);
    require(core<=1 && tiles>=1 && tiles<=64 && group>=1 && group<=16,"geometry");
    const size_t n=tiles*65536u;
    const unsigned words=unsigned(n/16);
    check(cudaSetDevice(0));
    cudaStream_t producer{},consumer{};
    check(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking));
    dlaBuffer_t x{},y{};
    check(dlaMalloc(&x,n));
    check(dlaMalloc(&y,n));
    dlaExecConfig cfg{core,tiles,group};
    dlaExec_t e{};
    require(dlaExecCreate(&e,m.handle,&cfg,x,x)==dlaErrorInvalidValue && !e,"aliased allocation");
    check(dlaExecCreate(&e,m.handle,&cfg,x,y));
    check(dlaModuleUnload(m.handle));
    m.handle=nullptr;
    void *xp{}, *yp{};
    check(dlaBufferGetDevicePointer(&xp,x));
    check(dlaBufferGetDevicePointer(&yp,y));
    check(dlaFree(x));
    check(dlaFree(y));
    // Both allocations must survive because the exec still references them.
    unsigned *bad=nullptr;
    check(cudaMalloc(&bad,sizeof(*bad)));
    check(cudaMemsetAsync(bad,0,sizeof(*bad),producer));
    dlaResetView reset{};
    check(dlaExecGetResetView(&reset,e));
    require(reset.tiles==tiles && reset.bytes>0 && dlaResetCount(reset)<=words,"reset extent");
    require(dlaExecSubmit(e)==dlaErrorState,"submit before record");
    require(dlaLaunchAsync(e,nullptr)==dlaErrorInvalidValue,"null stream");
    for (unsigned k=0;k<12;k++) {
        const bool split=k%3!=0;
        const bool fused=k%3==2;
        fill<<<words/256,256,0,producer>>>(static_cast<uint4*>(xp),nullptr,words,k+1,
                                         fused ? reset : dlaResetView{},dlaResetView{});
        check(cudaGetLastError());
        if (!split) check(dlaLaunchAsync(e,producer));
        else {
            check(dlaExecRecordInput(e,producer,fused ? dlaResetInProducer : dlaDefault));
            require(dlaExecDestroy(e)==dlaErrorBusy,"premature destruction");
            require(dlaExecRecordInput(e,producer,dlaDefault)==dlaErrorBusy,"double record");
            require(dlaStreamWaitExec(consumer,e)==dlaErrorState,"premature wait");
            check(dlaExecSubmitNext(e));
            if (tiles>group) {
                require(dlaStreamWaitExec(consumer,e)==dlaErrorState,"partial wait");
                check(dlaExecSubmit(e));
            }
            require(dlaExecSubmit(e)==dlaErrorState,"double submit");
            check(dlaStreamWaitExec(consumer,e));
        }
        auto s=split ? consumer : producer;
        verify<<<words/256,256,0,s>>>(static_cast<const uint4*>(yp),nullptr,words,k+1,m.swap,bad);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        if (k%2) check(dlaExecQuery(e)); else check(dlaExecSynchronize(e));
    }
    unsigned failures=0;
    check(cudaMemcpy(&failures,bad,sizeof(failures),cudaMemcpyDeviceToHost));
    check(dlaExecDestroy(e));
    check(cudaFree(bad));
    check(cudaStreamDestroy(consumer));
    check(cudaStreamDestroy(producer));
    require(!failures,"mismatched output vectors "+std::to_string(failures));
    std::printf("PASS core=%u tiles=%u group=%u jobs=%u bytes=%zu\n",core,tiles,group,12*tiles,12*n);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"check: %s\n",e.what());
    return 1;
}
