// Exercise the public API. All device-side results are checked, including
// every reuse of the same slots on a new ticket.
#include "fixture.cuh"
using namespace lab;

int main(int argc,char **argv) try {
    require(argc==5 || argc==7,"usage: check FILE.dla CORE TILES GROUP_SIZE [ALTERNATE.dla INCOMPATIBLE.dla]");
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
    if (argc==7) {
        Module alt(argv[5]),other(argv[6]);
        uint32_t id=0;
        require(m.swap!=alt.swap,"same transformation");
        require(dlaExecAddModule(&id,e,other.handle)==dlaErrorMismatch,"incompatible module");
        check(dlaExecAddModule(&id,e,alt.handle));
        require(id==1,"module index");
        require(dlaStreamAcquireExec(producer,e,2)==dlaErrorInvalidValue,"out-of-range module");
    }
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
    unsigned launches=0,extra_jobs=0;
    for (unsigned k=0;k<12;k++,++launches) {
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
                check(dlaStreamWaitExecPrefix(consumer,e,group));
                require(dlaExecQuery(e)==dlaErrorBusy,"prefix must not release slots");
                const auto ready=group*words/tiles;
                verify<<<ready/256,256,0,consumer>>>(static_cast<const uint4*>(yp),nullptr,ready,k+1,m.swap,bad);
                check(cudaGetLastError());
                check(dlaExecSubmit(e));
            }
            if (tiles>group)
                require(dlaStreamWaitExec(producer,e)==dlaErrorBusy,"changed consumer");
            require(dlaExecSubmit(e)==dlaErrorState,"double submit");
            check(dlaStreamWaitExec(consumer,e));
        }
        auto s=split ? consumer : producer;
        verify<<<words/256,256,0,s>>>(static_cast<const uint4*>(yp),nullptr,words,k+1,m.swap,bad);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        if (k%2) check(dlaExecQuery(e)); else check(dlaExecSynchronize(e));
    }
    if (argc==7) {
        // No readback between launches. Reusing the consumer stream as the
        // next producer orders writes after all previous output reads.
        for (unsigned k=0;k<16;++k,++launches) {
            const unsigned id=k%2;
            check(dlaStreamAcquireExec(producer,e,id));
            require(dlaExecRecordInput(e,consumer,dlaDefault)==dlaErrorBusy,"different producer");
            fill<<<words/256,256,0,producer>>>(static_cast<uint4*>(xp),nullptr,words,100+k,
                                              reset,dlaResetView{});
            check(cudaGetLastError());
            check(dlaExecRecordInput(e,producer,dlaResetInProducer));
            check(dlaExecSubmit(e));
            check(dlaStreamWaitExec(consumer,e));
            verify<<<words/256,256,0,consumer>>>(static_cast<const uint4*>(yp),nullptr,words,100+k,
                                               m.swap^id,bad);
            check(cudaGetLastError());
            std::swap(producer,consumer);
        }
        check(cudaStreamSynchronize(producer));
        // Vary the transformation across tiles in a single group. Include
        // the tail of a partial group and reuse the host array immediately.
        uint32_t ids[64]{};
        require(dlaStreamAcquireExecTiles(producer,e,nullptr,tiles)==dlaErrorInvalidValue,"null list");
        require(dlaStreamAcquireExecTiles(producer,e,ids,tiles-1)==dlaErrorInvalidValue,"short list");
        ids[tiles-1]=2;
        require(dlaStreamAcquireExecTiles(producer,e,ids,tiles)==dlaErrorInvalidValue,"bad last tile");
        for (unsigned k=0;k<4;++k,++launches) {
            for (unsigned i=0;i<tiles;++i) ids[i]=(i+k)%2;
            check(dlaStreamAcquireExecTiles(producer,e,ids,tiles));
            for (unsigned i=0;i<tiles;++i) ids[i]=2;
            fill<<<words/256,256,0,producer>>>(static_cast<uint4*>(xp),nullptr,words,150+k,
                                              reset,dlaResetView{});
            check(cudaGetLastError());
            check(dlaExecRecordInput(e,producer,dlaResetInProducer));
            check(dlaExecSubmit(e));
            check(dlaStreamWaitExec(consumer,e));
            verify<<<words/256,256,0,consumer>>>(static_cast<const uint4*>(yp),nullptr,words,150+k,
                                                m.swap^(k%2),bad,words/tiles);
            check(cudaGetLastError());
            std::swap(producer,consumer);
        }
        check(cudaStreamSynchronize(producer));
        // Start the next producer on the other stream without an intervening
        // CPU synchronization. Only the final output is needed in this loop.
        for (unsigned k=0;k<8;++k,++launches) {
            const unsigned id=k%2;
            check(dlaStreamAcquireExec(producer,e,id));
            fill<<<words/256,256,0,producer>>>(static_cast<uint4*>(xp),nullptr,words,200+k,
                                              dlaResetView{},dlaResetView{});
            check(cudaGetLastError());
            check(dlaLaunchAsync(e,producer));
            std::swap(producer,consumer);
        }
        check(dlaExecSynchronize(e));
        verify<<<words/256,256,0,consumer>>>(static_cast<const uint4*>(yp),nullptr,words,207,m.swap^1u,bad);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(consumer));
        // Alternate two layouts on the original physical queue. Keep
        // their tensor storage independent and queue the second input
        // before the previous layout is retired.
        Module other(argv[6]);
        dlaExecConfig single{core,1,1},wrong{core^1u,1,1};
        dlaExec_t peer{};
        dlaBuffer_t a{},b{};
        check(dlaMalloc(&a,65536));
        check(dlaMalloc(&b,65536));
        void *ap{},*bp{};
        check(dlaBufferGetDevicePointer(&ap,a));
        check(dlaBufferGetDevicePointer(&bp,b));
        require(dlaExecCreateOnQueue(&peer,nullptr,other.handle,&single,a,b)==dlaErrorInvalidValue && !peer,"null peer");
        require(dlaExecCreateOnQueue(&peer,e,other.handle,&wrong,a,b)==dlaErrorInvalidValue && !peer,"wrong core");
        check(dlaExecCreateOnQueue(&peer,e,other.handle,&single,a,b));
        check(dlaFree(a));
        check(dlaFree(b));
        for(unsigned j=0;j<8;++j){
            check(dlaStreamAcquireExec(producer,e,0));
            fill<<<words/256,256,0,producer>>>(static_cast<uint4*>(xp),nullptr,words,300+j,
                                              dlaResetView{},dlaResetView{});
            check(cudaGetLastError());
            check(dlaLaunchAsync(e,producer));
            ++launches;
            fill<<<16,256,0,consumer>>>(static_cast<uint4*>(ap),nullptr,4096,400+j,
                                         dlaResetView{},dlaResetView{});
            check(cudaGetLastError());
            require(dlaLaunchAsync(peer,consumer)==dlaErrorBusy,"live layout");
            verify<<<words/256,256,0,producer>>>(static_cast<const uint4*>(yp),nullptr,words,300+j,m.swap,bad);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(producer));
            check(dlaExecQuery(e));
            if(j==7){
                check(dlaExecDestroy(e));
                e=nullptr;
            }
            check(dlaLaunchAsync(peer,consumer));
            if(e)require(dlaExecRecordInput(e,producer,dlaDefault)==dlaErrorBusy,"active peer");
            verify<<<16,256,0,consumer>>>(static_cast<const uint4*>(bp),nullptr,4096,400+j,other.swap,bad);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(consumer));
            check(dlaExecSynchronize(peer));
            ++extra_jobs;
        }
        check(dlaExecDestroy(peer));
    }
    unsigned failures=0;
    check(cudaMemcpy(&failures,bad,sizeof(failures),cudaMemcpyDeviceToHost));
    if(e)check(dlaExecDestroy(e));
    check(cudaFree(bad));
    check(cudaStreamDestroy(consumer));
    check(cudaStreamDestroy(producer));
    require(!failures,"mismatched output vectors "+std::to_string(failures));
    std::printf("PASS core=%u tiles=%u group=%u jobs=%u bytes=%zu\n",core,tiles,group,launches*tiles+extra_jobs,launches*n+extra_jobs*size_t(65536));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"check: %s\n",e.what());
    return 1;
}
