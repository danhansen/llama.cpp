// Device check for fan-out from an immutable prefix. Rebinding constants
// and waiting for a prefix must leave the remaining input slots intact.
#include "fixture.cuh"
using namespace lab;

static __global__ void match_repeated(const uint4 *out, unsigned words, unsigned slots,
                                     unsigned epoch, unsigned first, unsigned *bad) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned tile=i/words;
    const unsigned src=i%(words*slots);
    const uint4 expected=pattern(src^(first^(tile%2)),epoch);
    const uint4 actual=out[i];
    if ((expected.x^actual.x)|(expected.y^actual.y)|(expected.z^actual.z)|(expected.w^actual.w))
        atomicAdd(bad,1u);
}

int main(int argc, char **argv) try {
    require(argc==4,"usage: reuse FIRST.dla SECOND.dla CORE");
    const unsigned core=std::stoul(argv[3]);
    Module a(argv[1]),b(argv[2]);
    require(core<2 && a.swap!=b.swap,"different test modules on core zero or one");
    check(cudaSetDevice(0));
    constexpr unsigned n=65536, words=n/sizeof(uint4), tiles=6;
    const dlaExecConfig cfg{core,tiles,2};
    const dlaExecConfig one{core,1,1};
    cudaStream_t producer{},consumer{};
    check(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking));
    unsigned *bad=nullptr;
    check(cudaMalloc(&bad,sizeof(*bad)));
    check(cudaMemsetAsync(bad,0,sizeof(*bad),producer));
    check(cudaStreamSynchronize(producer));
    dlaBuffer_t tiny{},y{},origin{},large{};
    check(dlaMalloc(&large,7*n));
    check(dlaMalloc(&tiny,n));
    check(dlaMalloc(&origin,n));
    check(dlaMalloc(&y,n*tiles));
    void *yp{};
    check(dlaBufferGetDevicePointer(&yp,y));
    dlaExec_t owner{},e{};
    check(dlaExecCreate(&owner,a.handle,&one,tiny,origin));
    for (unsigned invalid : {0u,4u,5u,7u,~0u}) {
        require(dlaExecCreateWithInputReuse(&e,owner,a.handle,&cfg,large,y,invalid)==dlaErrorInvalidValue &&
                !e,"invalid input count");
    }
    require(dlaExecCreateWithInputReuse(&e,owner,a.handle,&cfg,tiny,y,2)==dlaErrorInvalidValue &&
            !e,"short input");
    require(dlaExecCreateWithInputReuse(&e,owner,a.handle,&cfg,tiny,origin,1)==dlaErrorInvalidValue &&
            !e,"short output");
    require(dlaExecCreateWithInputReuse(&e,owner,a.handle,&cfg,y,y,1)==dlaErrorInvalidValue &&
            !e,"alias");
    unsigned count=0;
    for (unsigned slots : {1u,2u,3u,6u}) {
        dlaBuffer_t x{};
        check(dlaMalloc(&x,n*slots));
        void *xp{};
        check(dlaBufferGetDevicePointer(&xp,x));
        check(dlaExecCreateWithInputReuse(&e,owner,a.handle,&cfg,x,y,slots));
        check(dlaFree(x));
        uint32_t id=0;
        check(dlaExecAddModule(&id,e,b.handle));
        require(id==1,"second program");
        dlaResetView view{};
        check(dlaExecGetResetView(&view,e));
        require(view.tiles==tiles && dlaResetCount(view)<=words,"private resets");
        for (unsigned trial=0;trial<12;++trial) {
            const unsigned epoch=slots*23+trial;
            uint32_t ids[tiles];
            for (unsigned i=0;i<tiles;++i) ids[i]=(i+trial)%2;
            check(dlaStreamAcquireExecTiles(producer,e,ids,tiles));
            fill<<<slots*words/256,256,0,producer>>>(static_cast<uint4*>(xp),nullptr,slots*words,
                                                    epoch,view,dlaResetView{});
            check(cudaGetLastError());
            check(dlaExecRecordInput(e,producer,dlaResetInProducer));
            check(dlaExecSubmit(e));
            check(dlaStreamWaitExecPrefix(consumer,e,2));
            const unsigned swap=a.swap^(trial%2);
            match_repeated<<<2*words/256,256,0,consumer>>>(static_cast<const uint4*>(yp),words,slots,epoch,swap,bad);
            check(cudaGetLastError());
            check(dlaStreamWaitExec(consumer,e));
            match_repeated<<<tiles*words/256,256,0,consumer>>>(static_cast<const uint4*>(yp),words,slots,epoch,swap,bad);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(consumer));
            check(dlaExecSynchronize(e));
            count+=tiles;
        }
        check(dlaExecDestroy(e));
        e=nullptr;
    }
    check(dlaExecDestroy(owner));
    unsigned errors=0;
    check(cudaMemcpy(&errors,bad,sizeof(errors),cudaMemcpyDeviceToHost));
    check(cudaFree(bad));
    check(dlaFree(large));
    check(dlaFree(tiny));
    check(dlaFree(origin));
    check(dlaFree(y));
    check(cudaStreamDestroy(producer));
    check(cudaStreamDestroy(consumer));
    require(errors==0 && count==288,"reused input mismatch");
    std::cout<<"PASS repeated inputs core="<<core<<" jobs="<<count<<'\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
