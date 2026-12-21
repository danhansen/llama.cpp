#pragma once

// Two Xavier DLA engines, one main CUDA stream and a pair of auxiliary
// streams for the producer and consumer. The caller owns all CUDA context
// and module setup. An execution must outlive every event involving it.
#include "dla_prefetch.hpp"
#include "dla_reset.cuh"
#include "dla_submitter.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef DLA_NVTX
#    include <nvtx3/nvToolsExt.h>
#endif

namespace xavier_dla {
inline void check(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

inline void cuda_ok(cudaError_t s, const char * what) {
    if (s != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " " + cudaGetErrorString(s));
    }
}

inline void native(dlaError_t rc) {
    if (rc != dlaSuccess) {
        throw std::runtime_error(dlaGetErrorString(rc));
    }
}

#define XAV_CUDA(call) ::xavier_dla::cuda_ok((call), #call)

struct Region {
    explicit Region(const char * name) {
#ifdef DLA_NVTX
        nvtxRangePushA(name);
#else
        (void) name;
#endif
    }

    ~Region() {
#ifdef DLA_NVTX
        nvtxRangePop();
#endif
    }

    Region(const Region &) = delete;
};

struct Event {
    cudaEvent_t e = nullptr;

    Event() { XAV_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }

    Event(const Event &) = delete;

    ~Event() {
        if (e) {
            cudaEventDestroy(e);
        }
    }

    void record(cudaStream_t s) { XAV_CUDA(cudaEventRecord(e, s)); }

    void wait(cudaStream_t s) { XAV_CUDA(cudaStreamWaitEvent(s, e, 0)); }
};

struct Stream {
    cudaStream_t s{};
    Stream(const Stream &) = delete;

    Stream() {
        int lo, hi;
        XAV_CUDA(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        XAV_CUDA(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, hi));
    }

    ~Stream() { cudaStreamDestroy(s); }
};

template <typename T> struct Device {
    T *    p               = nullptr;
    size_t count           = 0;
    Device()               = default;
    Device(const Device &) = delete;

    explicit Device(size_t n) { alloc(n); }

    void alloc(size_t n) {
        check(n > 0 && !p, "alloc");
        count = n;
        XAV_CUDA(cudaMalloc(&p, sizeof(T) * count));
    }

    void upload(const std::vector<T> & v) {
        if (!p) {
            alloc(v.size());
        }
        check(v.size() == count, "upload extent");
        XAV_CUDA(cudaMemcpy(p, v.data(), sizeof(T) * count, cudaMemcpyHostToDevice));
    }

    ~Device() {
        if (p) {
            cudaFree(p);
        }
    }
};

struct Storage {
    dlaBuffer_t   mem{};
    signed char * p = nullptr;

    explicit Storage(size_t n) {
        native(dlaMalloc(&mem, n));
        void * base   = nullptr;
        auto   status = dlaBufferGetDevicePointer(&base, mem);
        if (status != dlaSuccess) {
            dlaFree(mem);
            native(status);
        }
        p = static_cast<signed char *>(base);
    }

    Storage(const Storage &) = delete;

    ~Storage() {
        if (mem) {
            dlaFree(mem);
        }
    }
};

template <int Channels> struct ProjectionBank {
    static_assert(Channels % 64 == 0 && Channels <= 2048);
    Storage      result;
    dlaExec_t    exec{}, peer{};
    dlaResetView dep{};
    unsigned     programs = 0;
    const int    tokens, outputs, parts;

    ProjectionBank(int n, int m, int p) : result(size_t(n) * m * p), tokens(n), outputs(m), parts(p) {}

    ProjectionBank(const ProjectionBank &) = delete;

    unsigned append(unsigned core, Storage & input, tegra_dla::Module mod) {
        Region        install("load_install");
        dlaModuleInfo info{};
        native(dlaModuleGetInfo(mod.get(), &info));
        const auto &a = info.input, &b = info.output;
        check(a.channels == Channels && b.channels == unsigned(outputs) && a.width == 64 && b.width == 64 &&
                  a.height == unsigned(tokens) / 64 && b.height == unsigned(tokens) / 64 &&
                  a.bytes == size_t(Channels) * tokens && b.bytes == size_t(outputs) * tokens,
              "projection shape");
        unsigned index = 0;
        if (!exec) {
            const dlaExecConfig cfg{ core, unsigned(parts), unsigned(parts) };
            if (peer) {
                native(dlaExecCreateOnQueue(&exec, peer, mod.get(), &cfg, input.mem, result.mem));
            } else {
                native(dlaExecCreate(&exec, mod.get(), &cfg, input.mem, result.mem));
            }
            native(dlaExecGetResetView(&dep, exec));
            constexpr unsigned threads = 32 * ((Channels + 255) / 256);
            check(dep.tiles == unsigned(parts) && dlaResetCount(dep) <= unsigned(parts) * tokens * threads,
                  "reset extent");
        } else {
            native(dlaExecAddModule(&index, exec, mod.get()));
        }
        check(index == programs, "program order");
        ++programs;
        return index;
    }

    ~ProjectionBank() {
        if (exec && dlaExecDestroy(exec) != dlaSuccess) {
            std::fprintf(stderr, "DLA execution teardown failed\n");
        }
    }
};

inline void sync_pair(dlaExec_t left, dlaExec_t right) {
    native(dlaExecSynchronize(left));
    native(dlaExecSynchronize(right));
}

// Several layouts can share each hardware queue. Serialize changes in
// ownership and check both completion statuses before reusing either
// channel. CUDA events order the in-flight copies on the device.
struct QueuePair {
    Submitter worker;
    dlaExec_t last[2]{};

    void clear() { last[0] = last[1] = nullptr; }

    void submit(const char *   label,
                const Event &  producer,
                const Stream & pack,
                const Stream & join,
                dlaExec_t      left,
                dlaExec_t      right) {
        {
            Region limit(label);
            // The independent GPU prefix was already enqueued. Bound host
            // lead to one layer before programming the next command.
            XAV_CUDA(cudaEventSynchronize(producer.e));
            if (last[0] && (last[0] != left || last[1] != right)) {
                sync_pair(last[0], last[1]);
            }
            last[0] = left;
            last[1] = right;
            native(dlaExecRecordInput(left, pack.s, dlaResetInProducer));
            native(dlaExecRecordInput(right, pack.s, dlaResetInProducer));
        }
        worker.run([&](unsigned core) { native(dlaExecSubmit(core ? right : left)); });
        native(dlaStreamWaitExec(join.s, left));
        native(dlaStreamWaitExec(join.s, right));
    }
};
}  // namespace xavier_dla
