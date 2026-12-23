// CUDA and Tegra-specific functions for the Rust launch scheduler.
#include "platform.h"
#include "small-images.h"
#include "registered.h"
#include "dla_reset.cuh"
#include <array>
#include <atomic>
#include <memory>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#ifdef DLA_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace xdla {
namespace {

template<class F> int protect(F f) noexcept {
    try { return f(); }
    catch (const CudaError &e) {
        std::fprintf(stderr, "DLA CUDA integration: %s\n", e.what());
        return dlaErrorCuda;
    } catch (const Unsupported &e) {
        std::fprintf(stderr, "DLA platform: %s\n", e.what());
        return dlaErrorUnsupported;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "DLA platform: %s\n", e.what());
        return dlaErrorDevice;
    } catch (...) { return dlaErrorInternal; }
}

struct Memory : Unique {
    Fd client{"/dev/nvmap"};
    Registered io;
    explicit Memory(size_t bytes) : io(client.n, bytes) {}
};

struct Trace : Unique {
#ifdef DLA_NVTX
    explicit Trace(unsigned core) { nvtxRangePushA(core ? "ioctl1" : "ioctl0"); }
    ~Trace() { nvtxRangePop(); }
#else
    explicit Trace(unsigned) {}
#endif
};
struct Event : Unique {
    cudaEvent_t event{};
    Event() { check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create join event"); }
    ~Event() { cudaEventDestroy(event); }
};

__global__ void restore(dlaResetView view) {
    dlaResetAt(view, blockIdx.x * blockDim.x + threadIdx.x);
}

int stream_status(cudaStream_t s) {
    unsigned flags = 0;
    check_cuda(cudaStreamGetFlags(s, &flags), "stream flags");
    if (!(flags & cudaStreamNonBlocking)) return dlaErrorInvalidValue;
    cudaStreamCaptureStatus capture;
    check_cuda(cudaStreamIsCapturing(s, &capture), "stream capture");
    return capture == cudaStreamCaptureStatusNone ? dlaSuccess : dlaErrorUnsupported;
}

// Descriptors and fences must stay at their original addresses once bound.
struct Tile {
    nvdev_fence pre{};
    nvdev_fence post[2]{};
    nvdla_status_notify before{}, after{};
    std::vector<nvdla_mem_handle> addresses;
};

// Different input extents can use the same immutable convolution data.
// Keep the pin alive exactly as long as its users, independently of which
// execution was installed first. The queue owns the NvMap client.
struct Constant : Unique {
    Buffer buffer;
    std::unique_ptr<Pin> pin;
    Constant(int client, Queue &queue, const dlaSegmentInfo &s)
        : buffer(client, s.bytes) {
        buffer.store(s.image, s.bytes);
        pin = std::make_unique<Pin>(queue, buffer, true);
    }
};

struct Variant : Unique {
    std::vector<std::shared_ptr<Constant>> constants;
    std::vector<std::unique_ptr<Buffer>> memory;
    std::vector<std::unique_ptr<Pin>> pins;
    std::vector<std::vector<nvdla_mem_handle>> table;
};

struct Run;
struct EngineQueue : Unique {
    Queue device;
    std::atomic<Run *> active{nullptr};
    explicit EngineQueue(unsigned core) : device(core) {}
    std::unique_ptr<Fd> client;
    std::mutex lock;
    std::map<std::tuple<unsigned,unsigned,size_t>,std::weak_ptr<Constant>> images;
    size_t reused = 0;
    ~EngineQueue() {
        if (reused && std::getenv("LLAMA_XAVIER_DLA_TRACE")) {
            std::fprintf(stderr, "DLA queue %u shared %zu immutable bytes\n", device.engine, reused);
        }
    }

    uint32_t share(unsigned program, unsigned slot, const dlaSegmentInfo &s,
                   std::vector<std::shared_ptr<Constant>> &owners) {
        static const bool enabled = [] {
            const char *v = std::getenv("XAVIER_DLA_SHARE_CONSTANTS");
            return v && std::strcmp(v,"1") == 0;
        }();
        if (!enabled || s.flags != 3 || s.domain || s.dependency || !s.image || s.bytes < (1u<<20)) {
            return 0;
        }
        std::lock_guard<std::mutex> guard(lock);
        if (!client) client = std::make_unique<Fd>("/dev/nvmap");
        // Program order is a lookup hint only. Never alias unequal bytes.
        auto &entry = images[std::make_tuple(program,slot,s.bytes)];
        auto image = entry.lock();
        if (!image) {
            image = std::make_shared<Constant>(client->n,device,s);
            entry = image;
        } else if (!image->buffer.equals(s.image,s.bytes)) {
            return 0;
        } else {
            reused += s.bytes;
        }
        owners.push_back(image);
        return image->pin->id();
    }
};

struct Run : Unique {
    static constexpr uint32_t stripe = 128;
    static constexpr uint32_t pristine = 16384;
    // A status record occupies 16 bytes. Keep the 512-byte spacing used
    // by the hybrid path. Reserve one extra slot so a tile never
    // overwrites the status it needs to read, even in a one-tile launch.
    static constexpr uint32_t status_base = 24576;
    static constexpr uint32_t status_stride = 512;
    static constexpr uint32_t base = 65536;
    // The reset image ends at the start of the status ring. Give each
    // writable copy the same extent. Reset only the actual vector count.
    static constexpr uint32_t stride = 8192;
    std::shared_ptr<EngineQueue> engine;
    Queue &queue;
    Memory control;
    Pin sync, x, y;
    Event joined;
    unsigned tiles;
    dlaResetView view{};
    std::vector<std::shared_ptr<Constant>> constants;
    std::vector<std::unique_ptr<Buffer>> memory;
    std::vector<std::unique_ptr<Pin>> pins;
    std::vector<std::unique_ptr<Variant>> variants;
    SmallImages descriptors;
    std::vector<Tile> tile;
    std::vector<nvdla_ioctl_submit_task> tasks;
    uint32_t ticket = 0;
    uint32_t tail = 0;
    uint32_t status_offset(uint32_t slot) const {
        return status_base + status_stride * slot;
    }

    Run(dlaModule_t mod, const dlaExecConfig &cfg, Memory &input, Memory &output, Run *peer, uint32_t input_slots)
        : engine(peer ? peer->engine : std::make_shared<EngineQueue>(cfg.core)),
          queue(engine->device), control(base + stride * cfg.tiles), sync(queue,control.io),
          x(queue,input.io), y(queue,output.io), tiles(cfg.tiles), tile(tiles), tasks(tiles) {
        static_assert(MAX_NVDLA_TASKS_PER_SUBMIT >= 16);
        static_assert(pristine + stride <= status_base);
        static_assert(status_base + status_stride * 64 + 16 <= base);
        require(tiles <= 64 && tiles * stripe + 4 <= pristine, "semaphore extent");
        dlaModuleInfo info{};
        require(dlaModuleGetInfo(mod,&info)==dlaSuccess && info.segments <= MAX_NVDLA_BUFFERS_PER_TASK, "module");
        for (unsigned i=0; i<info.segments; ++i) {
            dlaSegmentInfo s{};
            require(dlaModuleGetSegment(mod,i,&s)==dlaSuccess,"segment");
            nvdla_mem_handle address{};
            address.type = s.domain ? NVDLA_BUFFER_TYPE_CV : NVDLA_BUFFER_TYPE_MC;
            uint32_t step = 0;
            if (s.flags == 5 || s.flags == 9) {
                address.handle = s.flags == 5 ? x.id() : y.id();
                step = s.bytes;
            } else if (s.dependency) {
                require(s.image && s.bytes <= stride && s.bytes % 16 == 0 && !view.bytes, "dependency size");
                address.handle = sync.id();
                address.offset = base;
                step = stride;
                view = {control.io.gpu(base),control.io.gpu(pristine),s.bytes,stride,tiles};
                check_cuda(cudaMemcpy(control.io.gpu(pristine),s.image,s.bytes,cudaMemcpyHostToDevice),"stage dependency");
            } else if (const auto shared = engine->share(0,i,s,constants)) {
                address.handle = shared;
            } else {
                // One image of constants and one scratch region per queue.
                // The previous tile's semaphore protects reuse of its scratch.
                memory.emplace_back(std::make_unique<Buffer>(control.client.n,s.bytes,s.domain != 0));
                auto &buf = *memory.back();
                if (s.image) buf.store(s.image,s.bytes);
                else if (!s.domain) buf.store(std::vector<uint8_t>(s.bytes,0).data(),s.bytes);
                pins.emplace_back(std::make_unique<Pin>(queue,buf));
                address.handle = pins.back()->id();
                descriptors.remember(i,s,address.handle);
            }
            // Reuse only the input segment. Scratch ordering, outputs,
            // fences and mutable dependency images retain their old stride.
            for (unsigned i=0; i<tiles; ++i) {
                auto slot = address;
                slot.offset += (s.flags == 5 ? i % input_slots : i) * step;
                tile[i].addresses.push_back(slot);
            }
        }
        require(view.bytes != 0, "missing dependency image");
        for (unsigned i=0; i<tiles; ++i) {
            auto &t = tile[i];
            t.pre.type = NVDEV_FENCE_TYPE_SEMAPHORE;
            t.pre.action = NVDEV_FENCE_WAIT;
            t.pre.semaphore_handle = sync.id();
            t.pre.semaphore_offset = i * stripe;
            t.post[0].type = NVDEV_FENCE_TYPE_SEMAPHORE;
            t.post[0].action = NVDEV_FENCE_SIGNAL;
            t.post[0].semaphore_handle = sync.id();
            t.post[0].semaphore_offset = (i+1) * stripe;
            t.post[1].type = NVDEV_FENCE_TYPE_SYNCPT;
            t.post[1].action = NVDEV_FENCE_SIGNAL;
            auto &cmd = tasks[i];
            t.before.handle = t.after.handle = sync.id();
            cmd.num_eof_task_status = 1;
            cmd.eof_task_status = uintptr_t(&t.after);
            cmd.num_prefences = 1;
            cmd.prefences = uintptr_t(&t.pre);
            cmd.num_postfences = 2;
            cmd.postfences = uintptr_t(t.post);
            cmd.num_addresses = uint32_t(t.addresses.size());
            cmd.address_list = uintptr_t(t.addresses.data());
            cmd.timeout = 30000;
        }
    }

    int add(dlaModule_t mod, uint32_t *index) {
        // The Rust layer has matched the fixed layout and dependency bytes.
        // Install a complete alternate address table, leaving all previous
        // tables alive until teardown. Only immutable constants get new pins.
        auto v = std::make_unique<Variant>();
        // Commit borrowed handles only after the variant owns its pins.
        auto pending = descriptors;
        for (const auto &t : tile) v->table.push_back(t.addresses);
        for (unsigned i=0; i<tile[0].addresses.size(); ++i) {
            dlaSegmentInfo s{};
            require(dlaModuleGetSegment(mod,i,&s)==dlaSuccess,"variant descriptor");
            if (s.flags != 3 || s.dependency) continue;
            require(!s.domain && s.image, "expected DRAM constant");
            auto handle = descriptors.find(i,s);
            if (!handle) handle = engine->share(unsigned(variants.size()+1),i,s,v->constants);
            if (!handle) {
                v->memory.emplace_back(std::make_unique<Buffer>(control.client.n,s.bytes));
                auto &b = *v->memory.back();
                b.store(s.image,s.bytes);
                v->pins.emplace_back(std::make_unique<Pin>(queue,b));
                handle = v->pins.back()->id();
                pending.remember(i,s,handle);
            }
            for (auto &list : v->table) list[i].handle = handle;
        }
        variants.emplace_back(std::move(v));
        descriptors = std::move(pending);
        *index = uint32_t(variants.size());
        return dlaSuccess;
    }

    int select(cudaStream_t s, const uint32_t *indices, uint32_t count, bool wait_previous) {
        if (!indices || (count != tiles && count != 1)) return dlaErrorInvalidValue;
        // Validate the entire selection before queuing any dependency or
        // modifying any task. No user storage is retained by the queue.
        for (unsigned i=0; i<count; ++i)
            if (indices[i] > variants.size()) return dlaErrorInvalidValue;
        if (int rc = stream_status(s)) return rc;
        if (wait_previous) check_cuda(cudaStreamWaitEvent(s,joined.event,0),"order successive launches");
        for (unsigned i=0; i<tiles; ++i) {
            const auto index = indices[count == 1 ? 0 : i];
            auto &addresses = index ? variants[index-1]->table[i] : tile[i].addresses;
            tasks[i].address_list = uintptr_t(addresses.data());
        }
        return dlaSuccess;
    }

    int record(cudaStream_t s, uint32_t epoch, unsigned flags) {
        if (int rc = stream_status(s)) return rc;
        // A peer may have a completely different tensor layout and tile
        // count. Only the current execution can extend its stream chain.
        // After a device error retain ownership, just like its live pins.
        Run *idle = nullptr;
        if (!engine->active.compare_exchange_strong(idle, this) && idle != this)
            return dlaErrorBusy;
        if (flags == dlaDefault) {
            restore<<<(dlaResetCount(view)+127)/128,128,0,s>>>(view);
            check_cuda(cudaGetLastError(),"restore dependencies");
        }
        control.io.write(s,0,epoch);
        // Match the observed cuDLA status chain across list and stream
        // changes. Completion is ordered separately by the semaphore.
        bool have_previous = ticket != 0;
        ticket = epoch;
        for (unsigned i=0; i<tiles; ++i) {
            auto &t = tile[i];
            auto &task = tasks[i];
            task.num_input_task_status = have_previous ? 1 : 0;
            task.input_task_status = have_previous ? uintptr_t(&t.before) : 0;
            t.before.offset = status_offset(tail);
            tail = tail == tiles ? 0 : tail + 1;
            t.after.offset = status_offset(tail);
            have_previous = true;
            t.pre.semaphore_value = ticket;
            t.post[0].semaphore_value = ticket;
            t.post[1] = {};
            t.post[1].type = NVDEV_FENCE_TYPE_SYNCPT;
            t.post[1].action = NVDEV_FENCE_SIGNAL;
        }
        return dlaSuccess;
    }

    int submit(uint32_t start, uint32_t count) {
        require(start < tiles && count <= tiles-start && count && count <= MAX_NVDLA_TASKS_PER_SUBMIT, "batch");
        nvdla_submit_args args{};
        args.tasks = uintptr_t(tasks.data()+start);
        args.num_tasks = count;
        {
            Trace range(queue.engine);
            checked(ioctl(queue.fd(),NVDLA_IOCTL_SUBMIT,&args),"submit");
        }
        for (unsigned i=start; i<start+count; ++i)
            require(tile[i].post[1].syncpoint_index != 0,"missing syncpoint");
        return dlaSuccess;
    }

    int wait(cudaStream_t s, uint32_t epoch, uint32_t prefix) {
        if (int rc = stream_status(s)) return rc;
        require(ticket == epoch,"stale join");
        // Only the final wait records the event authorizing reuse.
        if (prefix) {
            if (prefix>=tiles) return dlaErrorInvalidValue;
            control.io.wait(s,prefix*stripe,epoch);
            return dlaSuccess;
        }
        control.io.wait(s,tiles*stripe,epoch);
        check_cuda(cudaEventRecord(joined.event,s),"enqueue completion");
        return dlaSuccess;
    }

    int done(bool block) {
        auto rc = block ? cudaEventSynchronize(joined.event) : cudaEventQuery(joined.event);
        if (rc == cudaErrorNotReady) return dlaErrorNotReady;
        check_cuda(rc,"query completion");
        require(control.io.observe(tiles*stripe)==ticket, "completion semaphore");
        // T194 dla_task_status_notifier is 16 bytes, little-endian.
        // The last halfword holds task status. The engine field at +8
        // can be nonzero on success. Read only after the joined event.
        for (const auto &t : tile) {
            const uint32_t off = t.after.offset;
            const uint64_t timestamp = uint64_t(control.io.observe(off)) |
                                       (uint64_t(control.io.observe(off+4)) << 32);
            const uint32_t status = control.io.observe(off+12) >> 16;
            require(timestamp && status == 0, "missing or unsuccessful task notification");
        }
        Run *self = this;
        require(engine->active.compare_exchange_strong(self, nullptr), "lost queue ownership");
        return dlaSuccess;
    }
};
} // namespace
} // namespace xdla

using namespace xdla;

extern "C" int xdla_alloc(void **out, void **device, size_t bytes) {
    return protect([&] {
        check_soc();
        auto m = std::make_unique<Memory>(bytes);
        *device = m->io.gpu();
        *out = m.release();
        return dlaSuccess;
    });
}
extern "C" void xdla_free(void *m) { delete static_cast<Memory *>(m); }
extern "C" int xdla_prepare_slots(void **out, dlaModule_t mod, const dlaExecConfig *cfg, void *in,
                                  void *output, dlaResetView *view, void *sibling, uint32_t input_slots) {
    return protect([&] {
        if (!input_slots || cfg->tiles % input_slots) return dlaErrorInvalidValue;
        auto *peer = static_cast<Run *>(sibling);
        if (peer && peer->queue.engine != cfg->core) return dlaErrorInvalidValue;
        if (peer && peer->engine->active.load()) return dlaErrorBusy;
        auto q = std::make_unique<Run>(mod,*cfg,*static_cast<Memory *>(in),*static_cast<Memory *>(output),peer,input_slots);
        *view = q->view;
        *out = q.release();
        return dlaSuccess;
    });
}
extern "C" void xdla_release(void *q) { delete static_cast<Run *>(q); }
extern "C" int xdla_add(void *q,dlaModule_t module,uint32_t *index) {
    return protect([&]{return static_cast<Run *>(q)->add(module,index);});
}
extern "C" int xdla_select(void *q,cudaStream_t s,const uint32_t *indices,uint32_t count,int wait) {
    return protect([&]{return static_cast<Run *>(q)->select(s,indices,count,wait != 0);});
}
extern "C" int xdla_record(void *q, cudaStream_t s, uint32_t ticket, unsigned flags) {
    return protect([&]{return static_cast<Run *>(q)->record(s,ticket,flags);});
}
extern "C" int xdla_submit(void *q,uint32_t start,uint32_t count) {
    return protect([&]{return static_cast<Run *>(q)->submit(start,count);});
}
extern "C" int xdla_wait(void *q,cudaStream_t s,uint32_t ticket,uint32_t prefix) {
    return protect([&]{return static_cast<Run *>(q)->wait(s,ticket,prefix);});
}
extern "C" int xdla_done(void *q,int block) {
    return protect([&]{return static_cast<Run *>(q)->done(block != 0);});
}
