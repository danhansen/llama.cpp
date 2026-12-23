// A small Xavier Linux UAPI client. Compile against the running driver's
// include/uapi headers. No CUDA or DLA runtime library is required here.
#pragma once

#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/nvmap.h>
#include <linux/nvdev_fence.h>
#include <linux/nvhost_nvdla_ioctl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cerrno>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>
#include <memory>
#include <fstream>
#include <algorithm>
#include <utility>
#include <atomic>

namespace xdla {

inline void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
inline int checked(int result, const char *name) {
    int err = errno;
    if (result < 0) throw std::runtime_error(std::string(name) + ": " + std::strerror(err));
    return result;
}
inline void close_check(int result, const char *name) noexcept {
    if (result < 0) std::fprintf(stderr, "teardown %s: %s\n", name, std::strerror(errno));
}
struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };
inline void check_soc() {
    std::ifstream file("/proc/device-tree/compatible", std::ios::binary);
    std::string token;
    while (std::getline(file, token, '\0')) {
        if (token == "nvidia,tegra194") return;
    }
    throw Unsupported("Tegra194 is required");
}

struct Unique {
    Unique() = default;
    Unique(const Unique &) = delete;
    Unique &operator=(const Unique &) = delete;
};
struct Fd : Unique {
    int n;
    Fd() : n(-1) {}
    explicit Fd(const char *path) : n(checked(open(path, O_RDWR | O_CLOEXEC), path)) {}
    ~Fd() { if (n >= 0) close_check(close(n), "close"); }
};

// The integer handle is local to this NvMap client. Export an independent
// DMA-BUF descriptor before importing it into a DLA queue.
class Buffer : Unique {
    int client;
    size_t bytes;
    void *mapping = MAP_FAILED;
    uint32_t handle = 0;
    Fd shared;
    void reset() noexcept {
        if (mapping != MAP_FAILED) close_check(munmap(mapping, bytes), "unmap");
        if (handle) close_check(ioctl(client, NVMAP_IOC_FREE, static_cast<unsigned long>(handle)), "free");
        handle = 0;
        mapping = MAP_FAILED;
    }
public:
    static constexpr uint32_t system_memory = 1u << 30;
    static constexpr uint32_t cv_memory = 1u << 25;
    static constexpr uint32_t write_combine = 1u;
    explicit Buffer(int nvmap, size_t length, bool scratch = false) : client(nvmap) {
        long page = sysconf(_SC_PAGESIZE);
        require(page == 65536 || page == 4096, "unknown page size");
        require(length > 0 && length <= (scratch ? (2U << 20) : (128U << 20)), "buffer extent");
        bytes = (length + page - 1) & ~(size_t(page)-1);
        nvmap_create_handle make{};
        make.size = uint32_t(bytes);
        checked(ioctl(client, NVMAP_IOC_CREATE, &make), "create");
        handle = make.handle;
        try {
            require(handle != 0, "null handle");
            nvmap_alloc_handle alloc{};
            alloc.handle = handle;
            alloc.heap_mask = scratch ? cv_memory : system_memory;
            alloc.align = uint32_t(page);
            alloc.numa_nid = -1;
            // High bits identify DLA allocations in the NvMap diagnostics.
            alloc.flags = (0x1600u << 16) | write_combine;
            checked(ioctl(client, NVMAP_IOC_ALLOC, &alloc), "allocate");
            nvmap_create_handle export_fd{};
            export_fd.handle = handle;
            checked(ioctl(client, NVMAP_IOC_GET_FD, &export_fd), "get DMA-BUF");
            shared.n = checked(export_fd.fd, "DMA-BUF");
            if (!scratch) {
                mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, shared.n, 0);
                if (mapping == MAP_FAILED) checked(-1, "map");
            }
        } catch (...) {
            reset();
            throw;
        }
    }
    ~Buffer() { reset(); }
    uint32_t fd() const { return uint32_t(shared.n); }
    void access(uint64_t flags) const {
        require(mapping != MAP_FAILED, "SRAM is device-only");
        dma_buf_sync s{};
        s.flags = flags;
        int ret;
        do { ret = ioctl(shared.n, DMA_BUF_IOCTL_SYNC, &s); }
        while (ret < 0 && (errno == EINTR || errno == EAGAIN));
        checked(ret, "DMA-BUF CPU access");
    }
    bool equals(const void *src, size_t n) const {
        require(n <= bytes, "read extent");
        access(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        const bool same = std::memcmp(mapping, src, n) == 0;
        access(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        return same;
    }
    void store(const void *src, size_t n, size_t offset = 0) {
        require(offset <= bytes && n <= bytes-offset, "write extent");
        access(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        std::memcpy(static_cast<uint8_t *>(mapping)+offset, src, n);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        access(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    }
};
class Queue : Unique {
    Fd dev;
public:
    const unsigned engine;
    explicit Queue(unsigned core)
        : dev(core == 0 ? "/dev/nvhost-ctrl-nvdla0" : "/dev/nvhost-ctrl-nvdla1"), engine(core) {
        require(core < 2, "engine number");
        nvdla_get_fw_ver_args fw{};
        checked(ioctl(dev.n, NVDLA_IOCTL_GET_FIRMWARE_VERSION, &fw), "firmware version");
        if (fw.version != 0x010200) throw Unsupported("expected Xavier DLA firmware 1.2.0");
        checked(ioctl(dev.n, NVDLA_IOCTL_ALLOC_QUEUE, 0UL), "allocate DLA queue");
    }
    int fd() const { return dev.n; }
    ~Queue() { close_check(ioctl(dev.n, NVDLA_IOCTL_RELEASE_QUEUE, 0UL), "release DLA queue"); }
};
class Pin : Unique {
    int queue;
    nvdla_mem_share_handle info{};
    nvdla_pin_unpin_args args{};
public:
    template<class Storage>
    Pin(const Queue &q, const Storage &b, bool read_only = false) : queue(q.fd()) {
        info.share_id = b.fd();
        info.import_id = b.fd();
        require(info.share_id > 0, "zero descriptor");
        info.access_flags = read_only ? NVDLA_MEM_ACCESS_READ : NVDLA_MEM_ACCESS_READ_WRITE;
        args.buffers = uintptr_t(&info);
        args.num_buffers = 1;
        checked(ioctl(queue, NVDLA_IOCTL_PIN, &args), "pin");
    }
    ~Pin() { close_check(ioctl(queue, NVDLA_IOCTL_UNPIN, &args), "unpin"); }
    uint32_t id() const { return info.share_id; }
};
} // namespace xdla
