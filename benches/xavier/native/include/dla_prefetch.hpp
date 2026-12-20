// Optional C++17 host-side staging for the C module API. This header
// performs no CUDA or driver calls. The consumer owns device registration.
#pragma once
#include "dla_module.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace tegra_dla {
struct ModuleFile {
    std::string path;
    std::optional<std::array<uint8_t, 32>> expected = std::nullopt;
};

struct Unload {
    void operator()(dlaModule_t m) const noexcept { (void) dlaModuleUnload(m); }
};
using Module = std::unique_ptr<dlaModule, Unload>;

// Read only trusted, immutable regular files. The mapping can be dropped
// immediately because the parser owns a copy of every submitted image.
inline Module load(const ModuleFile &file) {
    struct Descriptor {
        int fd;
        ~Descriptor() { if (fd >= 0) close(fd); }
    } f{open(file.path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    if (f.fd < 0) throw std::system_error(errno, std::generic_category(), file.path);
    struct stat st{};
    if (fstat(f.fd, &st)) throw std::system_error(errno, std::generic_category(), file.path);
    if (!S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > (128 << 20)) {
        throw std::runtime_error(file.path + " has invalid module extent");
    }
    const auto bytes = size_t(st.st_size);
    auto *mapping = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, f.fd, 0);
    if (mapping == MAP_FAILED) throw std::system_error(errno, std::generic_category(), file.path);
    (void) madvise(mapping, bytes, MADV_SEQUENTIAL);
    dlaModule_t raw = nullptr;
    auto rc = dlaModuleLoadData(&raw, mapping, bytes, file.expected ? file.expected->data() : nullptr);
    munmap(mapping, bytes);
    Module result(raw);
    if (rc != dlaSuccess) throw std::runtime_error(file.path + " " + dlaGetErrorString(rc));
    return result;
}

// One host consumer takes modules in file order. Jobs may complete in
// any order. The window counts both the running and the ready modules.
// A worker failure aborts the queue. Destruction joins the workers and
// unloads every image that has not been taken by the caller.
class ModuleQueue {
    const std::vector<ModuleFile> files;
    std::vector<Module> ready;
    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable cv;
    std::exception_ptr fault;
    bool stop = false;
    size_t head = 0, next = 0;
    const size_t window;

    void produce() {
        try {
            for (;;) {
                size_t i;
                {
                    std::unique_lock<std::mutex> l(lock);
                    cv.wait(l, [&] { return stop || next == files.size() || next - head < window; });
                    if (stop || next == files.size()) return;
                    i = next++;
                }
                auto m = load(files[i]);
                {
                    std::lock_guard<std::mutex> l(lock);
                    ready[i] = std::move(m);
                }
                cv.notify_all();
            }
        } catch (...) {
            std::lock_guard<std::mutex> l(lock);
            if (!fault) fault = std::current_exception();
            stop = true;
            cv.notify_all();
        }
    }

    void join() {
        {
            std::lock_guard<std::mutex> l(lock);
            stop = true;
        }
        cv.notify_all();
        for (auto &t : workers) t.join();
    }

public:
    // Set readers to zero for a synchronous control. A typical initial
    // window is two files per reader. Size it for the largest images.
    ModuleQueue(std::vector<ModuleFile> list, unsigned readers, size_t ahead)
            : files(std::move(list)), ready(files.size()), window(std::min(files.size(), ahead)) {
        if (readers && !ahead) throw std::invalid_argument("empty staging window");
        try {
            for (size_t i = 0; i < std::min<size_t>(readers, window); ++i) {
                workers.emplace_back([this] { produce(); });
            }
        } catch (...) {
            join();
            throw;
        }
    }
    ModuleQueue(const ModuleQueue &) = delete;
    ModuleQueue &operator=(const ModuleQueue &) = delete;
    ~ModuleQueue() { join(); }

    Module take() {
        std::unique_lock<std::mutex> l(lock);
        if (head == files.size()) throw std::out_of_range("no more modules");
        if (workers.empty()) {
            auto m = load(files[head]);
            ++head;
            return m;
        }
        cv.wait(l, [&] { return fault || ready[head]; });
        if (fault) std::rethrow_exception(fault);
        auto result = std::move(ready[head++]);
        l.unlock();
        cv.notify_all();
        return result;
    }
};
} // namespace tegra_dla
