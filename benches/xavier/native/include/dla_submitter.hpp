#pragma once
#include <cuda_runtime.h>

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

// One persistent submitter per second device, caller drives engine 0.
// Use the same primary CUDA context and distinct DLA handles. The cuDLA
// parallel case also requires separate tensors and CUDA streams.
// Never invoke a callback under the lock.
namespace xavier_dla {
class Submitter {
    std::mutex              m;
    std::condition_variable cv;
    bool                    stop = false;
    bool                    busy = false;
    std::function<void()>   task;
    std::exception_ptr      err;
    std::thread             t;

    void loop() {
        const auto init = cudaSetDevice(0);
        for (;;) {
            std::unique_lock<std::mutex> l(m);
            cv.wait(l, [&] { return stop || busy; });
            if (stop) {
                return;
            }
            auto work = std::move(task);
            l.unlock();
            std::exception_ptr fault;
            try {
                if (init != cudaSuccess) {
                    throw std::runtime_error("secondary CUDA context");
                }
                work();
            } catch (...) {
                fault = std::current_exception();
            }
            l.lock();
            err  = fault;
            busy = false;
            l.unlock();
            cv.notify_one();
        }
    }
  public:
    Submitter() : t([this] { loop(); }) {}

    ~Submitter() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        cv.notify_one();
        t.join();
    }

    template <class F> void run(F f) {
        {
            std::lock_guard<std::mutex> lock(m);
            if (busy) {
                throw std::logic_error("overlapping submission");
            }
            task = [&]() {
                f(1u);
            };
            busy = true;
        }
        cv.notify_one();
        std::exception_ptr first;
        try {
            f(0u);
        } catch (...) {
            first = std::current_exception();
        }
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return !busy; });
        if (first) {
            std::rethrow_exception(first);
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }
};
}  // namespace xavier_dla
