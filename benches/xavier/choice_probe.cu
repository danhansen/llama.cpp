// Standalone target-to-draft benchmark. Synthetic inputs at the observed
// vocab and feature widths. No model or linked backend is required.
#include "../../ggml/src/ggml-cuda/sm72-choice.cuh"
#include "nsys_range.h"
#include "sampling-unique.h"
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#else
static void nvtxRangePushA(const char *) {}
static void nvtxRangePop() {}
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace sm72_choice;
using clock_type = std::chrono::steady_clock;
constexpr int vocab = 202048;
constexpr int features = 5 * 6656;
constexpr int capacity = 128;
constexpr transform cap = { 0.196116135f, 1.0f / 20, 20 };

static void require(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

#define CUDA_TRY(call) do { const auto status = (call); require(status == cudaSuccess, cudaGetErrorString(status)); } while (0)

template<class T, bool Pinned = false>
struct array {
    T * ptr;
    explicit array(size_t n) {
        if (Pinned) {
            CUDA_TRY(cudaMallocHost(&ptr, n*sizeof(T)));
        } else {
            CUDA_TRY(cudaMalloc(&ptr, n*sizeof(T)));
        }
    }
    array(const array &) = delete;
    array & operator=(const array &) = delete;
    ~array() {
        if (Pinned) {
            cudaFreeHost(ptr);
        } else {
            cudaFree(ptr);
        }
    }
};

__global__ void separate_scale(const float * input, float * temp, int count, float k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        temp[i] = __fmaf_rn(k, input[i], 0.0f);
    }
}

__global__ void separate_cap(float * temp, int count, float inv, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        temp[i] = tanhf(inv * temp[i]) * scale;
    }
}

__global__ void separate_gather(const int2 * choices, const float * src, float * dst, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width && choices[0].x >= 0) {
        const int pos = blockIdx.y;
        dst[pos * width + i] = src[max(0, choices[pos].x) * width + i];
    }
}

using decisions = std::array<int2, max_rows>;

static int reference(const float * x, int cols) {
    int choice = -1;
    float best = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < cols; ++j) {
        if (!std::isfinite(x[j])) {
            return -1;
        }
        if (x[j] > best) {
            best = x[j];
            choice = j;
        } else if (x[j] == best) {
            choice = -1;
        }
    }
    return std::isnormal(best) ? choice : -1;
}

static decisions host_path(const tree & plan, const float * scores, int cols, bool oracle) {
    decisions path;
    path.fill(make_int2(-1, -1));
    int row = 0;
    for (int i = 0; row >= 0; ++i) {
        const float * x = scores + row * cols;
        int token = oracle ? reference(x, cols) : common_greedy::unique_max(x, cols);
        if (token < 0) {
            path.fill(make_int2(-1, -1));
            break;
        }
        path[i] = make_int2(row, token);
        int next = -1;
        for (int r = row + 1; r < plan.rows; ++r) {
            if (plan.parent[r] == row && plan.token[r] == token) {
                next = r;
                break;
            }
        }
        row = next;
    }
    return path;
}

enum class variant {
    host, separate, split, cooperative, raw, raw_grid
};

static const char * label(variant v) {
    switch (v) {
        case variant::host:        return "host";
        case variant::raw:         return "raw";
        case variant::raw_grid:    return "raw_grid";
        case variant::separate:    return "separate";
        case variant::split:       return "split";
        case variant::cooperative: return "cooperative";
    }
    throw std::runtime_error("variant");
}

struct study {
    cudaStream_t stream;
    cudaDeviceProp dev{};
    array<float> x{max_rows*vocab}, scores{max_rows*vocab}, src{max_rows*features}, dst{max_rows*features};
    array<pick> summaries{max_rows*capacity};
    array<int2> path{max_rows};
    array<float, true> host_scores{max_rows*vocab};
    array<int2, true> answer{max_rows};
    std::vector<float> inputs, state;
    int checked = 0;

    study() {
        CUDA_TRY(cudaGetDeviceProperties(&dev, 0));
        require(dev.major == 7 && dev.minor == 2, "expected a Xavier");
        CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~study() {
        cudaStreamDestroy(stream);
    }

    void complete() {
        CUDA_TRY(cudaStreamSynchronize(stream));
    }

    void transform_separately(int n) {
        separate_scale<<<(n+255)/256, 256, 0, stream>>>(x.ptr, scores.ptr, n, cap.multiplier);
        separate_cap<<<(n+255)/256, 256, 0, stream>>>(scores.ptr, n, cap.inverse_cap, cap.cap);
    }

    template<int Threads, mapping Order>
    int occupancy(bool raw) const {
        int blocks = 0;
        CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, raw ? choice_cooperative<false, Threads, Order> : choice_cooperative<true, Threads>,
                Threads, 0));
        return blocks * dev.multiProcessorCount;
    }

    // A branching input alternates a winning edge and a losing sibling.
    tree make_plan(int rows, int cols, int length) {
        tree plan{};
        plan.rows = rows;
        plan.parent[0] = -1;
        for (int i = 1; i < rows; ++i) {
            plan.parent[i] = length == rows ? i-1 : ((i-1) & ~1);
            plan.token[i] = cols - i;
        }
        return plan;
    }

    void fill(const tree & plan, int cols, int width, int length, int test) {
        const int n = plan.rows * cols;
        const int count = plan.rows * width;
        inputs.resize(n);
        state.resize(count);
        for (int i = 0; i < n; ++i) {
            inputs[i] = -float(2 + (unsigned(i)*17u + unsigned(test)) % 509);
        }
        for (int i = 0; i < count; ++i) {
            state[i] = float(1 + i + count * (test % 3));
        }
        const int inc = length == plan.rows ? 1 : 2;
        require((length-1)*inc < plan.rows, "path length");
        for (int i = 0; i < length; ++i) {
            const int token = i+1 < length ? plan.token[(i+1)*inc] : (test+1) % (cols-plan.rows);
            inputs[i*inc*cols+token] = test == 2 ? -1.f : float(8 + i);
        }
        switch (test) {
            case 3: inputs[7] = inputs[cols-1] = 15; break; // tie across block boundaries
            case 4: inputs[0] = std::numeric_limits<float>::quiet_NaN(); break;
            case 5: inputs[3] = -0.f; inputs[4] = 0.f; inputs[6] = -1.f;
                    if (length > 1) inputs[plan.token[inc]] = -1.f;
                    break;
            case 6: inputs[10] = 4096.f; inputs[11] = 8192.f; break; // tie after saturation
            case 7: inputs[2] = 320.f; break; // first mismatch
            case 8: inputs[(length-1)*inc*cols] = std::numeric_limits<float>::quiet_NaN(); break;
            case 10: inputs[0] = -std::numeric_limits<float>::infinity(); break;
            case 11: inputs[0] =  std::numeric_limits<float>::infinity(); break;
            case 12: inputs[0] = std::numeric_limits<float>::denorm_min();
                     inputs[13] = -1.f;
                     if (length > 1) inputs[plan.token[inc]] = -1.f;
                     break;
            case 9: if (inc == 2 && plan.rows > 1) inputs[cols] = std::numeric_limits<float>::quiet_NaN(); break;
        }
        CUDA_TRY(cudaMemcpyAsync(x.ptr, inputs.data(), n*4, cudaMemcpyHostToDevice, stream));
        if (width) {
            CUDA_TRY(cudaMemcpyAsync(src.ptr, state.data(), count*4, cudaMemcpyHostToDevice, stream));
            CUDA_TRY(cudaMemsetAsync(dst.ptr, 0x59, count*4, stream));
        }
        CUDA_TRY(cudaMemsetAsync(path.ptr, 0x61, max_rows*sizeof(int2), stream));
    }

    void compare(const tree & plan, int cols, int width, bool inplace, bool raw = false) {
        // Re-evaluate the unfused cap for an independent host oracle.
        if (!raw) {
            transform_separately(plan.rows*cols);
        }
        CUDA_TRY(cudaMemcpyAsync(host_scores.ptr, raw ? x.ptr : scores.ptr, plan.rows*cols*4, cudaMemcpyDeviceToHost, stream));
        std::vector<float> observed(state.size());
        if (width) {
            CUDA_TRY(cudaMemcpyAsync(observed.data(), inplace ? src.ptr : dst.ptr, observed.size()*4,
                                      cudaMemcpyDeviceToHost, stream));
        }
        if (!raw) {
            // Exercise the actual fallback after every verification. The
            // timed interval and NVTX range have both ended. A subsequent
            // trial always starts with a fresh input.
            const int n = plan.rows * cols;
            choice_materialize<<<(n+255)/256, 256, 0, stream>>>(x.ptr, n, cap);
            CUDA_TRY(cudaMemcpyAsync(inputs.data(), x.ptr, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
            complete();
            require(std::memcmp(inputs.data(), host_scores.ptr, n*sizeof(float)) == 0, "restored scores");
        } else {
            complete();
        }
        const auto ref = host_path(plan, host_scores.ptr, cols, true);
        require(std::memcmp(ref.data(), answer.ptr, plan.rows*sizeof(int2)) == 0, "token or source row");
        for (int i = 0; i < plan.rows && width; ++i) {
            const int row = std::max(0, ref[i].x);
            const bool valid = ref[0].x >= 0;
            const float * want = state.data() + width*(valid ? row : i);
            const float * got  = observed.data() + width*i;
            if (valid || inplace) {
                require(std::memcmp(got, want, width*4) == 0, "feature mismatch");
            } else {
                const auto * b = reinterpret_cast<const unsigned char *>(got);
                require(std::all_of(b, b+width*4, [](unsigned char v) { return v == 0x59; }), "fallback wrote state");
            }
        }
        ++checked;
    }

    template<int Threads, mapping Order>
    void run(variant v, tree plan, int cols, int width, int groups, bool inplace) {
        const dim3 grid(groups, plan.rows);
        const int n = cols * plan.rows;
        float * output = inplace ? src.ptr : dst.ptr;
        if (v == variant::host || v == variant::separate) {
            transform_separately(n);
        }
        if (v == variant::host) {
            CUDA_TRY(cudaMemcpyAsync(host_scores.ptr, scores.ptr, n*4, cudaMemcpyDeviceToHost, stream));
            return; // host_path and gather run outside the captured graph
        }
        if (v == variant::separate) {
            choice_scan<false, Threads><<<grid, Threads, 0, stream>>>(scores.ptr, cols, cap, summaries.ptr);
            choice_finish<32><<<1, 32, 0, stream>>>(summaries.ptr, groups, plan, path.ptr, nullptr, nullptr, 0);
            if (width) {
                separate_gather<<<dim3((width+255)/256, plan.rows), 256, 0, stream>>>(path.ptr, src.ptr, dst.ptr, width);
            }
        } else if (v == variant::split || v == variant::raw) {
            if (v == variant::raw) {
                choice_scan<false, Threads, Order><<<grid, Threads, 0, stream>>>(x.ptr, cols, cap, summaries.ptr);
            } else {
                choice_scan<true, Threads><<<grid, Threads, 0, stream>>>(x.ptr, cols, cap, summaries.ptr);
            }
            const int blocks = width ? (width+127)/128 : 1;
            choice_finish<128, Order><<<blocks, 128, 0, stream>>>(summaries.ptr, groups, plan, path.ptr, src.ptr, output, width);
        } else {
            transform op = cap;
            void * args[] = { &x.ptr, &cols, &op, &summaries.ptr, &plan, &path.ptr, &src.ptr, &output, &width };
            auto kernel = v == variant::raw_grid ? choice_cooperative<false, Threads, Order> :
                                                   choice_cooperative<true, Threads>;
            CUDA_TRY(cudaLaunchCooperativeKernel((void *) kernel, grid, dim3(Threads), args, 0, stream));
        }
        CUDA_TRY(cudaMemcpyAsync(answer.ptr, path.ptr, plan.rows*sizeof(int2), cudaMemcpyDeviceToHost, stream));
    }

    void accept_host(const tree & plan, int cols, int width) {
        const auto decisions = host_path(plan, host_scores.ptr, cols, false);
        std::memcpy(answer.ptr, decisions.data(), plan.rows*sizeof(int2));
        if (width) {
            CUDA_TRY(cudaMemcpyAsync(path.ptr, answer.ptr, plan.rows*sizeof(int2), cudaMemcpyHostToDevice, stream));
            separate_gather<<<dim3((width+255)/256, plan.rows), 256, 0, stream>>>(path.ptr, src.ptr, dst.ptr, width);
            complete();
        }
    }

    template<int Threads, mapping Order = mapping::rows>
    void measure(variant v, int rows, int cols, int width, int length, bool profile, bool test_only = false,
                 bool inplace = false, int group_limit = 0) {
        const bool raw = v == variant::raw || v == variant::raw_grid;
        const bool grid = v == variant::cooperative || v == variant::raw_grid;
        const int resident = occupancy<Threads, Order>(raw);
        if (grid && (!dev.cooperativeLaunch || rows > resident)) {
            fprintf(stderr, "skip cooperative launch rows=%d resident=%d\n", rows, resident);
            return;
        }
        const int groups = grid ? std::min(capacity, resident/rows) :
                group_limit ? group_limit : std::min(capacity, 512/rows);
        require(groups > 0 && groups <= capacity, "groups");
        tree plan = make_plan(rows, cols, length);
        // Keep one terminal edge in the out-of-place tree. In-place
        // branches and full chains must reach their last requested row
        // so test 8 really checks that a late miss preserves *all* rows.
        if (test_only && !inplace && length > 1 && length < rows) {
            plan.parent[rows-1] = -1;
        }
        complete();
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_TRY(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        run<Threads, Order>(v, plan, cols, width, groups, inplace);
        CUDA_TRY(cudaStreamEndCapture(stream, &graph));
        CUDA_TRY(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        auto replay = [&] {
            CUDA_TRY(cudaGraphLaunch(exec, stream));
            complete();
            if (v == variant::host) {
                accept_host(plan, cols, width);
            }
        };
        if (!profile) {
            for (int test = test_only ? 0 : 1; test < (test_only ? 13 : 3); ++test) {
                fill(plan, cols, width, length, test);
                replay();
                compare(plan, cols, width, inplace, raw);
            }
        }
        if (!test_only) {
            fill(plan, cols, width, length, 0);
            if (inplace && width) {
                CUDA_TRY(cudaMemcpyAsync(dst.ptr, src.ptr, state.size()*4, cudaMemcpyDeviceToDevice, stream));
            }
            complete();
            auto restore = [&] {
                if (inplace && width) {
                    CUDA_TRY(cudaMemcpyAsync(src.ptr, dst.ptr, state.size()*4, cudaMemcpyDeviceToDevice, stream));
                    complete();
                }
            };
            for (int i = 0; i < 3; ++i) {
                restore();
                replay();
            }
            std::string method = label(v);
            if (raw) {
                method += Order == mapping::rows ? "_rows" : Order == mapping::striped ? "_striped" : "_paired";
            }
            const std::string name = method + (raw ? "_"+std::to_string(width) : "") + "_" + std::to_string(rows) + "_" +
                    std::to_string(length) + "_" + std::to_string(Threads) + "_" + std::to_string(groups);
            std::vector<double> elapsed;
            if (profile && !raw) {
                nvtxRangePushA(name.c_str());
            }
            for (int i = 0; i < (profile ? 7 : 35); ++i) {
                // Restore the original feature rows outside both the wall
                // timing and the per-replay profiling range.
                restore();
                if (profile && raw) nvtxRangePushA(name.c_str());
                const auto a = clock_type::now();
                replay();
                const auto b = clock_type::now();
                if (profile && raw) nvtxRangePop();
                elapsed.push_back(std::chrono::duration<double, std::micro>(b-a).count());
            }
            if (profile && !raw) {
                nvtxRangePop();
            }
            compare(plan, cols, width, inplace, raw);
            std::sort(elapsed.begin(), elapsed.end());
            printf("%s,%d,%d,%d,%d,%d,%d,%d,%zu,%.4f,%.4f\n", method.c_str(), rows, cols, width, length,
                    Threads, groups, resident, elapsed.size(), elapsed[elapsed.size()/2], elapsed[elapsed.size()*9/10]);
        }
        CUDA_TRY(cudaGraphExecDestroy(exec));
        CUDA_TRY(cudaGraphDestroy(graph));
    }

    template<mapping Order>
    void routes(int rows, bool profile, bool checks) {
        const int length = (rows+1)/2;
        if (checks) {
            for (variant v : {variant::raw, variant::raw_grid}) {
                measure<128, Order>(v, rows, 12309, 519, length, false, true, true);
                measure<128, Order>(v, rows, 12308, 0, rows, false, true, true);
            }
            return;
        }
        for (int width : {0, features}) {
            for (int groups : {8, 32, 128}) {
                measure<128, Order>(variant::raw, rows, vocab, width, length, profile, false, true, groups);
            }
            measure<256, Order>(variant::raw_grid, rows, vocab, width, length, profile, false, true);
        }
    }

    void raw_study(bool profile) {
        puts("method,rows,cols,width,length,threads,groups,resident,replays,median_us,p90_us");
        if (profile) CUDA_TRY(cudaProfilerStart());
        for (int rows : {1,3,8,16,31,32}) {
            if (!profile) {
                routes<mapping::rows>(rows, false, true);
                routes<mapping::striped>(rows, false, true);
                routes<mapping::paired>(rows, false, true);
            }
            routes<mapping::rows>(rows, profile, false);
            routes<mapping::striped>(rows, profile, false);
            routes<mapping::paired>(rows, profile, false);
        }
        if (profile) CUDA_TRY(cudaProfilerStop());
        fprintf(stderr, "verified=%d cooperative=%d\n", checked, int(dev.cooperativeLaunch));
    }

    void execute(bool profile) {
        if (!profile) {
            for (variant v : { variant::host, variant::separate, variant::split, variant::cooperative, variant::raw }) {
                for (int rows : {1, 3, 8, 16, 31, 32}) {
                    const int cols = 12307 + rows % 4;
                    measure<128>(v, rows, cols, 519, (rows+1)/2, false, true);
                    const bool inplace = v == variant::split || v == variant::cooperative || v == variant::raw;
                    measure<128>(v, rows, cols+1, 517, rows, false, true, inplace);
                    if (inplace) {
                        // Unlike a linear chain, a branching hit compacts rows
                        // over siblings and pads unused destination rows.
                        measure<128>(v, rows, cols, 519, (rows+1)/2, false, true, true);
                    }
                }
            }
        }
        puts("method,rows,cols,width,length,threads,groups,resident,replays,median_us,p90_us");
        if (profile) {
            CUDA_TRY(cudaProfilerStart());
        }
        for (int length : {0, 1, 4, 8, 16}) {
            const int rows = length ? 16 : 1;
            const int width = length ? features : 0;
            const int span = std::max(1, length);
            for (variant v : {variant::host, variant::separate, variant::split, variant::cooperative}) {
                measure<128>(v, rows, vocab, width, span, profile);
                if (v == variant::split || v == variant::cooperative) {
                    measure<256>(v, rows, vocab, width, span, profile);
                }
                if (v == variant::split) {
                    measure<128>(v, rows, vocab, width, span, profile, false, false, rows == 1 ? 64 : 8);
                }
            }
        }
        if (profile) {
            CUDA_TRY(cudaProfilerStop());
        }
        fprintf(stderr, "verified=%d cooperative=%d\n", checked, int(dev.cooperativeLaunch));
    }
};
} // namespace

int main(int argc, char ** argv) {
    try {
        require((argc == 2 || (argc == 3 && std::string(argv[2]) == "--raw")) &&
                (std::string(argv[1]) == "time" || std::string(argv[1]) == "profile"), "time or profile [--raw]");
        const bool profile = std::string(argv[1]) == "profile";
        if (argc == 3) {
            study{}.raw_study(profile);
        } else {
            study{}.execute(profile);
        }
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "choice benchmark error: %s\n", e.what());
        return 1;
    }
}
