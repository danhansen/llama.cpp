// Exact wide-row top-k. Build standalone with nvcc -O3 -std=c++17 -arch=sm_72.
#include "../../ggml/src/ggml-cuda/sm72-topk.cuh"
#include "nsys_range.h"
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#else
static void nvtxRangePushA(const char *) {}
static void nvtxRangePop() {}
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(e));
    }
}

constexpr int capacity = 32;
constexpr int timed_rows = 16;
constexpr int max_cols = sm72_topk::limit;
struct study {
    float * src = nullptr;
    unsigned * peaks = nullptr;
    int * dst = nullptr;
    cudaEvent_t a, b;
    int checked = 0;
    int rows = 0;
    int cols = 0;
    std::vector<int> expected;

    study() {
        check(cudaMalloc(&src, size_t(capacity)*max_cols*sizeof(float)));
        check(cudaMalloc(&peaks, size_t(capacity)*(max_cols/64)*sizeof(unsigned)));
        check(cudaMalloc(&dst, (16*capacity+2)*sizeof(int)));
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
    }
    ~study() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaFree(src);
        cudaFree(peaks);
        cudaFree(dst);
    }

    void fill(int n, int width, int pattern, int k) {
        rows = n;
        cols = width;
        std::mt19937 rng(23*cols+rows+pattern);
        std::vector<uint32_t> data(size_t(n)*width);
        std::vector<int> ids(cols);
        expected.assign(16*capacity+2, -1);
        static const uint32_t specials[] = {
            0x80000000, 0, 1, 0x80000001, 0x7f800000, 0xff800000,
            0xffffffff, 0x7fc00042, 0xffc00011, 0x7fffffff, 0x7f800001,
        };
        for (int row = 0; row < rows; ++row) {
            uint32_t * bits = data.data()+size_t(row)*cols;
            for (int i = 0; i < cols; ++i) {
                switch (pattern) {
                    case 0: bits[i] = (rng() & 0x83ffffffu) | 0x3c000000u; break;
                    case 1: bits[i] = 0xffffffffu; break; // smallest ordered key, tied across groups
                    case 2: bits[i] = (i+row) % 2 ? 0x80000000u : 0u; break;
                    case 3: bits[i] = specials[rng() % (sizeof(specials)/sizeof(*specials))]; break;
                    case 4: bits[i] = i >= cols-k ? 0x40000000u : 0x3f800000u; break;
                    case 5: bits[i] = 0x40000000u - (i+row*1024) % 8192; break;
                    case 6: bits[i] = rng(); break;
                    case 7: bits[i] = i % 256 == row ? 0x7f800000u : 1u; break;
                    default: throw std::runtime_error("pattern");
                }
            }
            // Compare as sign/magnitude integers, independent of the device key pack.
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin()+k, ids.end(), [bits](int u, int v) {
                const unsigned x = bits[u], y = bits[v];
                if (x == y) {
                    return u < v;
                }
                if ((x ^ y) >> 31) {
                    return x < y;
                }
                return (x >> 31) ? x < y : x > y;
            });
            std::copy_n(ids.begin(), k, expected.begin()+1+row*k);
        }
        check(cudaMemcpy(src, data.data(), data.size()*sizeof(float), cudaMemcpyHostToDevice));
    }

    template<int K, int G, int T>
    void run(bool timed, bool profile) {
        const std::string name = "peaks_"+std::to_string(K)+"_"+std::to_string(G)+"_"+std::to_string(T);
        check(cudaMemset(dst, 0xff, expected.size()*sizeof(int)));
        const int repetitions = timed ? (profile ? 7 : 61) : 1;
        std::vector<float> us;
        if (profile) {
            nvtxRangePushA(name.c_str());
        }
        for (int i = timed && !profile ? -4 : 0; i < repetitions; ++i) {
            check(cudaEventRecord(a));
            sm72_topk::launch<K,G,T>(src, dst+1, peaks, cols, rows, nullptr);
            check(cudaGetLastError());
            check(cudaEventRecord(b));
            check(cudaEventSynchronize(b));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, a, b));
            if (i >= 0) {
                us.push_back(ms*1000);
            }
        }
        if (profile) {
            nvtxRangePop();
        }
        std::vector<int> got(expected.size());
        check(cudaMemcpy(got.data(), dst, got.size()*sizeof(int), cudaMemcpyDeviceToHost));
        if (got != expected) {
            const auto index = std::mismatch(got.begin(), got.end(), expected.begin()).first-got.begin();
            throw std::runtime_error(name+" mismatch at "+std::to_string(index)+": "+
                    std::to_string(got[index])+" expected "+std::to_string(expected[index]));
        }
        ++checked;
        if (timed) {
            std::sort(us.begin(), us.end());
            printf("%s,%d,%d,%d,%d,%d,%d,%.4f,%.4f\n",name.c_str(),K,G,T,rows,cols,repetitions,
                   us[us.size()/2], us[us.size()*9/10]);
        }
    }

    template<int K>
    void variants(bool timed, bool profile) {
        run<K, 64, 512>(timed, profile);
        run<K,128, 256>(timed, profile);
        run<K,128, 512>(timed, profile);
        run<K,128,1024>(timed, profile);
        run<K,256, 256>(timed, profile);
        run<K,256, 512>(timed, profile);
        run<K,256,1024>(timed, profile);
    }

    template<int K>
    void test(bool profile) {
        if (!profile) {
            for (int cols : {256*(K-1)+1, 8191, 131073, 202048, max_cols}) {
                for (int pattern = 0; pattern < 8; ++pattern) {
                    fill(1+pattern*2, cols, pattern, K);
                    variants<K>(false, false);
                }
            }
            // Production dispatch boundaries. Put every winner in the
            // final group at the lower bound, then tie across many groups
            // at the largest supported batch and row width.
            fill(2, 32768, 4, K);
            variants<K>(false, false);
            fill(capacity, max_cols, 7, K);
            variants<K>(false, false);
        }
        fill(timed_rows, 202048, 0, K);
        variants<K>(true, profile);
    }
};
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 2 || (std::string(argv[1]) != "time" && std::string(argv[1]) != "profile")) {
            throw std::runtime_error("time or profile");
        }
        const bool profile = std::string(argv[1]) == "profile";
        cudaDeviceProp dev{};
        check(cudaGetDeviceProperties(&dev, 0));
        if (dev.major != 7 || dev.minor != 2) {
            throw std::runtime_error("expected an SM72 GPU");
        }
        study s;
        puts("case,k,group,threads,rows,cols,repetitions,median_us,p90_us");
        if (profile) {
            check(cudaProfilerStart());
        }
        s.test<8>(profile);
        s.test<16>(profile);
        if (profile) {
            check(cudaProfilerStop());
        }
        fprintf(stderr, "verified=%d\n", s.checked);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
