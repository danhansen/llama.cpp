// Compare draft proposal on the CPU and GPU, including the host wait.
// No model or linked ggml backend required.
#include "../../ggml/src/ggml-cuda/sm72-proposal.cuh"
#include "../../tools/server/dflash-tree.h"
#include "nsys_range.h"
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#else
static void nvtxRangePushA(const char *) {}
static void nvtxRangePop() {}
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>

namespace {
using namespace sm72_proposal;
using clock_type = std::chrono::steady_clock;
constexpr int slots = 16;
constexpr int stride = 6656;
constexpr int vocab = 202048;
constexpr int anchor = 101;
constexpr int tests = 192;
constexpr int n = stride * slots;

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}
#define CUDA_TRY(expr) do { const auto status = (expr); require(status == cudaSuccess, cudaGetErrorString(status)); } while (0)

template<int K>
struct study {
    cudaStream_t stream;
    float * input = nullptr;
    float * fetched = nullptr;
    summary * sums = nullptr;
    transition * choices = nullptr;
    normalizer * norms = nullptr;
    row * output = nullptr;
    row * result = nullptr;
    std::vector<float> lattice = std::vector<float>(n);
    std::mt19937 rng{17};
    static constexpr int used = K*(K+1);
    int checked = 0;
    int rows = 0;
    int limit = 0;
    double temperature = 1.0;
    double bias = 0.0;

    study() {
        CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_TRY(cudaMalloc(&input, n*sizeof(float)));
        CUDA_TRY(cudaMalloc(&choices, slots*K*K*sizeof(transition)));
        CUDA_TRY(cudaMalloc(&norms, slots*K*sizeof(normalizer)));
        CUDA_TRY(cudaMalloc(&sums, slots*K*sizeof(summary)));
        CUDA_TRY(cudaMalloc(&output, slots*sizeof(row)));
        CUDA_TRY(cudaMallocHost(&fetched, n*sizeof(float)));
        CUDA_TRY(cudaMallocHost(&result, slots*sizeof(row)));
    }
    ~study() {
        cudaFreeHost(result);
        cudaFreeHost(fetched);
        cudaFree(sums);
        cudaFree(choices);
        cudaFree(norms);
        cudaFree(output);
        cudaFree(input);
        cudaStreamDestroy(stream);
    }

    void fill(int test) {
        std::fill(lattice.begin(), lattice.end(), std::numeric_limits<float>::quiet_NaN());
        for (int i = 1; i < rows; ++i) {
            float * ids = lattice.data()+i*stride;
            for (int j = 0; j < K; ++j) {
                ids[j] = (i*K+j)*547%vocab;
                for (int p = 0; p < K; ++p) {
                    const int code = int(rng()%4096)-2048;
                    float score = code/512.f;
                    switch (test % 8) {
                        case 1: score = 0; break;
                        case 2: score = j==p ? 20.0f : -20.0f; break;
                        case 3: score = float(code%3); break;
                        case 4: score = (j+p)%5 ? 3.0f : std::nextafter(3.0f, 4.0f); break;
                        case 5: score = float((j+p)%3) + code/1048576.f; break;
                        case 6: score = j==K-1 ? 5.0f : code/64.f; break;
                    }
                    ids[(p+1)*K+j] = score;
                }
            }
        }
        switch (test) {
            case -1: lattice[stride+K+2] = std::numeric_limits<float>::quiet_NaN(); break;
            case -2: lattice[stride+2] = 4.5f; break;
            case -3: lattice[stride+K+1] = -std::numeric_limits<float>::infinity(); break;
            case -4: lattice[stride+3] = vocab; break;
            case -5: lattice[stride] = -1; break;
            case -6: lattice[(rows-1)*stride] = std::numeric_limits<float>::infinity(); break;
        }
        CUDA_TRY(cudaMemcpyAsync(input, lattice.data(), rows*stride*sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_TRY(cudaStreamSynchronize(stream));
    }

    void oracle(const float * data, int cols, row * dest) {
        const auto tree = xavier_tree::propose(data, cols, K, rows, rows, anchor, vocab, limit, temperature, bias);
        require(int(tree.rows.size())==rows, "missing nodes");
        int pred = 0;
        for (int i = 0; i < rows; ++i) {
            const auto & r = tree.rows[i];
            int linear = anchor;
            if (i) {
                const float * ids = data+i*cols;
                const float * s = ids+(pred+1)*K;
                pred = int(std::max_element(s, s+K)-s);
                linear = int(ids[pred]);
            }
            dest[i] = {r.id, r.parent, r.depth, r.candidate, r.rank, int(r.mask), linear};
        }
    }

    void run(int method) {
        if (method >= 2) {
            if (method == 2) {
                proposal_select<K, slots><<<1, slots*K, 0, stream>>>(input, stride, rows, anchor, vocab, limit, temperature, bias, output);
            } else if (method == 3) {
                proposal_prepare<K><<<((rows-1)*K*K+127)/128,128,0,stream>>>(input, stride, rows, vocab, temperature,
                                                                             choices, norms);
                CUDA_TRY(cudaGetLastError());
                proposal_walk<K><<<1,32,0,stream>>>(choices, norms, rows, anchor, limit, bias, output);
            } else {
                proposal_terms<K><<<((rows-1)*K*K+127)/128,128,0,stream>>>(input, stride, rows, vocab, temperature, sums);
                CUDA_TRY(cudaGetLastError());
                proposal_shared<K><<<1,256,0,stream>>>(input, stride, sums, rows, anchor, limit, temperature, bias, output);
            }
            CUDA_TRY(cudaGetLastError());
            CUDA_TRY(cudaMemcpyAsync(result, output, rows*sizeof(row), cudaMemcpyDeviceToHost, stream));
        } else if (method == 1) {
            CUDA_TRY(cudaMemcpy2DAsync(fetched, used*sizeof(float), input, stride*sizeof(float),
                                       used*sizeof(float), rows, cudaMemcpyDeviceToHost, stream));
        } else {
            CUDA_TRY(cudaMemcpyAsync(fetched, input, rows*stride*sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_TRY(cudaStreamSynchronize(stream));
        if (method < 2) {
            oracle(fetched, method ? used : stride, result);
        }
    }

    void check(int test) {
        if (test<0) {
            require(result[0].mask==0, "bad lattice accepted");
        } else {
            row ref[slots];
            oracle(lattice.data(), stride, ref);
            for (int i = 0; i < rows; ++i) {
                if (std::memcmp(ref+i, result+i, sizeof(row)) != 0) {
                    fprintf(stderr,"test=%d k=%d rows=%d leaves=%d temp=%g bias=%g index=%d\n",
                            test,K,rows,limit,temperature,bias,i);
                    for (auto r : {ref[i],result[i]}) {
                        fprintf(stderr, "id=%d parent=%d depth=%d candidate=%d rank=%d mask=%d linear=%d\n",
                                r.id,r.parent,r.depth,r.candidate,r.rank,r.mask,r.linear);
                    }
                    throw std::runtime_error("device proposal mismatch");
                }
            }
        }
        ++checked;
    }

    void measure(bool profile) {
        if (!profile) {
            for (int i = -6; i < tests; ++i) {
                rows = i<0 ? slots : 2+(i%15);
                limit = i<0 ? 12 : 1+((i*7)%slots);
                temperature = i%3 == 0 ? 1.0 : i%3 == 1 ? 0.05 : 10.0;
                bias = i%5 == 0 ? -2.0 : i%5 == 1 ? 2.0 : 0.0;
                fill(i);
                run(2);
                check(i);
                run(3);
                check(i);
                run(4);
                check(i);
            }
        }
        rows = slots;
        temperature = 1.0;
        bias = 0.0;
        for (int leaves : {1, 4, 12, 16}) {
            limit = leaves;
            fill(0);
            const char * names[] = {"host", "compact", "device", "warp", "shared"};
            for (int method : {0,1,2,3,4}) {
                for (int i=0; i<5; ++i) {
                    run(method);
                    check(0);
                }
                const auto name = std::string(names[method])+"_"+std::to_string(K)+"_"+std::to_string(limit);
                std::vector<double> times;
                if (profile) {
                    nvtxRangePushA(name.c_str());
                }
                for (int i=0; i<(profile ? 7 : 101); ++i) {
                    const auto start = clock_type::now();
                    run(method);
                    times.push_back(std::chrono::duration<double, std::micro>(clock_type::now()-start).count());
                }
                if (profile) {
                    nvtxRangePop();
                }
                check(0);
                std::sort(times.begin(),times.end());
                printf("%s,%d,%d,%d,%zu,%.4f,%.4f\n",names[method],K,rows,limit,times.size(),
                       times[times.size()/2],times[times.size()*9/10]);
            }
        }
    }
};
} // namespace

int main(int argc, char ** argv) {
    try {
        static_assert(sizeof(row) == 7*sizeof(int32_t));
        require(argc==2 && (std::string(argv[1])=="time" || std::string(argv[1])=="profile"), "time or profile");
        const bool profile = std::string(argv[1])=="profile";
        cudaDeviceProp dev{};
        CUDA_TRY(cudaGetDeviceProperties(&dev,0));
        require(dev.major==7 && dev.minor==2, "expected a Xavier");
        study<8> smaller;
        study<16> full_width;
        puts("method,k,rows,leaves,replays,median_us,p90_us");
        if (profile) CUDA_TRY(cudaProfilerStart());
        smaller.measure(profile);
        full_width.measure(profile);
        if (profile) CUDA_TRY(cudaProfilerStop());
        fprintf(stderr,"verified=%d\n",smaller.checked+full_width.checked);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n",e.what());
        return 1;
    }
}
