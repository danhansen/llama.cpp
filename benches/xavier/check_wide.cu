// nvcc -arch=sm_72 -std=c++17 -O3 -use_fast_math check_wide.cu -o check-wide
// Synthetic selector lattices and score tables. No weights or model required.
#include "../../ggml/src/ggml-cuda/sm72-choice.cuh"
#include "../../ggml/src/ggml-cuda/sm72-proposal.cuh"
#include "../../tools/server/dflash-tree.h"

#include <cstdio>
#include <random>

namespace {
void check(bool ok, const char * label) {
    if (!ok) throw std::runtime_error(label);
}

void cuda_check(cudaError_t err) {
    check(err == cudaSuccess, cudaGetErrorString(err));
}

template<typename T> struct buffer {
    T * ptr = nullptr;
    explicit buffer(size_t count) { cuda_check(cudaMalloc(&ptr, count*sizeof(T))); }
    ~buffer() { cudaFree(ptr); }
    buffer(const buffer &) = delete;
    buffer & operator=(const buffer &) = delete;
    void put(const T * data, size_t n) { cuda_check(cudaMemcpy(ptr, data, n*sizeof(T), cudaMemcpyHostToDevice)); }
    void get(T * data, size_t n) { cuda_check(cudaMemcpy(data, ptr, n*sizeof(T), cudaMemcpyDeviceToHost)); }
};

template<int K>
void proposals() {
    using namespace sm72_proposal;
    constexpr int rows = 16, stride = K*(K+1)+7, sets = (rows-1)*K;
    constexpr int anchor = 7, vocab = 2048;
    std::mt19937 rng(721);
    std::vector<float> data(rows*stride);
    buffer<float> lattice(data.size());
    buffer<transition> choices(sets*K);
    buffer<normalizer> norms(sets);
    buffer<row> out(64);
    row found[64];
    int complete = 0, fallback = 0;
    for (int t = 0; t < 96; ++t) {
        for (int d = 1; d < rows; ++d) {
            auto * ids = data.data()+stride*d;
            for (int i = 0; i < K; ++i) {
                ids[i] = 100*d + i;
                for (int j = 0; j < K; ++j) {
                    float x = float(int(rng()%2048)-1024)/128;
                    if (t%8 == 1) x = 0;
                    if (t%8 == 2) x = j == i ? 16.f : -16.f;
                    if (t%8 == 3) x = float((i+j)%3);
                    ids[(j+1)*K+i] = x;
                }
            }
        }
        const int leaves = t%7 == 0 ? 2 : (t%3 ? 12 : 16);
        const double temp = t%2 ? 1.75 : 1.0;
        const double bias = t%5 ? 0 : 0.05;
        lattice.put(data.data(), data.size());
        proposal_prepare<K><<<(sets*K+127)/128,128>>>(lattice.ptr,stride,rows,vocab,temp,choices.ptr,norms.ptr);
        cuda_check(cudaGetLastError());
        for (int budget : {20, 24, 32, 48, 64}) {
            proposal_wide<K><<<1,32>>>(choices.ptr,norms.ptr,rows,anchor,leaves,bias,budget,out.ptr);
            cuda_check(cudaGetLastError());
            out.get(found,budget);
            const auto ref = dflash_tree::propose(data.data(),stride,K,rows,budget,anchor,vocab,leaves,temp,bias);
            if (int(ref.rows.size()) != budget) {
                check(found[0].mask == 0, "underfilled proposal was used");
                ++fallback;
                continue;
            }
            int pred = 0;
            for (int i = 0; i < budget; ++i) {
                const auto & a = found[i];
                const auto & b = ref.rows[i];
                if (a.id != b.id || a.parent != b.parent || a.depth != b.depth || a.rank != b.rank ||
                    a.candidate != b.candidate || uint32_t(a.mask) != b.mask) {
                    std::fprintf(stderr,"K=%d case=%d budget=%d node=%d\n",K,t,budget,i);
                    throw std::runtime_error("selector or topology mismatch");
                }
                if (!i) check(a.linear == anchor, "anchor");
                if (i && i < rows) {
                    const auto * ids = data.data()+stride*i;
                    const auto * s = ids+K*(1+pred);
                    pred = int(std::max_element(s,s+K)-s);
                    check(a.linear == int(ids[pred]), "linear fallback");
                }
            }
            ++complete;
        }
    }
    check(complete > 0 && fallback > 0, "missing proposal coverage");
    std::printf("K=%d complete=%d underfilled=%d\n",K,complete,fallback);
}

void decisions() {
    using namespace sm72_choice;
    constexpr int cols = 1025, width = 259, groups = 3;
    buffer<float> scores(64*cols), state(64*width);
    buffer<pick> partial(64*groups);
    buffer<int2> output(64);
    int2 path[64];
    std::vector<float> x(64*cols), y(64*width), actual(y.size());
    for (int j = 0; j < int(y.size()); ++j) y[j] = float(j);
    int checked = 0;
    for (int n : {20, 24, 32, 48, 64}) for (int end = 0; end < n; ++end) for (int tie : {0,1}) {
        tree plan{};
        plan.rows = n;
        std::fill(x.begin(), x.end(), -5);
        for (int r = 0; r < n; ++r) {
            plan.parent[r] = r ? 0 : -1;
            plan.token[r] = r+1;
            x[r*cols + cols-1] = 3;
        }
        if (end) {
            x[cols-1] = -5;
            x[end+1] = 3;
        }
        if (tie) x[end*cols+137] = 3;
        scores.put(x.data(),n*cols);
        state.put(y.data(),n*width);
        choice_scan<true,128><<<dim3(groups,n),128>>>(scores.ptr,cols,{1,0.05f,20},partial.ptr);
        cuda_check(cudaGetLastError());
        auto kernel = n > 32 ? choice_finish<128,mapping::rows,true> : choice_finish<128>;
        kernel<<<3,128>>>(partial.ptr,groups,plan,output.ptr,state.ptr,state.ptr,width);
        cuda_check(cudaGetLastError());
        output.get(path,n);
        state.get(actual.data(),n*width);
        for (int r = 0; r < n; ++r) {
            const bool live = !tie && (!r || (r == 1 && end));
            check(path[r].x == (live ? (r ? end : 0) : -1), "path order");
            check(path[r].y == (live ? (!r && end ? end+1 : cols-1) : -1), "path token");
            const int source = tie ? r : (r == 1 ? end : 0);
            for (int j = 0; j < width; ++j) check(actual[r*width+j] == y[source*width+j], "feature gather");
        }
        ++checked;
    }
    std::printf("decisions=%d including ties and in-place feature order\n",checked);
}
} // namespace

int main() try {
    proposals<8>();
    proposals<16>();
    decisions();
    std::puts("wide verification passed");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"check-wide: %s\n",e.what());
    return 1;
}
