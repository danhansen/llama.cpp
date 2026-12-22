// nvcc -arch=sm_72 -std=c++17 -O3 -use_fast_math check_wide.cu -o check-wide
// Synthetic selector lattices and score tables. No weights or model required.
#include "../../ggml/src/ggml-cuda/sm72-choice.cuh"
#include "../../ggml/src/ggml-cuda/sm72-proposal.cuh"
#include "../../tools/server/dflash-tree.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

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
    constexpr int capacity = 65; // Guard the store after the largest supported tree.
    buffer<row> out(capacity);
    row found[capacity];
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
        for (int budget : {20, 24, 28, 32, 48, 64}) {
            cuda_check(cudaMemset(out.ptr,0xff,capacity*sizeof(row)));
            proposal_wide<K><<<1,32>>>(choices.ptr,norms.ptr,rows,anchor,leaves,bias,budget,out.ptr);
            cuda_check(cudaGetLastError());
            out.get(found,capacity);
            for (int i = budget; i < capacity; ++i) {
                const auto * bytes = reinterpret_cast<const unsigned char *>(&found[i]);
                check(std::all_of(bytes,bytes+sizeof(row),[](unsigned char b) { return b == 0xff; }),
                      "proposal store after budget");
            }
            const auto ref = dflash_tree::propose(data.data(),stride,K,rows,budget,anchor,vocab,leaves,temp,bias);
            if (int(ref.rows.size()) != budget) {
                for (int i = 0; i < budget; ++i) {
                    check(found[i].mask == 0, "underfilled proposal was used");
                }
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
    constexpr int capacity = max_rows + 1; // poison one row beyond even the largest plan
    buffer<float> scores(max_rows*cols), state(capacity*width);
    buffer<pick> partial(max_rows*groups);
    buffer<int2> output(capacity);
    int2 path[capacity];
    std::vector<float> x(max_rows*cols), y(capacity*width), actual(y.size());
    std::iota(y.begin(), y.end(), 0.0f);
    int checked = 0;
    auto run = [&](const tree & plan, const std::vector<int> & route, int tie) {
        const int n = plan.rows;
        int winner[max_rows];
        std::fill_n(winner, n, cols-1);
        for (size_t i = 1; i < route.size(); ++i) {
            check(plan.parent[route[i]] == route[i-1], "invalid test path");
            winner[route[i-1]] = plan.token[route[i]];
        }
        std::fill(x.begin(), x.end(), -5);
        for (int r = 0; r < n; ++r) x[r*cols + winner[r]] = 3;
        if (tie >= 0) x[tie*cols+137] = 3;
        const bool miss = std::find(route.begin(),route.end(),tie) != route.end();
        scores.put(x.data(),n*cols);
        state.put(y.data(),y.size());
        cuda_check(cudaMemset(output.ptr,0x5a,sizeof(path)));
        choice_scan<true,128><<<dim3(groups,n),128>>>(scores.ptr,cols,{1,0.05f,20},partial.ptr);
        cuda_check(cudaGetLastError());
        auto kernel = n > 32 ? choice_finish<128,mapping::rows,true> : choice_finish<128>;
        kernel<<<3,128>>>(partial.ptr,groups,plan,output.ptr,state.ptr,state.ptr,width);
        cuda_check(cudaGetLastError());
        output.get(path,capacity);
        state.get(actual.data(),actual.size());
        for (int r = 0; r < n; ++r) {
            const bool live = !miss && r < int(route.size());
            const int source = miss ? r : (live ? route[r] : 0);
            check(path[r].x == (live ? source : -1), "path order");
            check(path[r].y == (live ? winner[source] : -1), "path token");
            for (int j = 0; j < width; ++j) check(actual[r*width+j] == y[source*width+j], "feature gather");
        }
        for (int r = n; r < capacity; ++r) {
            check(path[r].x == 0x5a5a5a5a && path[r].y == 0x5a5a5a5a, "path tail store");
        }
        check(std::equal(actual.begin()+n*width, actual.end(), y.begin()+n*width), "feature tail store");
        ++checked;
    };
    auto endpoints = [&](int n) {
        tree plan{};
        plan.rows = n;
        for (int r = 0; r < n; ++r) {
            plan.parent[r] = r ? 0 : -1;
            plan.token[r] = r+1;
        }
        for (int end = 0; end < n; ++end) {
            std::vector<int> route{0};
            if (end) route.push_back(end);
            run(plan, route, -1);
            run(plan, route, end);
        }
    };
    for (int n : {20, 24, 32, 48, 64}) endpoints(n);
    std::printf("decisions=%d including ties and in-place feature order\n",checked);
    checked = 0;
    for (int n : {8, 12, 28}) endpoints(n);
    for (int n : {8, 12, 20, 24, 28, 32, 48, 64}) {
        tree plan{};
        plan.rows = n;
        std::vector<int> chain(n);
        std::iota(chain.begin(),chain.end(),0);
        for (int r = 0; r < n; ++r) {
            plan.parent[r] = r-1;
            plan.token[r] = r+1;
        }
        // Write every output position, then force a miss at the very end.
        run(plan,chain,-1);
        run(plan,chain,n-1);

        // Compact a strided path in place. Only ties on the path count.
        std::vector<int> sparse{0};
        for (int r = 2; r < n; r += 2) sparse.push_back(r);
        sparse.push_back(n-1);
        for (size_t i = 1; i < sparse.size(); ++i) plan.parent[sparse[i]] = sparse[i-1];
        run(plan,sparse,1);
        run(plan,sparse,n-1);
        if (n > 32) {
            // Rows 31 and 32 offer the same token. Lower row wins even
            // though lane 0 owns row 32. Continue across both ballots.
            plan.parent[31] = plan.parent[32] = 0;
            plan.token[32] = plan.token[31];
            plan.parent[33] = 31;
            plan.parent[n-1] = 33;
            run(plan,{0,31,33,n-1},32);
            run(plan,{0,31,33,n-1},31);
        }
    }
    std::printf("additional_decisions=%d including narrow, deep and duplicate paths\n",checked);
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
