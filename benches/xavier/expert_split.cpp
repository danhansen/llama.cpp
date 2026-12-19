// Run both halves of identical Qwen4 expert work on one device. No NIC
// or second GPU is required. Timing excludes the partitioner, transport,
// result gathering and reduction. Validate every routed output separately.
#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;
using Clock = chrono::steady_clock;
constexpr int H = 2048, F = 512, E = 256, R = 8;
constexpr uint64_t basis = 14695981039346656037ULL;

void require(bool ok, const string & s) {
    if (!ok) throw runtime_error(s);
}

template<class T>
vector<T> read(const string & path, int count) {
    ifstream file(path, ios::binary);
    vector<T> data(count);
    require(bool(file.read(reinterpret_cast<char *>(data.data()), sizeof(T)*count)) &&
            file.peek() == EOF, "input " + path);
    return data;
}

struct job {
    int rows, routes;
    ggml_tensor * x, * ids, * y;
    ggml_cgraph * graph;
};

struct weights {
    ggml_tensor * gate, * up, * down;
};

job allocate(ggml_context * ctx, weights w, int rows, int routes) {
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, rows);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes, rows);
    auto * g = ggml_mul_mat_id(ctx, w.gate, x, ids);
    auto * u = ggml_mul_mat_id(ctx, w.up, x, ids);
    auto * product = ggml_swiglu_split(ctx, g, u);
    auto * y = ggml_mul_mat_id(ctx, w.down, product, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    return {rows, routes, x, ids, y, graph};
}

// Simulate a layer-local assignment when all weights are resident on
// both devices. Use a whole expert on one side and greedily balance
// estimated columns. Each side owns exactly 128 experts for this batch.
array<int,E> placement(const vector<int32_t> & ids, int n) {
    array<int,E> hits{}, order{}, result{};
    for (int i : ids) ++hits[i];
    iota(order.begin(), order.end(), 0);
    stable_sort(order.begin(), order.end(), [&](int a, int b) {return hits[a] > hits[b];});
    int cost[2]{}, total[2]{};
    for (int i : order) {
        const int side = total[0] == E/2 ? 1 : total[1] == E/2 ? 0 :
                         cost[0] == cost[1] ? int(total[0] > total[1]) : int(cost[0] > cost[1]);
        result[i] = side;
        ++total[side];
        cost[side] += n >= 32 ? (hits[i]+15)/16 : int(hits[i] != 0);
    }
    require(total[0] == E/2 && total[1] == E/2, "partition capacity");
    return result;
}

struct choice {
    string method;
    int side;
};

uint64_t hash32(uint64_t h, uint32_t v) {
    return (h^v)*1099511628211ULL;
}

void compare(ggml_backend_t gpu, const weights & w, int layer, int n, const string & dir, bool trace,
             job full, job four, job half) {
    const string tag = "l"+to_string(layer)+"n"+to_string(n);
    const auto x = read<float>(dir+"/"+tag+".f32", n*H);
    const auto ids = read<int32_t>(dir+"/"+tag+".i32", n*R);
    uint64_t original = basis;
    for (int i = 0; i < n*R; ++i) {
        int v = ids[i];
        require(v >= 0 && v < E && find(ids.begin()+i-i%R, ids.begin()+i, v) == ids.begin()+i, "routes");
        original = hash32(original, v);
    }
    const auto assignment = placement(ids, n);
    vector<choice> cases;
    for (const string & method : vector<string>{"stripe","greedy","slots","packed","tokens"}) {
        if (n < 32 && (method == "packed" || method == "tokens")) continue;
        for (int side : {0, 1}) cases.push_back({method, side});
    }
    vector<float> reference(n*R*H);
    vector<unsigned char> coverage(n*R, 0);
    for (int pass : {0, 1}) {
        auto sequence = cases;
        if (pass) reverse(sequence.begin(), sequence.end());
        sequence.insert(sequence.begin() + (pass ? sequence.size() : 0), {"full", 0});
        int index = 0;
        for (const auto & c : sequence) {
            const string name = tag+"_"+c.method+to_string(c.side)+"p"+to_string(pass);
            const bool baseline = c.method == "full";
            const bool subset = c.method == "tokens";
            const bool packed = c.method == "packed";
            auto & j = subset ? half : packed ? four : full;
            const int start = subset ? c.side*j.rows : 0;
            vector<int32_t> selected(j.rows*j.routes, -1);
            vector<int> source(selected.size(), -1);
            int active = 0, count = 0, inputs = 0;
            array<int,E> hist{};
            uint64_t split = basis;
            for (int t = 0; t < j.rows; ++t) {
                bool sent = false;
                for (int r = 0; r < j.routes; ++r) {
                    const int dst = t*j.routes+r;
                    const int src = (t+start)*R + r + (packed ? c.side*(R/2) : 0);
                    int id = ids[src];
                    int side = c.method == "stripe" ? id%2 : c.method == "greedy" ? assignment[id] :
                               c.method == "slots" ? int(r >= R/2) : c.side;
                    if (side == c.side) {
                        selected[dst] = id;
                        source[dst] = src;
                        if (!hist[id]++) ++active;
                        ++count;
                        sent = true;
                        if (!baseline) ++coverage[src];
                    }
                    split = hash32(split, uint32_t(selected[dst]));
                }
                inputs += sent;
            }
            if (!baseline && (++index)%2 == 0) {
                require(all_of(coverage.begin(), coverage.end(), [](unsigned char b) {return b == 1;}), "partition");
                fill(coverage.begin(), coverage.end(), 0);
            }
            ggml_backend_tensor_set(j.x, x.data()+start*H, 0, ggml_nbytes(j.x));
            ggml_backend_tensor_set(j.ids, selected.data(), 0, ggml_nbytes(j.ids));
            ggml_backend_synchronize(gpu);
            auto run = [&]() {
                require(ggml_backend_graph_compute_async(gpu, j.graph) == GGML_STATUS_SUCCESS, "expert graph");
                ggml_backend_synchronize(gpu);
            };
            for (int warm = 0; warm < 4; ++warm) run();
            const int repeat = n < 32 ? 12 : 1;
            vector<double> times(trace ? 1 : 11);
            if (trace) nvtxRangePushA(name.c_str());
            for (auto & us : times) {
                auto a = Clock::now();
                for (int it = 0; it < (trace ? 1 : repeat); ++it) run();
                us = chrono::duration<double,micro>(Clock::now()-a).count()/(trace ? 1 : repeat);
            }
            if (trace) nvtxRangePop();
            sort(times.begin(), times.end());
            vector<float> result(selected.size()*H);
            ggml_backend_tensor_get(j.y, result.data(), 0, ggml_nbytes(j.y));
            if (baseline && !pass) reference = result;
            uint64_t hash = basis;
            double error = 0, scale = 0;
            size_t changed = 0;
            for (int i = 0; i < int(selected.size()); ++i) {
                for (int p = 0; p < H; ++p) {
                    float actual = result[i*H+p];
                    if (!isfinite(actual)) throw runtime_error("nonfinite");
                    float expected = source[i] < 0 ? 0.f : reference[source[i]*H+p];
                    uint32_t a, b;
                    memcpy(&a, &actual, 4);
                    memcpy(&b, &expected, 4);
                    hash = hash32(hash, a);
                    changed += a != b;
                    error += (double(actual)-expected)*(double(actual)-expected);
                    scale += double(expected)*expected;
                }
            }
            const double rel = scale > 0 ? sqrt(error/scale) : sqrt(error);
            require(rel < 1e-5, name+" mismatch "+to_string(rel));
            int small = 0, large = 0;
            for (int rows : hist) {
                small += (rows%32 > 0 && rows%32 <= 16);
                large += rows/32 + (rows%32 > 16);
            }
            printf("%s,%d,%d,%s,%d,%d,%d,%d,%s,%s,%016llx,%016llx,%016llx,%d,%d,%d,%d,%d,%zu,%.12g,%d,%.6f,%.6f\n",
                   name.c_str(), layer,n,c.method.c_str(),c.side,pass,j.rows,j.routes,
                   ggml_type_name(w.up->type),ggml_type_name(w.down->type),
                   (unsigned long long) original,(unsigned long long) split,(unsigned long long) hash,
                   active,count,inputs,small,large,changed,rel,repeat,times[times.size()/2],times[times.size()*9/10]);
            fflush(stdout);
        }
    }
}

void measure(ggml_backend_t gpu, gguf_context * meta, ifstream & model, int layer, const string & dir, bool trace) {
    auto * ctx = ggml_init({24u<<20, nullptr, true});
    require(ctx, "ggml context");
    const string pre = "blk."+to_string(layer)+".ffn_";
    auto tensor = [&](string op, bool down) {
        auto name = pre+op+"_exps.weight";
        int id = gguf_find_tensor(meta, name.c_str());
        require(id >= 0, "tensor "+name);
        auto type = gguf_get_tensor_type(meta,id);
        auto * w = ggml_new_tensor_3d(ctx, type, down ? F : H, down ? H : F, E);
        auto * ne = gguf_get_tensor_ne(meta,id);
        require(ne[0] == w->ne[0] && ne[1] == w->ne[1] && ne[2] == E &&
                ggml_nbytes(w) == gguf_get_tensor_size(meta,id), "tensor shape");
        ggml_set_name(w, name.c_str());
        return w;
    };
    weights w{tensor("gate",false),tensor("up",false),tensor("down",true)};
    require(w.gate->type == w.up->type, "matching gate and up");
    vector<array<job,3>> jobs;
    for (int n : {2048,1024,512,3,1}) {
        auto full = allocate(ctx,w,n,R);
        array<job,3> a{full,full,full};
        if (n >= 32) {
            a[1] = allocate(ctx,w,n,R/2);
            a[2] = allocate(ctx,w,n/2,R);
        }
        jobs.push_back(a);
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx,gpu);
    require(buf, "GPU allocation");
    for (auto * t : {w.gate,w.up,w.down}) {
        int id = gguf_find_tensor(meta,ggml_get_name(t));
        model.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,id));
        vector<char> data(ggml_nbytes(t));
        require(bool(model.read(data.data(),data.size())), "weight read");
        ggml_backend_tensor_set(t,data.data(),0,data.size());
    }
    for (auto & a : jobs) compare(gpu,w,layer,a[0].rows,dir,trace,a[0],a[1],a[2]);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 4 && (std::string(argv[1]) == "time" || std::string(argv[1]) == "profile"),
            "expert_split time|profile GGUF INPUT_DIR");
    const bool trace = std::string(argv[1]) == "profile";
    auto * meta = gguf_init_from_file(argv[2],{true,nullptr});
    std::ifstream file(argv[2],std::ios::binary);
    require(meta && file.good(), "model");
    auto gpu = ggml_backend_cuda_init(0);
    require(gpu, "CUDA device");
    std::puts("case,layer,n,method,side,pass,rows,routes,gate,down,id_hash,mask_hash,output_hash,active,live,inputs,small,large,changed,rel_l2,reps,median_us,p90_us");
    if (trace) require(cudaProfilerStart() == cudaSuccess, "profile start");
    for (int l : {0,20,34}) measure(gpu,meta,file,l,argv[3],trace);
    if (trace) require(cudaProfilerStop() == cudaSuccess, "profile stop");
    ggml_backend_free(gpu);
    gguf_free(meta);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"expert_split: %s\n",e.what());
    return 1;
}
