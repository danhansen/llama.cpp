// Compare RMS and sigmoid packers with the separate, corrected quantizer.
// Execute with and without the selected fusion in fresh processes, then
// compare the binary results. The scheduler supplies real conversion scratch.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

uint32_t next(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void weights(ggml_tensor * w, uint32_t & seed) {
    std::vector<uint8_t> bytes(ggml_nbytes(w));
    check(bytes.size() == size_t(ggml_nelements(w)/256)*144, "Q4_K size");
    for (size_t i = 0; i < bytes.size(); i += 144) {
        auto * p = bytes.data()+i;
        const ggml_fp16_t scale = ggml_fp32_to_fp16(1.0f/(64u << (next(seed)%4)));
        std::memcpy(p, &scale, 2);
        std::memcpy(p+2, &scale, 2);
        std::memset(p+4, 1, 4);
        std::memset(p+8, 8, 4);
        std::memset(p+12, 0x81, 4);
        for (int j = 16; j < 144; ++j) {
            p[j] = uint8_t(next(seed));
        }
    }
    ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
}

constexpr int sizes[] = {0,0,1,7,64,65};

int column(int row, int pass, int index, int k) {
    return (row+pass+51*index)%k;
}

enum class fixture { rms, gate, compact_gate, verify, verify_resident };

size_t exercise(ggml_backend_t gpu, ggml_backend_t cpu, FILE * out, int k, int n, bool pair, bool mixed,
                fixture mode = fixture::rms) {
    const bool sigmoid = mode == fixture::gate || mode == fixture::compact_gate;
    const bool resident = mode == fixture::verify_resident;
    check(n >= 6 && k > 65*6*6, "correction fixture extent");
    auto * data = ggml_init({1<<20, nullptr, true});
    auto * ctx  = ggml_init({4<<20, nullptr, true});
    auto * constants = resident ? ggml_init({1<<20, nullptr, true}) : data;
    check(data && ctx && constants, "context");
    auto * x = ggml_new_tensor_2d(data, GGML_TYPE_F32, k, n);
    auto * gain = ggml_new_tensor_1d(data, GGML_TYPE_F32, k);
    auto * post = ggml_new_tensor_1d(data, GGML_TYPE_F32, k);
    auto * skip = ggml_new_tensor_2d(data, GGML_TYPE_F32, k, n);
    ggml_tensor * w[4];
    for (int i = 0; i < 4; ++i) {
        // A narrow split-K projection, a full tile through the view,
        // and two full tables consumed by the paired SwiGLU kernel.
        const int width = resident && i != 0 ? 512 : 256;
        w[i] = ggml_new_tensor_2d(constants, GGML_TYPE_Q4_K, k, width);
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(data, gpu);
    check(buf, "CUDA input buffer");
    // Only the immutable matrices may be repacked in place.
    auto * wb = resident ? ggml_backend_alloc_ctx_tensors(constants, gpu) : nullptr;
    if (resident) {
        check(wb, "CUDA weight buffer");
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    uint32_t seed = 31971;
    for (auto * matrix : w) {
        weights(matrix, seed);
    }
    for (auto * s : {gain, post}) {
        std::vector<float> v(k);
        for (float & f : v) {
            f = 0.75f + (next(seed)%257)/512.0f;
        }
        // Random gains and the skip can move injected peaks below the
        // correction threshold. Reserve two rows with equal peaks through
        // both RMS passes. At six sigma, 65*6*6 < k for every fixture.
        for (int row : {4,5}) {
            for (int pass : {0,1}) {
                for (int j = 0; j < sizes[row]; ++j) {
                    v[column(row, pass, j, k)] = 1.f;
                }
            }
        }
        ggml_backend_tensor_set(s, v.data(), 0, ggml_nbytes(s));
    }
    std::vector<float> inputs(size_t(n)*k);
    for (auto & f : inputs) {
        f = (int(next(seed)%8193)-4096)/8192.0f;
    }
    std::fill_n(inputs.data()+4*k, 2*k, 0.f);
    ggml_backend_tensor_set(skip, inputs.data(), 0, ggml_nbytes(skip));

    auto * src = x;
    if (pair) {
        auto * weighted = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), post);
        src = ggml_add(ctx, weighted, skip);
        // Keep the skip result alive when the normalized output is
        // written, as it would be at the following residual addition.
        ggml_set_output(src);
    }
    ggml_tensor * act;
    if (sigmoid) {
        auto * g = ggml_sigmoid(ctx, skip);
        act = mixed ? ggml_mul(ctx, g, x) : ggml_mul(ctx, x, g);
        ggml_set_output(act);
    } else {
        act = ggml_mul(ctx, ggml_rms_norm(ctx, src, 1e-6f), gain);
        if (resident) ggml_set_output(act);
    }
    auto * retained = sigmoid ? act : pair ? src : nullptr;
    // Exercise both a full, zero-offset view and the original tensor.
    // The optional gate requires the ordinary, uncorrected encoding.
    auto * view = ggml_reshape_2d(ctx, act, k, n);
    std::vector<ggml_tensor *> outputs;
    outputs.push_back(ggml_mul_mat(ctx, w[0], act));
    outputs.push_back(ggml_mul_mat(ctx, w[1], view));
    auto * up = ggml_mul_mat(ctx, w[2], act);
    if (mixed) {
        auto * gate = ggml_mul_mat(ctx, w[3], act);
        outputs.push_back(ggml_swiglu_split(ctx, gate, up));
    } else {
        outputs.push_back(up);
        outputs.push_back(ggml_mul_mat(ctx, w[3], act));
    }
    auto * graph = ggml_new_graph(ctx);
    for (auto * y : outputs) {
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
    }
    ggml_backend_t backends[] = {gpu,cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    check(sched && ggml_backend_sched_alloc_graph(sched, graph), "scheduler");
    check(ggml_backend_sched_get_n_splits(sched)==1 && ggml_backend_sched_get_tensor_backend(sched,act)==gpu,
          "unexpected split");
    // Individual live ranges can overlap. Query the scheduler for this
    // graph's device workspace instead of summing all the temporary views.
    const size_t workspace = ggml_backend_sched_get_buffer_size(sched, gpu);
    const auto * scratch = static_cast<const ggml_tensor *>(act->extra);
    check(!scratch || (scratch->type == GGML_TYPE_I8 && scratch->extra == act), "unexpected scratch owner");
    std::printf("k=%d n=%d pair=%d mixed=%d scratch=%zu workspace=%zu\n",
                k, n, int(pair), int(mixed), scratch ? ggml_nbytes(scratch) : size_t(0), workspace);
    if (!sigmoid) check(scratch, "no conversion scratch");
    if (mode == fixture::compact_gate) {
        // Capacity is fixed across batches, including the 128-row fallback.
        // Each row has k INT8 codes, a scale, 64 (index,value) pairs and a count.
        const size_t row = k + sizeof(float) + 64*(sizeof(int32_t)+sizeof(float)) + sizeof(int32_t);
        check(scratch && scratch->type == GGML_TYPE_I8 && ggml_nbytes(scratch) == 2048*row,
              "expected one corrected gate view");
    }

    // Read retained intermediates after every projection, keeping the
    // original output order for the fixed-width fixtures.
    if (retained) outputs.push_back(retained);
    if (resident) outputs.push_back(act);
    std::vector<size_t> offsets{0};
    for (auto * y : outputs) {
        check(y->type == GGML_TYPE_F32 && ggml_is_contiguous(y), "expected contiguous FP32 output");
        offsets.push_back(offsets.back()+ggml_nelements(y));
    }

    size_t count = 0;
    std::vector<float> previous;
    for (int pass = 0; pass < 3; ++pass) {
        if (pass < 2) {
            for (int i = 0; i < n; ++i) {
                float * row = inputs.data()+size_t(i)*k;
                for (int j = 0; j < k; ++j) {
                    row[j] = i%6 ? (int(next(seed)%8193)-4096)/4096.0f : 0.0f;
                }
                // Include zero, ordinary and sparse rows and both sides
                // of the 64-entry limit. Spread indices across warps.
                if (i == 4 || i == 5) {
                    std::fill_n(row, k, 0.f);
                }
                for (int j = 0; j < sizes[i%6]; ++j) {
                    row[column(i, pass, j, k)] = j%2 ? -512.0f : 512.0f;
                }
            }
            ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
        }
        check(ggml_backend_sched_graph_compute(sched,graph)==GGML_STATUS_SUCCESS, "graph compute");
        std::vector<float> current(offsets.back());
        for (size_t j = 0; j < outputs.size(); ++j) {
            auto * y = outputs[j];
            ggml_backend_tensor_get(y, current.data()+offsets[j], 0, ggml_nbytes(y));
        }
        check(std::all_of(current.begin(), current.end(), [](float v) { return std::isfinite(v); }), "nonfinite output");
        if (pass == 1) {
            // A fresh residual or a single working projection must not
            // hide stale results from a differently encoded reader.
            for (size_t j = 0; j < outputs.size(); ++j) {
                check(!std::equal(current.begin()+offsets[j], current.begin()+offsets[j+1],
                                  previous.begin()+offsets[j]), "stale output");
            }
        }
        if (pass == 2) {
            check(!std::memcmp(previous.data(), current.data(), current.size()*sizeof(float)), "replay changed");
        } else {
            check(std::fwrite(current.data(), sizeof(float), current.size(), out)==current.size(), "write");
            count += current.size();
        }
        previous.swap(current);
    }
    ggml_backend_sched_free(sched);
    if (resident) {
        ggml_backend_buffer_free(wb);
        ggml_free(constants);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_free(data);
    return count;
}
}

int main(int argc, char ** argv) try {
    fixture mode = fixture::rms;
    if (argc == 3 && std::strcmp(argv[2], "--gate")==0) mode = fixture::gate;
    if (argc == 3 && std::strcmp(argv[2], "--gate-compact")==0) mode = fixture::compact_gate;
    if (argc == 3 && std::strcmp(argv[2], "--verify")==0) mode = fixture::verify;
    if (argc == 3 && std::strcmp(argv[2], "--verify-resident")==0) mode = fixture::verify_resident;
    check(argc==2 || mode != fixture::rms,
          "usage: check_rms_tail OUTPUT.f32 [--gate|--gate-compact|--verify|--verify-resident]");
    FILE * out = std::fopen(argv[1], "wbx");
    check(out, "create a fresh output file");
    auto * gpu = ggml_backend_cuda_init(0);
    auto * cpu = ggml_backend_cpu_init();
    check(gpu && cpu, "backends");
    size_t total = 0;
    if (mode == fixture::verify || mode == fixture::verify_resident) {
        // Complete panels only. Neighboring row counts and the first
        // reduction extent exercise the ordinary fallback. Every graph
        // has both a direct reader and a zero-offset view, with changed
        // inputs followed by an identical replay.
        for (int k : {4096,4352,6656,8192}) {
            for (bool pair : {false,true}) {
                for (bool mixed : {false,true}) {
                    if (mode == fixture::verify_resident && !(pair && mixed)) continue;
                    for (int n : {15,16,17}) {
                        total += exercise(gpu,cpu,out,k,n,pair,mixed,mode);
                    }
                }
            }
        }
    } else if (mode != fixture::rms) {
        for (int k : {4096,4352,8192}) {
            for (bool mixed : {false,true}) {
                for (int n : {128,129,256}) {
                    total += exercise(gpu,cpu,out,k,n,false,mixed,mode);
                }
            }
        }
        total += exercise(gpu,cpu,out,4096,2048,false,false,mode);
    } else {
        for (int k : {4352,6656,8192}) {
            for (bool pair : {false,true}) {
                for (bool mixed : {false,true}) {
                    for (int n : {129,256}) {
                        total += exercise(gpu,cpu,out,k,n,pair,mixed);
                    }
                }
            }
        }
        total += exercise(gpu,cpu,out,6656,2048,true,false);
    }
    check(std::fclose(out)==0, "output file");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    std::printf("Compared replay and recorded %zu FP32 samples\n",total);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"check_rms_tail: %s\n",e.what());
    return 1;
}
