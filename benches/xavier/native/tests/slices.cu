// A CPU oracle for packing CUDA activations into one or two NVDLA buffers.
// This test needs CUDA but neither engine, model weights nor a Rust library.
#include "dla_pair.cuh"
#include "dla_slices.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

template <class T> static std::vector<T> download(const xavier_dla::Device<T> & device) {
    std::vector<T> result(device.count);
    XAV_CUDA(cudaMemcpy(result.data(), device.p, result.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}

template <int Channels, int Parts, bool Split, bool Scaled> static size_t run() {
    using namespace xavier_dla;
    constexpr int       n = 37, cols = Parts * Channels;
    constexpr int       per_engine = Split ? Parts / 2 : Parts;
    constexpr int       guard      = 64;
    std::vector<float>  input(n * cols), inverse(cols), peaks(n * Parts);
    std::vector<int8_t> expected(n * cols + guard, -36);
    for (int j = 0; j < Parts; j++) {
        for (int t = 0; t < n; t++) {
            const int   row   = t * Parts + j;
            const float scale = (row % 7 == 0) ? 0.f : float(1 << (row % 4));
            peaks[row]        = 127 * scale;
            for (int c = 0; c < Channels; c++) {
                const int   h       = j * Channels + c;
                const float gain    = Scaled ? float(1 << (h % 3)) : 1.f;
                const float v       = c == Channels - 1 ? -127.f : float((c + 19 * row) % 506 - 253) * .5f;
                input[t * cols + h] = v * scale / gain;
                inverse[h]          = gain;
                expected[j * n * Channels + ((c / 32) * n + t) * 32 + c % 32] = scale ? int8_t(std::nearbyint(v)) : 0;
            }
        }
    }
    Device<float>  x, inv, peak(peaks.size());
    Device<int8_t> dst(expected.size());
    x.upload(input);
    inv.upload(inverse);
    XAV_CUDA(cudaMemset(dst.p, 220, dst.count));

    constexpr unsigned    bytes = 256, stride = bytes + 64;
    Device<unsigned char> data(bytes), dep(stride * per_engine * 2);
    XAV_CUDA(cudaMemset(data.p, 43, bytes));
    XAV_CUDA(cudaMemset(dep.p, 0, dep.count));
    dlaResetView left{ dep.p, data.p, bytes, stride, per_engine };
    dlaResetView right{ dep.p + per_engine * stride, data.p, bytes, stride, per_engine };

    pack_slices<Channels, Parts, Split, Scaled><<<dim3(n, Parts), 32 * ((Channels + 255) / 256)>>>(
        reinterpret_cast<float4 *>(x.p), Scaled ? reinterpret_cast<float4 *>(inv.p) : nullptr,
        reinterpret_cast<int2 *>(dst.p), Split ? reinterpret_cast<int2 *>(dst.p + n * cols / 2) : nullptr, peak.p, left,
        right);
    XAV_CUDA(cudaGetLastError());
    check(download(peak) == peaks, "wrong per-token peak");
    check(download(dst) == expected, "wrong codes, input layout or guard region");
    auto deps = download(dep);
    for (size_t i = 0; i < deps.size(); i++) {
        check(deps[i] == (i % stride < bytes ? 43 : 0), "reset extent");
    }
    return input.size();
}

int main() try {
    const auto n = run<1664, 4, false, false>() + run<1664, 4, true, true>() + run<320, 6, true, false>() +
                   run<64, 3, false, true>();
    std::printf("Verified %zu codes, peaks, dependencies and guard bytes\n", n);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "Packing failure: %s\n", e.what());
    return 1;
}
