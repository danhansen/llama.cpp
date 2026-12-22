"""Use the exact SM72 verifier's packer and kernel as local layout controls."""
from pathlib import Path
import argparse


def split_pack(src):
    """Expose one warp of the historical reference packer for grid tests."""
    old = """template<int Group>
static __global__ void sm72_dense_pack(
        const float4 * __restrict__ x, sm72_dense_inputs * __restrict__ tmp, int blocks, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    const int lane = threadIdx.x, t = blockIdx.y*4 + threadIdx.y;
    const int col = t%16;
    const int kb = blockIdx.x;"""
    assert src.count(old) == 1
    src = src.replace(old, """template<int Group, bool GroupSums, typename Panel>
static __device__ __forceinline__ void sm72_pack_warp(
        const float4 * x, Panel * tmp, int blocks, int n, int kb, int t) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    const int lane = threadIdx.x, col = t%16;""")
    old = """        reinterpret_cast<float *>(out.sum[g])[z] = dl*sl;
        reinterpret_cast<float *>(out.sum[g+4])[z] = dh*sh;"""
    assert src.count(old) == 1
    src = src.replace(old, """        if constexpr (GroupSums) {
            reinterpret_cast<float *>(out.sum[g])[z] = dl*sl;
            reinterpret_cast<float *>(out.sum[g+4])[z] = dh*sh;
        }""")
    old = """    if (lane == 0) reinterpret_cast<float *>(out.sum_block)[z] = s;
#endif
}"""
    assert src.count(old) == 1
    src = src.replace(old, """    if (lane == 0) reinterpret_cast<float *>(out.sum_block)[z] = s;
#endif
}

template<int Group>
static __global__ void sm72_dense_pack(
        const float4 * __restrict__ x, sm72_dense_inputs * __restrict__ tmp, int blocks, int n) {
    sm72_pack_warp<Group, true>(x, tmp, blocks, n, blockIdx.x, blockIdx.y*4 + threadIdx.y);
}""")
    old = "    float s = dl*sl + dh*sh;"
    assert src.count(old) == 1
    return src.replace(old, """    // The control materializes both scaled sums. Removing their stores
    // permits contraction into FFMA unless both multiplications still
    // round separately. Preserve those two roundings for the block sum.
    float s;
    if constexpr (GroupSums) {
        s = dl*sl + dh*sh;
    } else {
        s = __fadd_rn(__fmul_rn(dl, float(sl)), __fmul_rn(dh, float(sh)));
    }""")


def extract(src):
    start = src.index("// Sixteen columns in SM72 WMMA order.")
    skip = src.index("// Do not dispatch an empty specialization", start)
    resume = src.index("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720", skip)
    end = src.index("// Narrow BF16 projections on SM72.", resume)
    original = src[start:skip] + src[resume:end]
    kernel = original[original.index("template<int Group, int Tiles, int Resident>"):]
    # Keep the verified arithmetic and fallback in one source. Specialize only
    # the addressing and whether the uniform metadata was checked at conversion.
    def sub(a,b):
        nonlocal kernel
        assert kernel.count(a) == 1, a
        kernel = kernel.replace(a,b)
    sub("template<int Group, int Tiles, int Resident>",
        "template<int Stripe, int Order, bool Verified, int Group=32, int Tiles=1, int Resident=5>")
    sub("sm72_dense_imma(", "sm72_order_imma(")
    sub("const block_q4_K * __restrict__ w,", "const void * __restrict__ buffer,")
    sub("const block_q4_K * left = w+(row+g)*blocks;",
        """constexpr int unit = Order == 2 ? 136 : 144;
    const auto * raw_blocks = static_cast<const block_q4_K *>(buffer);
    const auto * packed = static_cast<const uint4 *>(buffer)+(row/16)*blocks*unit;""")
    idx1 = kernel.index("        const auto & u = left[j]")
    idx2 = kernel.index("        if (__all_sync",idx1)
    sub(kernel[idx1:idx2], """        uint4 lh={}, rh={};
        const unsigned * a=nullptr, * b=nullptr;
        const uint4 * src=packed+j*unit;
        if constexpr (Order==0) {
            int r=row+g;
            int lo=(r/Stripe*Stripe)*blocks+j*Stripe+r%Stripe;
            int hi=((r+8)/Stripe*Stripe)*blocks+j*Stripe+(r+8)%Stripe;
            const auto & u=raw_blocks[lo], & v=raw_blocks[hi];
            a=reinterpret_cast<const unsigned *>(u.qs)+2*p;
            b=reinterpret_cast<const unsigned *>(v.qs)+2*p;
            lh=*reinterpret_cast<const uint4 *>(&u);
            rh=*reinterpret_cast<const uint4 *>(&v);
        } else if constexpr (Order==1) {
            lh=src[128+g];
            rh=src[136+g];
        }
""")
    sub("if (__all_sync(0xffffffffu,sm72_dense_shared(lh) && sm72_dense_shared(rh)))",
        "if (Verified || __all_sync(0xffffffffu,sm72_dense_shared(lh) && sm72_dense_shared(rh)))")
    for pair in ("pair","d/2"):
        sub("sm72_dense_words(a,b,"+pair+")",
            "Order==0 ? sm72_dense_words(a,b,"+pair+") : src[("+pair+")*32+lane]")
    sub("const float2 d0 = sm72_dense_dm(lh,0), d1 = sm72_dense_dm(rh,0);",
        """float2 d0, d1;
            if constexpr (Order==2) {
                const float4 dm=reinterpret_cast<const float4 *>(src+128)[g];
                d0=make_float2(dm.x,dm.y);
                d1=make_float2(dm.z,dm.w);
            } else {
                d0=sm72_dense_dm(lh,0);
                d1=sm72_dense_dm(rh,0);
            }""")
    return ("// Generated by make_dense_layout.py from ggml-cuda/mm.cu\n"
            "struct block_q4_K { uint32_t header[4]; uint8_t qs[128]; };\n"
            "static_assert(sizeof(block_q4_K)==144);\n" + original + "\n" + kernel)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    result=split_pack(extract(args.source.read_text()))
    with args.output.open("x") as out:
        out.write(result.rstrip()+"\n")
