#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant int TM = 64;
constant int TN = 32;

template <typename TA, typename TB, typename TC, typename PB>
inline void tile_matmul(device TA *a, PB b, device TC *c, int K, int N, uint2 tg) {
    using ext = dextents<int32_t, 2>;
    tensor<device TA, ext, tensor_inline> A(a + tg.y * TM * K, ext(K, TM), array<int, 2>{1, K});
    tensor<device TB, ext, tensor_inline> B(b, ext(K, TN), array<int, 2>{1, K});
    tensor<device TC, ext, tensor_inline> C(c + tg.y * TM * N + tg.x * TN, ext(TN, TM), array<int, 2>{1, N});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(A, B, C);
}

kernel void mm_f16_f16(device half *a [[buffer(0)]], device half *b [[buffer(1)]], device float *c [[buffer(2)]],
                       constant int2 &kn [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tile_matmul<half, half, float>(a, b + tg.x * TN * kn.x, c, kn.x, kn.y, tg);
}

kernel void mm_i8_i8(device int8_t *a [[buffer(0)]], device int8_t *b [[buffer(1)]], device int32_t *c [[buffer(2)]],
                     constant int2 &kn [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tile_matmul<int8_t, int8_t, int32_t>(a, b + tg.x * TN * kn.x, c, kn.x, kn.y, tg);
}

kernel void mm_f16_i4(device half *a [[buffer(0)]], device uchar *b [[buffer(1)]], device float *c [[buffer(2)]],
                      constant int2 &kn [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tile_matmul<half, int4b_format, float>(a, b + tg.x * TN * kn.x / 2, c, kn.x, kn.y, tg);
}

kernel void mm_f16_fp4(device half *a [[buffer(0)]], device uchar *b [[buffer(1)]], device float *c [[buffer(2)]],
                       constant int2 &kn [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tile_matmul<half, metal_fp4_e2m1_format, float>(a, b + tg.x * TN * kn.x / 2, c, kn.x, kn.y, tg);
}

kernel void mm_slice_f16(device half *a [[buffer(0)]], device half *b [[buffer(1)]], device float *c [[buffer(2)]],
                         constant int4 &knm [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    using ext = dextents<int32_t, 2>;
    int K = knm.x, N = knm.y, M = knm.z;
    tensor<device half, ext, tensor_inline> A(a, ext(K, M), array<int, 2>{1, K});
    tensor<device half, ext, tensor_inline> B(b, ext(K, N), array<int, 2>{1, K});
    tensor<device float, ext, tensor_inline> C(c, ext(N, M), array<int, 2>{1, N});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = A.slice(0, tg.y * TM);
    auto sB = B.slice(0, tg.x * TN);
    auto sC = C.slice(tg.x * TN, tg.y * TM);
    op.run(sA, sB, sC);
}

kernel void mm_mx_fp4(device half *a [[buffer(0)]], device uchar *b [[buffer(1)]], device float *c [[buffer(2)]],
                      constant int4 &knm [[buffer(3)]], device uchar *scales [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]]) {
    using ext = dextents<int32_t, 2>;
    using scale_tag = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    int K = knm.x, N = knm.y, M = knm.z;
    tensor<device half, ext, tensor_inline> A(a, ext(K, M), array<int, 2>{1, K});
    tensor<device metal_fp4_e2m1_format, ext, tensor_inline, scale_tag> B(b, ext(K, N), scale_tag(scales));
    tensor<device float, ext, tensor_inline> C(c, ext(N, M), array<int, 2>{1, N});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = A.slice(0, tg.y * TM);
    auto sB = B.slice(0, tg.x * TN);
    auto sC = C.slice(tg.x * TN, tg.y * TM);
    op.run(sA, sB, sC);
}
