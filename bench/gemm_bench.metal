#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct Shape {
    int M, N, K;
};

template <typename TA, typename TB, typename TC, int TM, int TN, int SG, int BDIV, typename PA, typename PB>
inline void mm2d(PA a, PB b, device TC *c, constant Shape &s, uint2 tg) {
    using ext = dextents<int32_t, 2>;
    tensor<device TA, ext, tensor_inline> A(a + tg.y * TM * s.K, ext(s.K, TM), array<int, 2>{1, s.K});
    tensor<device TB, ext, tensor_inline> B(b + tg.x * TN * s.K / BDIV, ext(s.K, TN), array<int, 2>{1, s.K});
    tensor<device TC, ext, tensor_inline> C(c + tg.y * TM * s.N + tg.x * TN, ext(TN, TM), array<int, 2>{1, s.N});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true);
    matmul2d<desc, execution_simdgroups<SG>> op;
    op.run(A, B, C);
}

#define MM2D(NAME, TA, PA, TB, PB, TC, BDIV, TM, TN, SG)                                                      \
    kernel void NAME##_##TM##x##TN##_sg##SG(PA a [[buffer(0)]], PB b [[buffer(1)]], device TC *c [[buffer(2)]], \
                                            constant Shape &s [[buffer(3)]],                                    \
                                            uint2 tg [[threadgroup_position_in_grid]]) {                        \
        mm2d<TA, TB, TC, TM, TN, SG, BDIV>(a, b, c, s, tg);                                                    \
    }

#define MM2D_TILES(NAME, TA, PA, TB, PB, TC, BDIV) \
    MM2D(NAME, TA, PA, TB, PB, TC, BDIV, 64, 32, 4) \
    MM2D(NAME, TA, PA, TB, PB, TC, BDIV, 64, 64, 4) \
    MM2D(NAME, TA, PA, TB, PB, TC, BDIV, 128, 64, 4) \
    MM2D(NAME, TA, PA, TB, PB, TC, BDIV, 128, 128, 8)

MM2D_TILES(mm_f16_f16, half, device half *, half, device half *, float, 1)
MM2D(mm_f16_f16, half, device half *, half, device half *, float, 1, 64, 64, 1)
MM2D(mm_f16_f16, half, device half *, half, device half *, float, 1, 64, 64, 2)
MM2D(mm_f16_f16, half, device half *, half, device half *, float, 1, 64, 64, 8)
MM2D_TILES(mm_bf16_bf16, bfloat, device bfloat *, bfloat, device bfloat *, float, 1)
MM2D_TILES(mm_i8_i8, int8_t, device int8_t *, int8_t, device int8_t *, int32_t, 1)
MM2D_TILES(mm_f16_i8, half, device half *, int8_t, device int8_t *, float, 1)
MM2D_TILES(mm_f16_i4, half, device half *, int4b_format, device uchar *, float, 2)
MM2D_TILES(mm_i8_i4, int8_t, device int8_t *, int4b_format, device uchar *, int32_t, 2)
MM2D_TILES(mm_f16_fp4, half, device half *, metal_fp4_e2m1_format, device uchar *, float, 2)

kernel void sg_f16_f16_64x64_sg4(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                                 device float *c [[buffer(2)]], constant Shape &s [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    int row0 = tg.y * 64 + (sg / 2) * 32;
    int col0 = tg.x * 64 + (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (int k = 0; k < s.K; k += 8) {
        simdgroup_half8x8 ma[4], mb[4];
        for (int i = 0; i < 4; i++) simdgroup_load(ma[i], a + (row0 + i * 8) * s.K + k, s.K);
        for (int j = 0; j < 4; j++) simdgroup_load(mb[j], b + (col0 + j * 8) * s.K + k, s.K, 0, true);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], c + (row0 + i * 8) * s.N + col0 + j * 8, s.N);
}
