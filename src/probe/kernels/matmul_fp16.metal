// C = A * B for square n x n matrices: half inputs, float accumulation, like
// engine matmuls. Each threadgroup has 4 simdgroups and computes a 64x64 tile.
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

kernel void matmul_fp16(device const half *a [[buffer(0)]],
                        device const half *b [[buffer(1)]],
                        device float *c [[buffer(2)]],
                        constant uint &n [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort simd [[simdgroup_index_in_threadgroup]]) {
  const uint row0 = group.y * 64 + (simd / 2) * 32;
  const uint col0 = group.x * 64 + (simd % 2) * 32;
  simdgroup_float8x8 acc[4][4];
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  for (uint k = 0; k < n; k += 8) {
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[4];
    for (int i = 0; i < 4; i++) {
      simdgroup_load(ma[i], a + (ulong)(row0 + i * 8) * n + k, n);
      simdgroup_load(mb[i], b + (ulong)k * n + col0 + i * 8, n);
    }
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      simdgroup_store(acc[i][j], c + (ulong)(row0 + i * 8) * n + col0 + j * 8, n);
    }
  }
}
