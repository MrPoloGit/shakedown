// Streams `src` into `dst` so the measured time is dominated by memory traffic.
#include <metal_stdlib>
using namespace metal;

kernel void copy_bandwidth(device const float4 *src [[buffer(0)]],
                           device float4 *dst [[buffer(1)]],
                           uint id [[thread_position_in_grid]]) {
  dst[id] = src[id];
}
