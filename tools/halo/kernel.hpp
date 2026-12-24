#pragma once
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"
#include "vecdot.hpp"
#include "wire.hpp"

namespace halo {
using Byte = unsigned char;
__host__ __device__ constexpr int block(int type) {
  return type == 10   ? 84
         : type == 16 ? 66
         : type == 17 ? 74
         : type == 18 ? 98
         : type == 19 ? 50
         : type == 22 ? 82
                      : 0;
}
constexpr int blocks = dim * ff / 256;
struct Job {
  const Byte *ptr[top];
  float weights[top], limit;
  int count;
};
__device__ inline float fp16(const Byte *p) {
  _Float16 h;
  __builtin_memcpy(&h, p, 2);
  return float(h);
}
__device__ inline unsigned word(const Byte *p) {
  unsigned u;
  __builtin_memcpy(&u, p, 4);
  return u;
}
// Each lane consumes eight adjacent values from a GGML block.
template <int T>
__device__ inline float dot8(const Byte *b, const float *x, int i) {
  int g = i / 4, l = i % 4;
  float acc = 0;
  if constexpr (T == 10) {
    int sc = b[i / 2];
    float scale = fp16(b + 80) * (sc & 15), bias = fp16(b + 82) * (sc >> 4);
    const Byte *q = b + 16 + 32 * (i / 16) + 8 * (i % 4);
#pragma unroll
    for (int j = 0; j < 8; j++)
      acc += x[j] * (scale * ((q[j] >> (2 * (g % 4))) & 3) - bias);
    return acc;
  }
  float d = fp16(b);
  const Byte *q = b + 2;
  if constexpr (T == 19) {
    unsigned h = q[32 + 2 * g] + 256 * q[33 + 2 * g];
    unsigned grid = iq1s_grid_gpu[q[i] + 256 * ((h >> (3 * l)) & 7)];
    float shift = (h & 32768 ? -IQ1S_DELTA : IQ1S_DELTA) - 1.f;
#pragma unroll
    for (int j = 0; j < 8; j++)
      acc += x[j] * (((grid >> (8 * (j % 4) + 4 * (j / 4))) & 15) + shift);
    return acc * d * (2 * ((h >> 12) & 7) + 1);
  }
  unsigned signs = 0;
  uint64_t grid = 0;
  if constexpr (T == 16 || T == 18) {
    unsigned h = word(q + (T == 16 ? 8 * g + 4 : 64 + 4 * g));
    d *= (0.5f + (h >> 28)) * (T == 16 ? 0.25f : 0.5f);
    signs = ksigns_iq2xs[(h >> (7 * l)) & 127];
    if constexpr (T == 16)
      grid = iq2xxs_grid[q[8 * g + l]];
    else
      grid = uint64_t(iq3xxs_grid[q[2 * i]]) |
             (uint64_t(iq3xxs_grid[q[2 * i + 1]]) << 32);
  } else if constexpr (T == 17 || T == 22) {
    d *= (0.5f + ((q[(T == 17 ? 64 : 72) + g] >> (4 * (l / 2))) & 15)) * 0.25f;
    if constexpr (T == 17) {
      unsigned v = q[2 * i] + 256 * q[2 * i + 1];
      grid = iq2xs_grid[v & 511];
      signs = ksigns_iq2xs[v >> 9];
    } else {
      grid = iq2s_grid[q[i] + 256 * ((q[64 + g] >> (2 * l)) & 3)];
      signs = q[32 + i];
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++)
    acc +=
        x[j] * float((grid >> (8 * j)) & 255) * ((signs >> j) & 1 ? -1.f : 1.f);
  return acc * d;
}
template <int T, int N>
__device__ inline float dot(const Byte *p, const float *x, int lane) {
  float sum = 0;
  for (int i = 0; i < N / 256; i++)
    sum += dot8<T>(p + i * block(T), x + 256 * i + lane * 8, lane);
  for (int i = 16; i; i /= 2)
    sum += __shfl_down(sum, i, 32);
  return sum;
}
template <int T>
__global__ void gate_up(Job job, const float *x, float *hidden) {
  int e = blockIdx.y, r = blockIdx.x * 4 + threadIdx.x / 32,
      lane = threadIdx.x % 32;
  const Byte *p = job.ptr[e] + r * (dim / 256) * block(T);
  float g = dot<T, dim>(p, x, lane);
  float u = dot<T, dim>(p + blocks * block(T), x, lane);
  if (!lane) {
    if (job.limit > 0) {
      g = fminf(g, job.limit);
      u = fminf(job.limit, fmaxf(-job.limit, u));
    }
    hidden[e * ff + r] = g / (1.f + expf(-g)) * u * job.weights[e];
  }
}
template <int T>
__global__ void down(Job job, int offset, const float *hidden, float *y) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float sum = 0;
  int start = gridDim.y == 1 ? 0 : blockIdx.y;
  int end = gridDim.y == 1 ? job.count : start + 1;
  for (int e = start; e < end; e++)
    sum += dot<T, ff>(job.ptr[e] + offset + r * (ff / 256) * block(T),
                      hidden + ff * e, lane);
  if (!lane)
    y[start * dim + r] = sum;
}
} // namespace halo
