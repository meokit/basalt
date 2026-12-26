#pragma once
#include "kernel.hpp"

// Wave-level MoE MMVQ and Q8_1 quantization adapted from llama.cpp
// ggml-cuda/{mmvq,quantize}.cu at the revision and MIT license in vecdot.hpp.
namespace halo {
struct Pair {
  const Byte *weight;
  int token;
};
constexpr int tile_cols = 8;
struct Tile {
  uint8_t count;
  uint8_t pair[tile_cols];
};
static_assert(pairs_max <= 256);
struct Inputs {
  Tile tiles[pairs_max];
  Pair pairs[pairs_max];
  Row x[batch_max];
};
__device__ inline void quantize_lane(float v, int i, block_q8_1 *out) {
  float m = fabsf(v), s = v;
  for (int j = 16; j; j >>= 1) {
    m = fmaxf(m, __shfl_xor(m, j, 32));
    s += __shfl_xor(s, j, 32);
  }
  float d = m / 127.f;
  auto &b = out[i / 32];
  b.qs[i % 32] = m == 0 ? 0 : int8_t(roundf(v / d));
  if (i % 32 == 0)
    b.ds = make_half2(d, s);
}
__global__ void quantize(const float *x, block_q8_1 *out) {
  int i = blockIdx.x * 128 + threadIdx.x;
  quantize_lane(x[i], i, out);
}
template <int T, int N>
__device__ inline float qdot(const Byte *p, const block_q8_1 *x, int lane) {
  constexpr int qi = T == 10   ? QI2_K
                     : T == 16 ? QI2_XXS
                     : T == 17 ? QI2_XS
                     : T == 18 ? QI3_XXS
                     : T == 19 ? QI1_S
                               : QI2_S;
  constexpr int vdr = T == 10 || T == 19 ? 1 : 2;
  constexpr int width = qi / vdr;
  static_assert(32 % width == 0);
  int slice = vdr * (lane % width);
  float sum = 0;
  for (int b = lane / width; b < N / 256; b += 32 / width) {
    const auto *y = x + b * 8;
    if constexpr (T == 10)
      sum += vec_dot_q2_K_q8_1(p, y, b, slice);
    if constexpr (T == 16)
      sum += vec_dot_iq2_xxs_q8_1(p, y, b, slice);
    if constexpr (T == 17)
      sum += vec_dot_iq2_xs_q8_1(p, y, b, slice);
    if constexpr (T == 18)
      sum += vec_dot_iq3_xxs_q8_1(p, y, b, slice);
    if constexpr (T == 19)
      sum += vec_dot_iq1_s_q8_1(p, y, b, slice);
    if constexpr (T == 22)
      sum += vec_dot_iq2_s_q8_1(p, y, b, slice);
  }
  for (int j = 16; j; j >>= 1)
    sum += __shfl_down(sum, j, 32);
  return sum;
}
// Accumulate both matrices with the same lane mapping and rounding
// order, exposing the common Q8 input to the compiler.
template <int T>
__device__ inline float gu_slice(const Byte *p, const block_q8_1 *x,
                                 int b, int slice) {
  static_assert(T == 16 || T == 19 || T == 22);
  if constexpr (T == 16) return vec_dot_iq2_xxs_q8_1(p, x, b, slice);
  if constexpr (T == 19) return vec_dot_iq1_s_q8_1(p, x, b, slice);
  if constexpr (T == 22) return vec_dot_iq2_s_q8_1(p, x, b, slice);
}
template <int T>
__device__ inline void gu_pair(const Byte *g, const Byte *u,
                               const block_q8_1 *x, int lane,
                               float &a, float &b) {
  constexpr int width = T == 19 ? QI1_S : T == 16 ? QI2_XXS / 2 : QI2_S / 2;
  const int slice = (T == 19 ? 1 : 2) * (lane % width);
  a = b = 0;
  for (int i = lane / width; i < dim / 256; i += 32 / width) {
    const auto *q = x + i * 8;
    a += gu_slice<T>(g, q, i, slice);
    b += gu_slice<T>(u, q, i, slice);
  }
  for (int j = 16; j; j >>= 1) {
    a += __shfl_down(a, j, 32);
    b += __shfl_down(b, j, 32);
  }
}
// One wave per output row. Compact token/expert pairs allow different
// route counts per token and noncontiguous, independently cached weights.
template <int T, bool Q, bool Dual = false>
__device__ inline float gu_row(const Inputs *in, const block_q8_1 *q,
                               float limit, int i, int r, int lane) {
  Pair a = in->pairs[i];
  const Byte *g = a.weight + r * (dim / 256) * block(T);
  const Byte *u = g + blocks * block(T);
  float vg, vu;
  if constexpr (Q) {
    auto x = q + a.token * (dim / 32);
    if constexpr (Dual) gu_pair<T>(g, u, x, lane, vg, vu);
    else {
      vg = qdot<T, dim>(g, x, lane);
      vu = qdot<T, dim>(u, x, lane);
    }
  } else {
    auto x = reinterpret_cast<const float *>(in->x) + a.token * dim;
    vg = dot<T, dim>(g, x, lane);
    vu = dot<T, dim>(u, x, lane);
  }
  if (lane)
    return 0;
  if (limit > 0) {
    vg = fminf(vg, limit);
    vu = fminf(limit, fmaxf(-limit, vu));
  }
  return vg / (1.f + expf(-vg)) * vu;
}
template <int T, bool Q, bool Dual = false>
__global__ void batch_gu(const Inputs *in, const block_q8_1 *q, float limit,
                         float *hidden) {
  const int i = blockIdx.y,
            r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const float v = gu_row<T, Q, Dual>(in, q, limit, i, r, threadIdx.x % 32);
  if (threadIdx.x % 32 == 0)
    hidden[i * ff + r] = v;
}

// Each block owns one full Q8_1 group. Its first wave packs the 32
// SwiGLU results with the same reduction order as the separate kernel.
template <int T, bool Dual = false>
__global__ void fused_gu(const Inputs *in, const block_q8_1 *q, float limit,
                         block_q8_1 *dest) {
  __shared__ float values[32];
  const int lane = threadIdx.x % 32, i = blockIdx.y, base = blockIdx.x * 32;
  for (int j = threadIdx.x / 32; j < 32; j += blockDim.x / 32) {
    float v = gu_row<T, true, Dual>(in, q, limit, i, base + j, lane);
    if (!lane)
      values[j] = v;
  }
  __syncthreads();
  if (threadIdx.x < 32)
    quantize_lane(values[lane], i * ff + base + lane, dest);
}
template <int T, bool Q>
__global__ void batch_down(const Inputs *in, int off, const float *hidden,
                           const block_q8_1 *q, float *out) {
  int i = blockIdx.y, r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32,
      lane = threadIdx.x % 32;
  auto w = in->pairs[i].weight + off + r * (ff / 256) * block(T);
  float v;
  if constexpr (Q)
    v = qdot<T, ff>(w, q + i * (ff / 32), lane);
  else
    v = dot<T, ff>(w, hidden + i * ff, lane);
  if (!lane)
    out[i * dim + r] = v;
}
} // namespace halo
