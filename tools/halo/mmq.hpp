#pragma once
#include "mmvq.hpp"

// Expert-major quantized matrix product with token-major output. Preserve
// llama.cpp's per-slice rounding and reduction order (see vecdot.hpp).
namespace halo {
struct Fragment {
  int v[8];
  unsigned scale;
  float d;

  template <int T> __device__ inline void load(const Byte *b, int g) {
    const Byte *q = b + 2;
    d = fp16(b);
    if constexpr (T == 16 || T == 18)
      scale = word(q + (T == 16 ? 8 * g + 4 : 64 + 4 * g));
    if constexpr (T == 17 || T == 22)
      scale = q[(T == 17 ? 64 : 72) + g];
    if constexpr (T == 19) {
      scale = q[32 + 2 * g] + 256 * q[33 + 2 * g];
      d *= ((scale >> 11) & 14) + 1;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int i = g * 4 + j;
      if constexpr (T == 19) {
        unsigned grid = iq1s_grid_gpu[q[i] + 256 * ((scale >> (3 * j)) & 7)];
        v[2 * j] = grid & 0x0f0f0f0f;
        v[2 * j + 1] = (grid >> 4) & 0x0f0f0f0f;
      } else {
        uint64_t grid;
        unsigned signs;
        if constexpr (T == 16 || T == 18) {
          signs = unpack_ksigns(scale >> (7 * j));
          if constexpr (T == 16)
            grid = iq2xxs_grid[q[8 * g + j]];
          else
            grid = uint64_t(iq3xxs_grid[q[2 * i]]) |
                   (uint64_t(iq3xxs_grid[q[2 * i + 1]]) << 32);
        } else if constexpr (T == 17) {
          unsigned a = q[2 * i] + 256 * q[2 * i + 1];
          grid = iq2xs_grid[a & 511];
          signs = unpack_ksigns(a >> 9);
        } else {
          grid = iq2s_grid[q[i] + 256 * ((q[64 + g] >> (2 * j)) & 3)];
          signs = q[32 + i];
        }
        v[2 * j] = signed_grid4(unsigned(grid), signs);
        v[2 * j + 1] = signed_grid4(unsigned(grid >> 32), signs >> 4);
      }
    }
  }

  template <int T> __device__ inline float apply(const block_q8_1 *y) const {
    int a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int u = get_int_b4(y->qs, j);
      if (j < 4)
        a = ggml_cuda_dp4a(v[j], u, a);
      else
        b = ggml_cuda_dp4a(v[j], u, b);
    }
    int s = a + b;
    if constexpr (T == 19) {
      float delta = (scale & 32768) ? -1.f - IQ1S_DELTA : -1.f + IQ1S_DELTA;
      float2 ds = __half22float2(y->ds);
      return d * (ds.x * s + ds.y * delta);
    }
    if constexpr (T == 16)
      s = s * int((scale >> 27) | 1) / 8;
    if constexpr (T == 18)
      s = (int(scale >> 28) * s + s / 2) / 2;
    if constexpr (T == 17 || T == 22)
      s = (a * int(scale & 15) + b * int(scale >> 4) + s / 2) / 4;
    return (d * __low2float(y->ds)) * s;
  }
};

// Four waves per block, each accumulating one row across C token columns.
// A lane unpacks a weight fragment once outside the token loop.
template <int T, int N, int C>
__device__ inline void tile_dot(const Byte *w, const block_q8_1 *x,
                                const int (&col)[C], float (&acc)[C]) {
  int lane = threadIdx.x % 32;
  constexpr int width = T == 10 ? QI2_K : 8;
  int g = lane % width;
  for (int b = lane / width; b < N / 256; b += 32 / width) {
    const Byte *p = w + b * block(T);
    if constexpr (T == 10) {
      const auto *q = reinterpret_cast<const block_q2_K *>(p);
      int v = get_int_b4(q->qs, g);
      const Byte *scales =
          q->scales + (g % QI8_1 / (QI8_1 / 2)) + (g - g % QI8_1);
      auto dm = q->dm;
#pragma unroll
      for (int j = 0; j < C; j++) {
        const auto *y = x + col[j] * (N / 32) + 8 * b + QR2_K * (g / QI8_1);
        int u[QR2_K];
        float d[QR2_K];
#pragma unroll
        for (int k = 0; k < QR2_K; k++) {
          u[k] = get_int_b4(y[k].qs, g % QI8_1);
          d[k] = __low2float(y[k].ds);
        }
        acc[j] += vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, dm, d);
      }
    } else {
      Fragment f;
      f.load<T>(p, g);
#pragma unroll
      for (int j = 0; j < C; j++)
        acc[j] += f.apply<T>(x + col[j] * (N / 32) + b * 8 + g);
    }
  }
#pragma unroll
  for (int s = 16; s; s /= 2)
#pragma unroll
    for (int j = 0; j < C; j++)
      acc[j] += __shfl_down(acc[j], s, 32);
}

template <int T, bool Gate, int C>
__device__ inline void tile_product(const Inputs *in, const Tile &tile,
                                    const block_q8_1 *x, int off, float limit,
                                    float *out) {
  constexpr int N = Gate ? dim : ff, M = Gate ? ff : dim;
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  auto w = in->pairs[tile.pair[0]].weight + off + r * (N / 256) * block(T);
  int cols[C];
#pragma unroll
  for (int j = 0; j < C; j++) {
    int i = tile.pair[j < tile.count ? j : 0];
    cols[j] = Gate ? in->pairs[i].token : i;
  }
  float a[C]{}, b[C]{};
  if constexpr (C == 1)
    a[0] = qdot<T, N>(w, x + cols[0] * (N / 32), threadIdx.x % 32);
  else
    tile_dot<T, N, C>(w, x, cols, a);
  if constexpr (Gate) {
    w += blocks * block(T);
    if constexpr (C == 1)
      b[0] = qdot<T, N>(w, x + cols[0] * (N / 32), threadIdx.x % 32);
    else
      tile_dot<T, N, C>(w, x, cols, b);
  }
  if (threadIdx.x % 32 == 0) {
#pragma unroll
    for (int j = 0; j < C; j++)
      if (j < tile.count) {
        float v = a[j];
        if constexpr (Gate) {
          if (limit > 0) {
            v = fminf(v, limit);
            b[j] = fminf(limit, fmaxf(-limit, b[j]));
          }
          v = v / (1.f + expf(-v)) * b[j];
        }
        out[tile.pair[j] * M + r] = v;
      }
  }
}
template <int T, bool Gate, bool Small>
__global__ void grouped(const Inputs *in, const block_q8_1 *x, int off,
                        float limit, float *out) {
  const Tile &t = in->tiles[blockIdx.y];
  if (t.count == 1)
    tile_product<T, Gate, 1>(in, t, x, off, limit, out);
  else if (t.count == 2)
    tile_product<T, Gate, 2>(in, t, x, off, limit, out);
  else if (t.count == 3)
    tile_product<T, Gate, 3>(in, t, x, off, limit, out);
  else if (Small || t.count <= 4)
    tile_product<T, Gate, 4>(in, t, x, off, limit, out);
  else
    tile_product<T, Gate, 8>(in, t, x, off, limit, out);
}
} // namespace halo
