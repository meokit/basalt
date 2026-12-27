#pragma once
#include "kernel.hpp"

/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
namespace halo {
static __device__ __forceinline__ float
lds_dot_iq2_xxs_q8_1(const void *__restrict__ vbq,
                     const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                     const int &iqs, const unsigned *tab) {

  const block_iq2_xxs *bq2 = (const block_iq2_xxs *)vbq + kbx;

  const int q2 = get_int_b2(bq2->qs, iqs);
  const uint8_t *aux8 = (const uint8_t *)&q2;
  const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

  int sumi = 0;
#pragma unroll
  for (int k0 = 0; k0 < 8; k0 += 2) {
    const uint2 grid_pos =
        ((const uint2 *)((const uint64_t *)tab))[aux8[k0 / 2]];
    const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

    const int grid0 = signed_grid4(grid_pos.x, signs);
    const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
    sumi = ggml_cuda_dp4a(grid0, u0, sumi);

    const int grid1 = signed_grid4(grid_pos.y, signs >> 4);
    const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
    sumi = ggml_cuda_dp4a(grid1, u1, sumi);
  }

  const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
  sumi = sumi * ls / 8;           // (sumi * scale + sumi / 2) / 4
  const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
  return d * sumi;
}
static __device__ __forceinline__ float
lds_dot_iq2_xs_q8_1(const void *__restrict__ vbq,
                    const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                    const int &iqs, const unsigned *tab) {

  const block_iq2_xs *bq2 = (const block_iq2_xs *)vbq + kbx;

  const int2 q2_packed =
      make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
  const uint16_t *q2 = (const uint16_t *)&q2_packed;
  const int ls0 = bq2->scales[iqs / 2] & 0x0F;
  const int ls1 = bq2->scales[iqs / 2] >> 4;

  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint2 grid_pos =
        ((const uint2 *)((const uint64_t *)tab))[q2[l0 / 2] & 0x1FF];
    const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);

    const int grid_l = signed_grid4(grid_pos.x, signs);
    const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);

    const int grid_h = signed_grid4(grid_pos.y, signs >> 4);
    const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);

    if (l0 < 4) {
      sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
      sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
    } else {
      sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
      sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
    }
  }
  const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
  const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
  return d * sumi;
}
static __device__ __forceinline__ float
lds_dot_iq2_s_q8_1(const void *__restrict__ vbq,
                   const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                   const int &iqs, const unsigned *tab) {

  const block_iq2_s *bq2 = (const block_iq2_s *)vbq + kbx;

  const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
  const uint8_t *qs = (const uint8_t *)&qs_packed;

  const int qh = bq2->qh[iqs / 2];

  const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
  const uint8_t *signs_packed_8 = (const uint8_t *)&signs_packed_32;

  const int ls0 = bq2->scales[iqs / 2] & 0x0F;
  const int ls1 = bq2->scales[iqs / 2] >> 4;

  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int *grid_pos =
        (const int *)(((const uint64_t *)tab) +
                      (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));

    const unsigned signs = signs_packed_8[l0 / 2];

    const int grid_l = signed_grid4(grid_pos[0], signs);
    const int grid_h = signed_grid4(grid_pos[1], signs >> 4);

    const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
    const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);

    if (l0 < 4) {
      sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
      sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
    } else {
      sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
      sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
    }
  }
  const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;

  const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
  return d * sumi;
}
static __device__ __forceinline__ float
lds_dot_iq3_xxs_q8_1(const void *__restrict__ vbq,
                     const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                     const int &iqs, const unsigned *tab) {

  const block_iq3_xxs *bq3 = (const block_iq3_xxs *)vbq + kbx;

  const int2 q3_packed =
      make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
  const uint8_t *q3 = (const uint8_t *)&q3_packed;
  const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);

  int sumi = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int2 grid_pos = make_int2(((const unsigned *)tab)[q3[l0 + 0]],
                                    ((const unsigned *)tab)[q3[l0 + 1]]);
    const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));

    const int grid_l = signed_grid4(grid_pos.x, signs);

    const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);

    const int grid_h = signed_grid4(grid_pos.y, signs >> 4);

    const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);

    sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
    sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
  }

  const int ls = aux32 >> 28;
  sumi = (ls * sumi + sumi / 2) / 2;
  const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
  return d * sumi;
}
static __device__ __forceinline__ float
lds_dot_iq1_s_q8_1(const void *__restrict__ vbq,
                   const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                   const int &iqs, const unsigned *tab) {
  const block_iq1_s *bq1 = (const block_iq1_s *)vbq + kbx;

  const int qs_packed = get_int_b2(bq1->qs, iqs);
  const uint8_t *qs = (const uint8_t *)&qs_packed;

  const int qh = bq1->qh[iqs];

  int sumi = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int grid =
        ((const unsigned *)
             tab)[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];

    const int grid0 = (grid >> 0) & 0x0F0F0F0F;
    const int grid1 = (grid >> 4) & 0x0F0F0F0F;

    const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
    const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

    sumi = ggml_cuda_dp4a(grid0, u0, sumi);
    sumi = ggml_cuda_dp4a(grid1, u1, sumi);
  }

  const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
  const float delta =
      -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
  const float2 ds = __half22float2(bq8_1[iqs].ds);
  return d1q * (ds.x * sumi + ds.y * delta);
}

} // namespace halo
