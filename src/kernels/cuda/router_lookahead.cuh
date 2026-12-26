// Included by router.cu to reuse its FP32 reduction and selection order.
namespace basalt::kernels {
__global__ void pack_lookahead_gate_kernel(const float *w, float *dst) {
  int r = blockIdx.x;
  __shared__ float s[256];
  float m = 0;
  for (int i = threadIdx.x; i < 5120; i += 256)
    m = fmaxf(m, fabsf(w[r * 5120 + i]));
  s[threadIdx.x] = m;
  for (int k = 128; k; k /= 2) {
    __syncthreads();
    if (threadIdx.x < k)
      s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + k]);
  }
  __syncthreads();
  float scale = s[0] > 0 ? s[0] / 127.f : 1.f;
  if (!threadIdx.x)
    dst[r] = scale;
  auto q = reinterpret_cast<signed char *>(dst + 384);
  for (int i = threadIdx.x; i < 5120; i += 256)
    q[r * 5120 + i] = (signed char)__float2int_rn(w[r * 5120 + i] / scale);
}
void pack_lookahead_gate(const float *w, float *d, void *stream) {
  pack_lookahead_gate_kernel<<<384, 256, 0, (cudaStream_t)stream>>>(w, d);
}
namespace {
__global__ void __launch_bounds__(256)
    dual_dot(const float *x, const float *g0, const float *g1, float *out0,
             float *out1) {
  __shared__ float red[2][8];
  int row = blockIdx.x;
  float4 w[2][5];
  float scale = g1[row];
#pragma unroll
  for (int j = 0; j < 5; j++) {
    int i = row * 1280 + j * 256 + threadIdx.x;
    w[0][j] = load_w4(g0, i);
    char4 q = reinterpret_cast<const char4 *>(g1 + 384)[i];
    w[1][j] = make_float4(q.x, q.y, q.z, q.w);
  }
  pdl_wait();
  pdl_launch_dependents();
  float sum[2] = {};
#pragma unroll
  for (int j = 0; j < 5; j++) {
    float4 v = load_w4(x, j * 256 + threadIdx.x);
#pragma unroll
    for (int t = 0; t < 2; t++) {
      sum[t] = fmaf(w[t][j].x, v.x, sum[t]);
      sum[t] = fmaf(w[t][j].y, v.y, sum[t]);
      sum[t] = fmaf(w[t][j].z, v.z, sum[t]);
      sum[t] = fmaf(w[t][j].w, v.w, sum[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 2; t++) {
    float value = warp_sum(sum[t]);
    if (!(threadIdx.x % 32))
      red[t][threadIdx.x / 32] = value;
  }
  __syncthreads();
  if (threadIdx.x < 2) {
    float total = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
      total += red[threadIdx.x][i];
    if (threadIdx.x)
      out1[row] = total * scale;
    else
      out0[row] = total;
  }
}
__global__ void dual_select(const float *s0, const float *s1, const float *b0,
                            const float *b1, float scale, int *ids,
                            float *weights, int *pred, float *pw) {
  pdl_wait();
  pdl_launch_dependents();
  __shared__ SelectScratch sh;
  bool n = blockIdx.x != 0;
  router_select_token<false>(n ? s1 : s0, n ? b1 : b0, 384, 6, scale, 0,
                             n ? pred : ids, n ? pw : weights, sh,
                             ResidentTabs{}, 0.f);
}
} // namespace
void router_lookahead(const float *x, const float *g, const float *b,
                      const float *ng, const float *nb, float scale, float *s,
                      int *ids, float *w, float *ns, int *pred, float *pw,
                      void *stream) {
  cudaStream_t st = (cudaStream_t)stream;
  launch_pdl(dual_dot, dim3(384), dim3(256), 0, st, x, g, ng, s, ns);
  launch_pdl(dual_select, dim3(2), dim3(384), 0, st, s, ns, b, nb, scale, ids,
             w, pred, pw);
}
} // namespace basalt::kernels
