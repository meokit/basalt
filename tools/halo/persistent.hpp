#pragma once
#include <hip/hip_cooperative_groups.h>

namespace halo {
// One request at a time. The CPU owns the descriptor until release of seq,
// and must not recycle inputs, output or weights before acquiring done.
struct Command {
  unsigned seq;
  int n, pairs, gu, down, off;
  float limit;
  const Inputs *in;
  block_q8_1 *q;
  float *out;
  alignas(64) unsigned done;
};

__global__ void resident(Command *c) {
  auto grid = cooperative_groups::this_grid();
  __shared__ unsigned ticket;
  unsigned seen = 0;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x, lane = tid % 32;
  while (true) {
    if (!threadIdx.x) {
      unsigned t;
      while ((t = __hip_atomic_load(&c->seq, __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM)) == seen)
        __builtin_amdgcn_s_sleep(8);
      ticket = t;
    }
    __syncthreads();
    seen = ticket;
    if (seen == ~0u)
      return;
    const auto *in = c->in;
    auto *q = c->q;
    auto *hq = q + batch_max * dim / 32;
    for (int i = tid; i < c->n * dim; i += stride)
      quantize_lane(reinterpret_cast<const float *>(in->x)[i], i, q);
    grid.sync();
    // Compute independent rows then quantize in lanes of 32. The separate
    // hidden scratch avoids a second global launch and preserves qdot order.
    float *hidden = reinterpret_cast<float *>(hq + 4 * ff / 32);
    for (int j = tid / 32; j < c->pairs * ff; j += stride / 32) {
      float v;
#define G(T)                                                                   \
  case T:                                                                      \
    v = gu_row<T, true>(in, q, c->limit, j / ff, j % ff, lane);                \
    break
      switch (c->gu) {
        G(16);
        G(19);
        G(22);
      default:
        __builtin_unreachable();
      }
#undef G
      if (!lane)
        hidden[j] = v;
    }
    grid.sync();
    for (int j = tid; j < c->pairs * ff; j += stride)
      quantize_lane(hidden[j], j, hq);
    grid.sync();
    for (int j = tid / 32; j < c->pairs * dim; j += stride / 32) {
      int i = j / dim;
      auto *base = in->pairs[i].weight + c->off;
      float v;
#define D(T)                                                                   \
  case T:                                                                      \
    v = qdot<T, ff>(base + (j % dim) * (ff / 256) * block(T),                  \
                    hq + i * (ff / 32), lane);                                 \
    break
      switch (c->down) {
        D(10);
        D(16);
        D(17);
        D(18);
        D(22);
      default:
        __builtin_unreachable();
      }
#undef D
      if (!lane)
        c->out[j] = v;
    }
    __threadfence_system();
    grid.sync();
    if (!tid)
      __hip_atomic_store(&c->done, seen, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
  }
}
struct Resident {
  Command *cmd = nullptr;
  unsigned seq = 0;
  bool running = false;
  static void ok(hipError_t e) { check(e == hipSuccess, hipGetErrorString(e)); }
  void stop() {
    if (!running)
      return;
    __atomic_store_n(&cmd->seq, ~0u, __ATOMIC_RELEASE);
    ok(hipStreamSynchronize(nullptr));
    running = false;
  }
  ~Resident() {
    stop();
    if (cmd)
      (void)hipHostFree(cmd);
  }
  void execute(const Inputs *in, block_q8_1 *q, float *out, int n, int pairs,
               int gu, int down, int off, float limit) {
    if (!running) {
      if (!cmd)
        ok(hipHostMalloc(&cmd, sizeof(Command),
                         hipHostMallocMapped | hipHostMallocCoherent));
      *cmd = {};
      seq = 0;
      hipDeviceProp_t props{};
      ok(hipGetDeviceProperties(&props, 0));
      check(props.cooperativeLaunch && props.warpSize == 32,
            "requires cooperative wave32");
      int blocks = 0;
      ok(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, resident, 128,
                                                      0));
      check(blocks > 0, "no resident grid");
      int mult = getenv("HALO_GRID") ? atoi(getenv("HALO_GRID")) : 1;
      check(mult >= 1 && mult <= blocks && mult <= 6, "unsafe grid");
      void *args[] = {&cmd};
      ok(hipLaunchCooperativeKernel((void *)resident,
                                    dim3(props.multiProcessorCount * mult),
                                    dim3(128), args, 0, nullptr));
      running = true;
    }
    cmd->in = in;
    cmd->q = q;
    cmd->out = out;
    cmd->n = n;
    cmd->pairs = pairs;
    cmd->gu = gu;
    cmd->down = down;
    cmd->off = off;
    cmd->limit = limit;
    __atomic_store_n(&cmd->seq, ++seq, __ATOMIC_RELEASE);
    for (unsigned waited = 0;
         __atomic_load_n(&cmd->done, __ATOMIC_ACQUIRE) != seq; waited++) {
      if (waited == 100000000) {
        fprintf(stderr, "resident timeout %u\n", seq);
        _Exit(3);
      }
      __builtin_ia32_pause();
    }
    if (seq == ~0u - 1)
      stop();
  }
};
} // namespace halo
