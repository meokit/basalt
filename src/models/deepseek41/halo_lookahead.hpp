#pragma once
#ifdef __linux__
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <vector>

#include <chrono>
#include <immintrin.h>
#include <sched.h>
namespace basalt::kernels {
void pack_lookahead_gate(const float *, float *, void *);
void router_lookahead(const float *, const float *, const float *,
                      const float *, const float *, float, float *, int *,
                      float *, float *, int *, float *, void *);
} // namespace basalt::kernels
namespace basalt::models::deepseek41 {
struct HaloLookahead {
  struct alignas(64) Helper {
    std::atomic<int> busy{0};
    const uint8_t *src = nullptr;
    int size = 0;
  } jobs[4];

  std::thread threads[4];
  float *temp = nullptr, *gate = nullptr;
  int *ids = nullptr, *mapped = nullptr;
  static constexpr int stride = 384 * 1281;
  int prevLayer = -1, oldhint = -1, oldhint2 = -1, prevCpu = -1, candidate = -1,
      size = 0;
  const uint8_t *source = nullptr;
  static void ck(cudaError_t e) {
    if (e != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(e));
  }
  void init(const char *cpus) {
    int core[4];
    char more;
    if (sscanf(cpus, "%d,%d,%d,%d%c", core, core + 1, core + 2, core + 3,
               &more) != 4)
      throw std::runtime_error("expected four lookahead CPU IDs");
    ck(cudaMalloc(&gate, 39 * stride * sizeof(float)));
    ck(cudaMalloc(&temp, 4096));
    ck(cudaHostAlloc(&ids, 128, cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(&mapped, ids, 0));
    for (int i = 0; i < 4; i++) {
      if (core[i] < 0 || core[i] >= CPU_SETSIZE)
        throw std::runtime_error("invalid lookahead CPU");
      threads[i] = std::thread([this, i] {
        auto &w = jobs[i];
        for (;;) {
          w.busy.wait(0);
          if (w.busy.load() == 2)
            return;
          // Demand loads: T0/T1 hints alone did not reliably warm Zen 5.
          for (int off = i * 4096; off < w.size; off += 4 * 4096)
            for (int j = off; j < std::min(w.size, off + 4096); j += 64)
              (void)*(volatile const unsigned char *)(w.src + j);
          w.busy.store(0);
        }
      });
      cpu_set_t affinity;
      CPU_ZERO(&affinity);
      CPU_SET(core[i], &affinity);
      if (pthread_setaffinity_np(threads[i].native_handle(), sizeof(affinity),
                                 &affinity))
        throw std::runtime_error("lookahead affinity failed");
    }
  }
  void wait() {
    for (auto &w : jobs)
      while (w.busy.load())
        _mm_pause();
  }
  ~HaloLookahead() {
    wait();
    for (auto &w : jobs) {
      w.busy.store(2);
      w.busy.notify_one();
    }
    for (auto &t : threads)
      if (t.joinable())
        t.join();
    cudaFree(gate);
    cudaFree(temp);
    if (ids)
      cudaFreeHost(ids);
  }
  void start() {
    if (!source)
      return;
    for (auto &w : jobs) {
      w.src = source;
      w.size = size;
      w.busy.store(1);
      w.busy.notify_one();
    }
    prevCpu = candidate;
    source = nullptr;
  }
  template <class A, class L, class T, class P>
  int plan(A &a, int l, int n, L &lk, T &tier, const P &pack,
           const bool *mask) {
    // Measured microseconds by expert count, cold / warm CPU then Halo.
    constexpr int times[4][7] = {
        {0, 190, 361, 521, 674, 820, 960},
        {0, 118, 283, 449, 605, 750, 890},
        {0, 199, 265, 336, 398, 476, 550},
        {0, 155, 216, 286, 358, 436, 510},
    };
    int h = 0, original = 0;
    bool used = false, saved = false;
    auto &move = a.index;
    int count = a.candidates;
    for (int k = 0; k < n; k++) {
      int e = lk.experts[k];
      if (mask[k]) {
        h++;
        saved |= l == prevLayer && (oldhint == e || oldhint2 == e);
      } else if (lk.host[k] && !lk.dev[k] && !lk.peer[k] && !lk.reading[k] &&
                 !lk.dropped[k] && !lk.fetched[k]) {
        original++;
        used |= prevLayer == l && e == prevCpu;
      }
    }
    if (count) {
      if (used)
        for (int u = 0; u < count; u++)
          if (lk.experts[move[u]] == prevCpu) {
            std::swap(move[u], move[count - 1]);
            break;
          }
      int best = 9999, take = 0;
      for (int v = 0; v <= count; v++) {
        int warm = used && !(v && lk.experts[move[v - 1]] == prevCpu);
        int cpu = times[warm][original - v];
        int halo = times[2 + saved][h + v];
        int cost = std::max(cpu, halo);
        if (cost + 10 < best) {
          best = cost;
          take = v;
        }
      }

      a.moved = take;
    }
    source = nullptr;
    prevCpu = -1;
    prevLayer = -1;
    if (l >= 39)
      return 0;
    int u = 511, v = 511;
    for (int i = 0; i < 6; i++) {
      int e = ids[i];
      if (e < 0 || e >= 384)
        continue;
      auto q = tier.locate(l + 1, e);
      if (q.dev || q.peer)
        continue;
      if (!q.pinned) {
        if (u == 511)
          u = e;
        else if (v == 511)
          v = e;
      } else if (!source) {
        source = tier.pinned_blob(l + 1, e);
        candidate = e;
        size = pack.experts[l + 1].blob_size(e);
      }
    }
    prevLayer = l + 1;
    bool carry = h + a.moved > 0 && h + a.moved < 6 && u < 384;
    oldhint = carry ? u : -1;
    oldhint2 = carry ? v : -1;

    return carry ? 0x5a000000 | (v << 9) | u : 0;
  }
};
} // namespace basalt::models::deepseek41
#endif
