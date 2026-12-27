#include "lds.hpp"
#include "mmq.hpp"
#include "persistent.hpp"
#include "stream.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <list>
#include <memory>
#include <new>
#include <sys/stat.h>
#include <vector>
namespace halo {
template <int T> __device__ inline const unsigned *book() {
  if constexpr (T == 16)
    return (const unsigned *)iq2xxs_grid;
  if constexpr (T == 17)
    return (const unsigned *)iq2xs_grid;
  if constexpr (T == 18)
    return (const unsigned *)iq3xxs_grid;
  if constexpr (T == 19)
    return (const unsigned *)iq1s_grid_gpu;
  if constexpr (T == 22)
    return (const unsigned *)iq2s_grid;
  return nullptr;
}
template <int T, int N>
__device__ inline float ldq(const Byte *p, const block_q8_1 *x, int lane,
                            const unsigned *tab) {
  constexpr int stride = T == 19 ? 1 : 2;
  constexpr int width = T == 19   ? QI1_S
                        : T == 16 ? QI2_XXS / 2
                        : T == 17 ? QI2_XS / 2
                        : T == 18 ? QI3_XXS / 2
                                  : QI2_S / 2;
  int j = stride * (lane % width);
  float a = 0;
  for (int b = lane / width; b < N / 256; b += 32 / width) {
    auto y = x + 8 * b;
    if constexpr (T == 16)
      a += lds_dot_iq2_xxs_q8_1(p, y, b, j, tab);
    if constexpr (T == 17)
      a += lds_dot_iq2_xs_q8_1(p, y, b, j, tab);
    if constexpr (T == 18)
      a += lds_dot_iq3_xxs_q8_1(p, y, b, j, tab);
    if constexpr (T == 19)
      a += lds_dot_iq1_s_q8_1(p, y, b, j, tab);
    if constexpr (T == 22)
      a += lds_dot_iq2_s_q8_1(p, y, b, j, tab);
  }
  for (int i = 16; i; i /= 2)
    a += __shfl_down(a, i, 32);
  return a;
}
template <int T, bool GU, int R>
__global__ void expert_lds(const Inputs *in, const block_q8_1 *q, int off,
                           float *out, float limit = 7) {
  constexpr int M = GU ? ff : dim, N = GU ? dim : ff;
  constexpr int words = T == 16 ? 512 : T == 17 ? 1024 : T == 18 ? 256 : 2048;
  __shared__ __align__(8) unsigned tab[words];
  {
    for (int i = threadIdx.x; i < words; i += blockDim.x)
      tab[i] = book<T>()[i];
    __syncthreads();
  }
  int lane = threadIdx.x % 32, i = blockIdx.y;
  auto p = in->pairs[i];
  const Byte *w = p.weight;
  auto x = q + (GU ? p.token : i) * (N / 32);
#pragma unroll
  for (int j = 0; j < R; j++) {
    int r = (blockIdx.x * R + j) * (blockDim.x / 32) + threadIdx.x / 32;
    auto g = w + (GU ? 0 : off) + r * (N / 256) * block(T);
    auto u = g + blocks * block(T);
    float a, b;
    a = ldq<T, N>(g, x, lane, tab);
    if constexpr (GU)
      b = ldq<T, N>(u, x, lane, tab);
    if (!lane) {
      if constexpr (GU) {
        if (limit > 0) {
          a = fminf(a, limit);
          b = fminf(limit, fmaxf(-limit, b));
        }
        a = a / (1.f + expf(-a)) * b;
      }
      out[i * M + r] = a;
    }
  }
}
} // namespace halo
using namespace halo;
static void ck(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
#ifndef HALO_MARK
#define HALO_MARK(i) ((void)0)
#endif
struct Layer {
  int gu, d;
  uint64_t offset, size;
};
struct Slot {
  std::list<int>::iterator order;
  int key = -1;
  size_t bytes = 0;
  Byte *data = nullptr;
  Byte *gpu = nullptr;
};
__global__ void scan(const uint4 *p, int n, unsigned *out) {
  unsigned v = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    uint4 a = p[i];
    v += a.x + a.y + a.z + a.w;
  }
  for (int j = 16; j; j /= 2) {
#ifdef __HIPCC__
    v += __shfl_xor(v, j, 32);
#else
    v += __shfl_xor_sync(~0u, v, j);
#endif
  }
  if (threadIdx.x % 32 == 0)
    out[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = v;
}

struct Worker {
  Resident resident;
#ifdef HALO_ZC
  Ring *ring = nullptr;
  bool tx_direct = false;
#endif
  bool persist =
      getenv("HALO_PERSIST") && std::string(getenv("HALO_PERSIST")) == "1";
  Inputs staging{}, *mapped = nullptr, *alias = nullptr, *gpu_inputs = nullptr;
  BatchReply *response = nullptr, *mapped_response = nullptr;
  // The mapped reply is owned by this worker. The blocking stream write
  // finishes before the next request can overwrite it.
  bool direct = false;
  bool paired = false;
  block_q8_1 *quant = nullptr;
  Layer table[layers]{};
  int fd = -1;
  uint64_t model = 0, capacity = 0, allocated = 0;
  std::array<int, layers * experts> location;
  std::list<int> lru;
  std::vector<Slot> cache;
  float *x = nullptr, *hidden = nullptr, *y = nullptr;
  Worker(unsigned slots) : cache(slots) {
    location.fill(-1);
    for (unsigned i = 0; i < slots; i++)
      cache[i].order = lru.insert(lru.end(), i);
    std::ifstream in("experts.layout");
    std::string line;
    std::getline(in, line);
    check(line.find("# experts v5:") == 0 &&
              line.find("n_expert 384,") != std::string::npos,
          "layout");
    uint64_t end = 0;
    for (int i = 0; i < layers; i++) {
      int id;
      auto &l = table[i];
      check(bool(in >> id >> l.gu >> l.d >> l.offset >> l.size) && id == i &&
                l.offset == end && block(l.gu) && block(l.d) &&
                l.size == uint64_t(block(l.gu) * 2 + block(l.d)) * blocks,
            "bad expert layout");
      end += experts * l.size;
      capacity = std::max(capacity, l.size);
    }
    fd = open("experts", O_RDONLY | O_CLOEXEC);
    struct stat st{};
    check(fd >= 0 && !fstat(fd, &st) && uint64_t(st.st_size) == end,
          "bad expert file");
    std::ifstream digest("experts.id", std::ios::binary);
    check(bool(digest.read((char *)&model, 8)) && model, "missing model id");
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop, 0));
    check(prop.warpSize == 32, "wave32 required");
    const char *mode = std::getenv("HALO_DIRECT");
    // ROCm can append feature flags to the architecture name.
    const std::string arch(prop.gcnArchName);
    direct = mode ? std::string(mode) == "1"
                  : arch.substr(0, arch.find(':')) == "gfx1151";
    const char *pair_mode = std::getenv("HALO_PAIRED_GU");
    paired = direct && pair_mode && std::string(pair_mode) == "1";
    ck(hipMalloc(&x, sizeof(Row)));
    ck(hipMalloc(&hidden, pairs_max * ff * sizeof(float)));
    ck(hipMalloc(&gpu_inputs, sizeof(Inputs)));
    if (direct) {
      ck(hipHostMalloc(&mapped, sizeof(Inputs), hipHostMallocMapped));
      ck(hipHostMalloc(&response, sizeof(BatchReply), hipHostMallocMapped));
      new (mapped) Inputs{};
      new (response) BatchReply{};
      void *ptr = nullptr;
      ck(hipHostGetDevicePointer(&ptr, mapped, 0));
      alias = static_cast<Inputs *>(ptr);
      ck(hipHostGetDevicePointer(&ptr, response, 0));
      mapped_response = static_cast<BatchReply *>(ptr);
    }
    ck(hipMalloc(&quant, (pairs_max * ff + 4 * ff) / 32 * sizeof(block_q8_1)));
    ck(hipMalloc(&y, pairs_max * sizeof(Row)));
    fprintf(stderr, "ready %s slots=%zu max_bytes=%lu direct=%d paired=%d\n", prop.gcnArchName,
            cache.size(), capacity * cache.size(), int(direct), int(paired));
  }
  ~Worker() {
    resident.stop();
    for (auto &s : cache)
      if (s.data)
        (void)hipHostFree(s.data);
    if (mapped)
      (void)hipHostFree(mapped);
    if (response)
      (void)hipHostFree(response);
    (void)hipFree(gpu_inputs);
    (void)hipFree(quant);
    (void)hipFree(x);
    (void)hipFree(hidden);
    (void)hipFree(y);
    close(fd);
  }
  Byte *load(int layer, int id, uint32_t &misses) {
    check(id >= 0 && id < experts, "expert id");
    int key = layer * experts + id;
    int index = location[key];
    if (index < 0)
      index = lru.front();
    Slot *victim = &cache[index];
    lru.splice(lru.end(), lru, victim->order);
    if (victim->key == key)
      return victim->gpu;
    resident.stop();
    ++misses;
    size_t bytes = table[layer].size;
    if (victim->bytes != bytes) {
      if (victim->data) {
        ck(hipHostFree(victim->data));
        victim->data = nullptr;
        allocated -= victim->bytes;
      }
      check(allocated + bytes <= (111ull << 30), "mapped pool exceeds 111 GiB");
      ck(hipHostMalloc(&victim->data, bytes, hipHostMallocMapped));
      victim->bytes = bytes;
      allocated += bytes;
      void *mapped = nullptr;
      ck(hipHostGetDevicePointer(&mapped, victim->data, 0));
      victim->gpu = static_cast<Byte *>(mapped);
    }
    if (victim->key >= 0)
      location[victim->key] = -1;
    auto &l = table[layer];
    size_t n = 0;
    while (n < l.size) {
      ssize_t r =
          pread(fd, victim->data + n, l.size - n, l.offset + id * l.size + n);
      if (r < 0 && errno == EINTR)
        continue;
      check(r > 0, "short expert read");
      n += r;
    }
    victim->key = key;
    location[key] = index;
    return victim->gpu;
  }
  template <bool Q> void batch(const Request *req, int n, BatchReply &out) {
    check(!direct || &out == response, "wrong mapped output");
    Inputs &host = direct ? *mapped : staging;
    Inputs *device = direct ? alias : gpu_inputs;
    float *result = direct ? mapped_response->rows[0].data() : y;
    const auto &first = req[0];
    const auto &l = table[first.layer];
    int off = 2 * blocks * block(l.gu);
    int pairs = 0, tiles = 0, widest = 0;
    const bool sum = (first.reserved & ~255u) == batch_sum;
    const bool group = Q && n > 1 && (sum || (first.reserved & ~255u) == batch_mmq);
    uint8_t index[experts]{};

    for (int t = 0; t < n; t++) {
      const auto &r = req[t];
      check(r.tag == magic && r.model == model && r.seq == first.seq &&
                r.layer == first.layer && r.reserved == first.reserved &&
                r.count >= 1 && r.count <= top && r.clamp == first.clamp &&
                std::isfinite(r.clamp) && r.clamp >= 0,
            "invalid batch");
#ifdef HALO_ZC
      if (!ring || !ring->input)
#endif
        host.x[t] = r.x;
      for (int e = 0; e < r.count; e++) {
        check(sum ? std::isfinite(r.weights[e]) : r.weights[e] == 1.f, "invalid batch weight");
        check(size_t(pairs) < cache.size(), "cache smaller than active batch");
        int id = r.ids[e];
        check(id >= 0 && id < experts, "expert id");
        if (group) {
          if (!index[id] || host.tiles[index[id] - 1].count == tile_cols) {
            index[id] = ++tiles;
            host.tiles[tiles - 1].count = 0;
          }
          Tile &tile = host.tiles[index[id] - 1];
          host.pairs[pairs] = {tile.count ? host.pairs[tile.pair[0]].weight
                                          : load(r.layer, id, out.misses),
                               t};
          tile.pair[tile.count++] = pairs++;
          widest = std::max(widest, int(tile.count));
        } else
          host.pairs[pairs++] = {load(r.layer, id, out.misses), t};
      }
    }
    const bool reuse = group && tiles < pairs;
#ifdef HALO_ZC
    if (ring) {
      float *tx = sum ? nullptr : ring->output(BatchReply::bytes(pairs));
      tx_direct = tx != nullptr;
      if (tx)
        result = tx;
    }
#endif
    if (persist && direct && Q && !reuse && pairs <= 4 && !paired) {
      resident.execute(device, quant, result, n, pairs, l.gu, l.d, off,
                       first.clamp);
      out.count = pairs;
      return;
    }
    resident.stop();
    // The input and output quantizations must not alias within fused_gu.
    const bool fuse = direct && Q && !reuse && pairs <= 4;
    auto *hq = fuse ? quant + pairs_max * ff / 32 : quant;
    static_assert(batch_max * dim <= pairs_max * ff && ff % 32 == 0);
    const int threads = pairs % 2 ? 512 : 256;
    // One wave computes one row. Two waves per block reduce the small
    // decode batch tail on gfx1151. Quantization keeps its own grid.
    const int waves = direct && Q && n <= 4 ? 2 : 4;
    static_assert(ff % 4 == 0 && dim % 4 == 0);
    // Only use LDS when the ungrouped window is large enough to amortize staging.
    const bool use_lds = Q && direct && !reuse && n <= 4 && pairs >= 5 &&
                         (first.layer < 10 || first.layer >= 20);
    HALO_MARK(0);
    if (!direct)
      ck(hipMemcpy(device, &host, offsetof(Inputs, x) + n * sizeof(Row),
                   hipMemcpyHostToDevice));
    HALO_MARK(1);
#ifdef HALO_ZC
    if (ring && ring->input)
      quantize_dma<<<n * dim / 128, 128>>>(ring->input, quant);
    else
#endif
        if constexpr (Q)
      quantize<<<n * dim / 128, 128>>>(
          reinterpret_cast<const float *>(device->x), quant);
    HALO_MARK(2);
#define GU(t)                                                                  \
  case t:                                                                      \
    if (use_lds && !fuse)                                                      \
      expert_lds<t, true, 4><<<dim3(ff / 32, pairs), 256>>>(                   \
          device, quant, 0, hidden, first.clamp);                              \
    else if (fuse && paired)                                                   \
      fused_gu<t, true>                                                        \
          <<<dim3(ff / 32, pairs), threads>>>(device, quant, first.clamp, hq); \
    else if (fuse)                                                             \
      fused_gu<t>                                                              \
          <<<dim3(ff / 32, pairs), threads>>>(device, quant, first.clamp, hq); \
    else if (reuse && widest <= 4)                                             \
      grouped<t, true, true><<<dim3(ff / waves, tiles), waves * 32>>>(         \
          device, quant, 0, first.clamp, hidden);                              \
    else if (reuse)                                                            \
      grouped<t, true, false><<<dim3(ff / waves, tiles), waves * 32>>>(        \
          device, quant, 0, first.clamp, hidden);                              \
    else if (paired && direct && Q && n <= 4)                                  \
      batch_gu<t, Q, true><<<dim3(ff / waves, pairs), waves * 32>>>(           \
          device, quant, first.clamp, hidden);                                 \
    else                                                                       \
      batch_gu<t, Q><<<dim3(ff / waves, pairs), waves * 32>>>(                 \
          device, quant, first.clamp, hidden);                                 \
    break;
    switch (l.gu) {
      GU(16) GU(19) GU(22) default : throw std::runtime_error("gate format");
    }
#undef GU
    ck(hipGetLastError());
    HALO_MARK(3);
    if constexpr (Q)
      if (!fuse)
        quantize<<<pairs * ff / 128, 128>>>(hidden, quant);
    HALO_MARK(4);
#define DOWN(t)                                                                \
  case t:                                                                      \
    if (use_lds && t != 10)                                                    \
      expert_lds<t, false, 8>                                                  \
          <<<dim3(dim / 64, pairs), 256>>>(device, hq, off, result);           \
    else if (reuse && widest <= 4)                                             \
      grouped<t, false, true><<<dim3(dim / waves, tiles), waves * 32>>>(       \
          device, quant, off, 0, result);                                      \
    else if (reuse)                                                            \
      grouped<t, false, false><<<dim3(dim / waves, tiles), waves * 32>>>(      \
          device, quant, off, 0, result);                                      \
    else                                                                       \
      batch_down<t, Q><<<dim3(dim / waves, pairs), waves * 32>>>(              \
          device, off, hidden, hq, result);                                    \
    break;
    switch (l.d) {
      DOWN(10)
      DOWN(16)
      DOWN(17)
      DOWN(18) DOWN(22) default : throw std::runtime_error("down format");
    }
#undef DOWN
    ck(hipGetLastError());
    HALO_MARK(5);
    out.count = pairs;
    if (direct) {
      ck(hipStreamSynchronize(nullptr));
    } else
      ck(hipMemcpy(out.rows, y, pairs * sizeof(Row), hipMemcpyDeviceToHost));
  }
  void run(const Request &r, Reply &out, Row *rows) {
    resident.stop();
    check(r.tag == magic && r.model == model && r.layer >= 0 &&
              r.layer < layers && r.count >= 1 && r.count <= top &&
              std::isfinite(r.clamp) && r.clamp >= 0,
          "bad request");
    check(!r.reserved || r.reserved == separate, "unknown output mode");
    int outputs = r.reserved ? r.count : 1;
    out.reserved = r.reserved;
    Job job{};
    job.count = r.count;
    job.limit = r.clamp;
    out.seq = r.seq;
    for (int i = 0; i < r.count; i++) {
      check(std::isfinite(r.weights[i]), "weight");
      job.ptr[i] = load(r.layer, r.ids[i], out.misses);
      job.weights[i] = r.weights[i];
    }
    const Layer &l = table[r.layer];
    ck(hipMemcpy(x, r.x.data(), sizeof(Row), hipMemcpyHostToDevice));
    int off = 2 * blocks * block(l.gu);
#define GU(t)                                                                  \
  case t:                                                                      \
    gate_up<t><<<dim3(ff / 4, r.count), 128>>>(job, x, hidden);                \
    break;
    switch (l.gu) {
      GU(16) GU(19) GU(22) default : throw std::runtime_error("gate format");
    }
#undef GU
    ck(hipGetLastError());
#define DOWN(t)                                                                \
  case t:                                                                      \
    down<t><<<dim3(dim / 4, outputs), 128>>>(job, off, hidden, y);             \
    break;
    switch (l.d) {
      DOWN(10)
      DOWN(16)
      DOWN(17)
      DOWN(18) DOWN(22) default : throw std::runtime_error("down format");
    }
#undef DOWN
    ck(hipGetLastError());
    ck(hipMemcpy(rows, y, outputs * sizeof(Row), hipMemcpyDeviceToHost));
  }
};
#ifndef HALO_IO_TEST
int main(int argc, char **argv) try {
  check(argc == 2 || argc == 3, "usage: halo-worker CACHE_SLOTS [PRELOAD]");
  int slots = std::stoi(argv[1]);
  check(slots >= top && slots <= 11600, "cache slots outside 6..11600");
  if (const char *spin = std::getenv("HALO_SPIN");
      spin && std::string(spin) == "1")
    ck(hipSetDeviceFlags(hipDeviceScheduleSpin));
  Worker w(slots);
  if (argc == 3) {
    std::ifstream list(argv[2]);
    check(bool(list), "preload open");
    int l, e;
    uint32_t misses = 0;
    while (list >> l) {
      check(bool(list >> e) && l >= 0 && l < layers, "preload layer");
      w.load(l, e, misses);
      if (misses % 1000 == 0)
        fprintf(stderr, "preload %u %.2f GiB\n", misses,
                double(w.allocated) / (1ull << 30));
      check(misses <= unsigned(slots), "preload exceeds slots");
    }
    check(list.eof(), "bad preload list");
    fprintf(stderr, "preloaded %u experts\n", misses);
  }
  int sessions = 1;
  if (const char *value = std::getenv("HALO_SESSIONS"))
    sessions = std::stoi(value);
  check(sessions >= 1 && sessions <= 64, "HALO_SESSIONS outside 1..64");
  for (int session = 0; session < sessions; session++) {
    int fd = open_stream();
    unsigned spin = 0;
    if (const char *v = getenv("HALO_POLL_US"))
      spin = std::min(2000ul, std::stoul(v));
    const char *mode = getenv("HALO_DMA");
    const bool tx_only = mode && std::string(mode) == "tx";
    const bool use_dma = tx_only || (mode && std::string(mode) == "1");
#ifdef HALO_ZC
    unsigned long direct_count = 0;
    std::unique_ptr<Ring> dma;
    if (use_dma) {
      check(w.direct && !w.persist,
            "DMA requires direct worker without resident grid");
      dma = std::make_unique<Ring>(fd, spin, !tx_only);
      fprintf(stderr, "DMA mode=%s\n", mode);
      w.ring = dma.get();
    }
#else
    check(!use_dma,
          "rebuild with worker-dma");
#endif
    fprintf(stderr, "listening session=%d\n", session + 1);
    auto req = std::make_unique<Request[]>(batch_max);
    auto storage = w.direct ? nullptr : std::make_unique<BatchReply>();
    BatchReply *reply = w.direct ? w.response : storage.get();
    Request &r = req[0];
    uint64_t calls = 0, misses = 0;
    uint64_t hist[batch_max + 1][pairs_max + 1]{};
    auto receive = [&]() {
#ifdef HALO_ZC
      if (dma)
        return dma->receive(req.get());
#endif
      if (w.resident.running) {
        pollfd p{fd, POLLIN, 0};
        if (poll(&p, 1, 2) <= 0)
          w.resident.stop();
      }
      if (spin && calls) {
        using Clock = std::chrono::steady_clock;
        auto end = Clock::now() + std::chrono::microseconds(spin);
        pollfd p{fd, POLLIN, 0};
        while (poll(&p, 1, 0) == 0 && Clock::now() < end)
          __builtin_ia32_pause();
      }
      if (!transfer(fd, &r, sizeof(r), false))
        return false;
      const int n = r.reserved & 255;
      if (batched(r.reserved) && n > 1 && n <= batch_max)
        check(transfer(fd, req.get() + 1, (n - 1) * sizeof(Request), false),
              "incomplete batch");
      return true;
    };
    auto send = [&](void *data, size_t bytes, bool rows = false) {
#ifdef HALO_ZC
      if (dma) {
        if (rows && w.tx_direct && ++direct_count % 4096 == 0)
          fprintf(stderr, "DMA direct replies=%lu\n", direct_count);
        dma->send(data, bytes, rows && w.tx_direct);
        return;
      }
#endif
      transfer(fd, data, bytes, true);
    };
    // One checksum per wave keeps the speculative reads observable.
    unsigned *scratch = nullptr;
    ck(hipMalloc(&scratch, 512 * 8 * sizeof(unsigned)));
    while (receive()) {
      if (batched(r.reserved)) {
        int n = r.reserved & 255;
        check(n >= 1 && n <= batch_max && r.layer >= 0 && r.layer < layers,
              "batch bounds");
        reply->seq = r.seq;
        reply->misses = 0;
        if ((r.reserved & ~255u) != batch_fp)
          w.batch<true>(req.get(), n, *reply);
        else
          w.batch<false>(req.get(), n, *reply);
        if ((r.reserved & ~255u) == batch_sum) reduce_rows(req.get(), n, *reply);
        send(reply, BatchReply::bytes(reply->count), true);
        // Only the unused final ID carries a hint. Never fetch a missing slot.
        unsigned hint = n == 1 && r.count < top ? r.ids[top - 1] : 0;
        if ((hint >> 24) == 0x5a && r.layer + 1 < layers) {
          bool first = true;
          auto ready = std::chrono::steady_clock::now() + std::chrono::microseconds(115);
          for (int shift : {0, 9}) {
            int e = (hint >> shift) & 511;
            if (e >= experts) continue;
            int id = w.location[(r.layer + 1) * experts + e];
            if (id < 0) continue;
            if (first) {
              while (std::chrono::steady_clock::now() < ready) __builtin_ia32_pause();
              first = false;
            }
            auto &v = w.cache[id];
            scan<<<512,256>>>((const uint4*)v.gpu, v.bytes / 16, scratch);
            ck(hipGetLastError());
          }
        }
        unsigned char uses[experts]{};
        for (int t = 0; t < n; t++)
          for (int j = 0; j < req[t].count; j++) {
            int e = req[t].ids[j];
            int count = ++uses[e];
            if (count > 1)
              hist[n][count - 1]--;
            hist[n][count]++;
          }
        hist[n][0]++;
        misses += reply->misses;
        calls++;
        if (calls % 256 == 0)
          fprintf(stderr, "batch calls=%lu misses=%lu\n", calls, misses);
        continue;
      }
      Reply out;
      Row rows[top];
      w.run(r, out, rows);
      out.y = rows[0];
      send(&out, sizeof(out));
      if (r.reserved == separate && r.count > 1)
        send(rows + 1, (r.count - 1) * sizeof(Row));
      calls++;
      misses += out.misses;
      if (calls % 256 == 0)
        fprintf(stderr, "calls=%lu misses=%lu\n", calls, misses);
    }
    ck(hipFree(scratch));
    w.resident.stop();
#ifdef HALO_ZC
    w.ring=nullptr;
    dma.reset();
#endif
    close(fd);
    for (int n = 1; n <= batch_max; n++)
      if (hist[n][0]) {
        fprintf(stderr, "reuse session=%d tokens=%d calls=%lu multiplicity",
                session + 1, n, hist[n][0]);
        for (int m = 1; m <= pairs_max; m++)
          if (hist[n][m])
            fprintf(stderr, " %d=%lu", m, hist[n][m]);
        fprintf(stderr, "\n");
      }
    fprintf(stderr, "session=%d calls=%lu misses=%lu\n", session + 1, calls,
            misses);
  }
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "halo: %s\n", e.what());
  return 1;
}
#endif
