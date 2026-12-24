#include "kernel.hpp"
#include <algorithm>
#include <fstream>
#include <list>
#include <sys/stat.h>
#include <vector>
using namespace halo;
static void ck(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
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
struct Worker {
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
    ck(hipMalloc(&x, sizeof(Row)));
    ck(hipMalloc(&hidden, top * ff * sizeof(float)));
    ck(hipMalloc(&y, top * sizeof(Row)));
    fprintf(stderr, "ready %s slots=%zu max_bytes=%lu\n", prop.gcnArchName,
            cache.size(), capacity * cache.size());
  }
  ~Worker() {
    for (auto &s : cache)
      if (s.data)
        (void)hipHostFree(s.data);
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
    ++misses;
    size_t bytes = table[layer].size;
    if (victim->bytes != bytes) {
      if (victim->data) {
        ck(hipHostFree(victim->data));
        victim->data = nullptr;
        allocated -= victim->bytes;
      }
      check(allocated + bytes <= (104ull << 30), "mapped pool exceeds 104 GiB");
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
  void run(const Request &r, Reply &out, Row *rows) {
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
int main(int argc, char **argv) try {
  check(argc == 2 || argc == 3, "usage: halo-worker CACHE_SLOTS [PRELOAD]");
  int slots = std::stoi(argv[1]);
  check(slots >= top && slots <= 10800, "cache slots outside 6..10800");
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
  int fd = open_stream();
  Request r;
  uint64_t calls = 0, misses = 0;
  while (transfer(fd, &r, sizeof(r), false)) {
    Reply out;
    Row rows[top];
    w.run(r, out, rows);
    out.y = rows[0];
    transfer(fd, &out, sizeof(out), true);
    if (r.reserved == separate && r.count > 1)
      transfer(fd, rows + 1, (r.count - 1) * sizeof(Row), true);
    calls++;
    misses += out.misses;
    if (calls % 256 == 0)
      fprintf(stderr, "calls=%lu misses=%lu\n", calls, misses);
  }
  close(fd);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "halo: %s\n", e.what());
  return 1;
}
