#include "host_io.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <vector>
using namespace halo;
int main(int argc, char **argv) try {
  check(argc == 3, "latency PACK output.bin");
  std::ifstream f(argv[1], std::ios::binary);
  std::ofstream out(argv[2], std::ios::binary);
  char h[128];
  uint64_t model = 0;
  f.seekg(64);
  for (int i = 0; i < 511 && f.read(h, sizeof h); ++i)
    if (!strncmp(h, "experts", 64)) {
      memcpy(&model, h + 80, 8);
      break;
    }
  check(model && out, "model or output");
  int fd = open("/dev/tbstream0", O_RDWR | O_NONBLOCK | O_CLOEXEC);
  check(fd >= 0, "open");
  auto b = std::make_unique<BatchReply>();
  Request r[4]{};
  uint64_t seq = 0;
  std::mt19937 rng(42);
  using Clock = std::chrono::steady_clock;
  for (int n : {1, 4})
    for (int k : {1, 2, 4}) {
      std::vector<double> times;
      for (int j = 0; j < 250; j++) {
        ++seq;
        for (int i = 0; i < n; i++) {
          auto &a = r[i];
          a.seq = seq;
          a.layer = 25;
          a.model = model;
          a.reserved = batch_mmq | n;
          a.count = k;
          a.clamp = 7;
          for (int e = 0; e < k; e++) {
            a.ids[e] = i + e;
            a.weights[e] = 1;
          }
          for (float &v : a.x)
            v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
        }
        auto t = Clock::now() + std::chrono::microseconds(450);
        while (Clock::now() < t) {
        }
        auto start = Clock::now();
        host_io(fd, r, n * sizeof(Request), true);
        host_io(fd, b.get(), BatchReply::bytes(n * k), false);
        double us =
            std::chrono::duration<double, std::micro>(Clock::now() - start)
                .count();
        check(b->tag == magic && b->seq == seq && b->count == unsigned(n * k) &&
                  (j < 10 || !b->misses),
              "reply");
        if (j >= 10)
          times.push_back(us);
        if (j % 10 == 0)
          out.write(reinterpret_cast<char *>(b->rows), n * k * sizeof(Row));
      }
      std::sort(times.begin(), times.end());
      printf("tokens=%d experts=%d p50=%.2f p95=%.2f p99=%.2f us\n", n, k,
             times[120], times[228], times[237]);
    }
  close(fd);
  out.close();
  check(bool(out), "output write");
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
