#define HALO_IO_TEST
#include "worker.hip"
#include <chrono>
#include <cstring>
#include <random>
int main() {
  Worker w(12);
  check(w.direct && !w.paired, "need direct unpaired");
  auto ref = std::make_unique<BatchReply>();
  std::mt19937 rng(42);
  Request r{};
  r.model = w.model;
  r.reserved = batch_mmq | 1;
  r.clamp = 7;
  for (int i = 0; i < 4; i++) {
    r.ids[i] = i;
    r.weights[i] = 1.f;
  }
  for (int l = 0; l < layers; l++) {
    r.layer = l;
    for (int k = 1; k <= 4; k++) {
      r.count = k;
      for (float &v : r.x)
        v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
      w.persist = false;
      w.batch<true>(&r, 1, *w.response);
      *ref = *w.response;
      w.persist = true;
      w.batch<true>(&r, 1, *w.response);
      check(!memcmp(ref->rows, w.response->rows, k * sizeof(Row)),
            "persistent mismatch");
    }
    if (l % 10 == 0)
      fprintf(stderr, "passed layer %d\n", l);
  }
  puts("160 parity cases passed");
  for (int k = 1; k <= 4; k++)
    for (bool p : {false, true, true, false}) {
      r.count = k;
      w.persist = p;
      for (int i = 0; i < 10; i++)
        w.batch<true>(&r, 1, *w.response);
      auto begin = std::chrono::steady_clock::now();
      for (int i = 0; i < 200; i++)
        w.batch<true>(&r, 1, *w.response);
      printf("%d %d %.2f us\n", k, int(p),
             std::chrono::duration<double, std::micro>(
                 std::chrono::steady_clock::now() - begin)
                     .count() /
                 200);
    }
}
