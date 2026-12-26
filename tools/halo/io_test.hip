// Offline parity test. Run from a staged model directory. No USB4 endpoint
// needed.
#define HALO_IO_TEST
#include "worker.hip"
#include <cstring>
#include <random>

int main() try {
  setenv("HALO_DIRECT", "1", 1);
  setenv("HALO_PAIRED_GU", "1", 1);
  Worker w(24);
  std::mt19937 rng(9950);
  std::uniform_real_distribution<float> input(-1.f, 1.f);
  auto req = std::make_unique<Request[]>(batch_max);
  auto ref = std::make_unique<BatchReply>();
  int cases = 0, sums = 0, paired_cases = 0;
  for (int layer = 0; layer < layers; ++layer) {
    for (auto mode : {batch_mmq, batch_q8, batch_fp}) {
      for (int pattern : {0, 1, 2})
        for (int n : {1, 2, 3, 4, 8}) {
          int pairs = 0;
          for (int t = 0; t < n; ++t) {
            auto &r = req[t];
            r.model = w.model;
            r.layer = layer;
            r.reserved = mode | n;
            r.clamp = (layer % 2) ? 7.f : 0.f;
            r.count = pattern == 2 ? 3 : (pattern == 0 && t % 2 ? 2 : 1);
            for (int e = 0; e < r.count; ++e) {
              r.ids[e] = pattern == 0 ? (e ? t + 1 : 0) : pairs;
              r.weights[e] = 1.f;
              ++pairs;
            }
            for (int j = 0; j < dim; ++j)
              r.x[j] = float((j + t + layer) % 17 - 8) / 16;
          }
          for (bool direct : {false, true}) {
            w.direct = direct;
            auto &out = direct ? *w.response : *ref;
            if (mode == batch_fp)
              w.batch<false>(req.get(), n, out);
            else
              w.batch<true>(req.get(), n, out);
          }
          if (ref->count != unsigned(pairs) ||
              ref->count != w.response->count ||
              std::memcmp(ref->rows, w.response->rows,
                          ref->count * sizeof(Row))) {
            fprintf(stderr, "mismatch layer=%d mode=%u tokens=%d\n", layer,
                    mode, n);
            return 1;
          }
          if (mode == batch_mmq) {
            for (int t = 0; t < n; ++t) {
              req[t].reserved = batch_sum | n;
              req[t].weights[0] = 0.375f;
              req[t].weights[1] = 0.125f;
              req[t].weights[2] = 0.25f;
            }
            w.batch<true>(req.get(), n, *w.response);
            reduce_rows(req.get(), n, *w.response);
            check(w.response->count == unsigned(n), "sum length");
            int pos = 0;
            for (int t = 0; t < n; ++t) {
              for (int j = 0; j < dim; ++j) {
                double expected = 0;
                for (int e = 0; e < req[t].count; ++e)
                  expected += double(ref->rows[pos + e][j]) * req[t].weights[e];
                const double diff = std::abs(w.response->rows[t][j] - expected);
                check(diff <= 1e-6 * (1 + std::abs(expected)), "MMQ sum mismatch");
              }
              pos += req[t].count;
            }
            ++sums;
          }
          if (mode == batch_mmq && n <= 4) {
            for (int rep = 0; rep < 8; ++rep) {
              for (int t = 0; t < n; ++t) {
                req[t].reserved = batch_mmq | n;
                for (int e = 0; e < req[t].count; ++e) req[t].weights[e] = 1.f;
                for (auto &v : req[t].x) v = input(rng);
              }
              w.paired = false;
              w.batch<true>(req.get(), n, *w.response);
              std::memcpy(ref->rows, w.response->rows, pairs * sizeof(Row));
              w.paired = true;
              w.batch<true>(req.get(), n, *w.response);
              check(!std::memcmp(ref->rows, w.response->rows, pairs * sizeof(Row)),
                    "paired MMQ output mismatch");
              ++paired_cases;
            }
          }
          ++cases;
        }
    }
  }
  printf("randomized MMQ parity passed: %d cases\n", paired_cases);
  printf("weighted MMQ reductions passed: %d cases\n", sums);
  printf("mapped I/O parity passed: %d cases\n", cases);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "parity: %s\n", e.what());
  return 1;
}
