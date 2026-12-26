// Offline parity test. Run from a staged model directory. No USB4 endpoint
// needed.
#define HALO_IO_TEST
#include "worker.hip"
#include <cstring>

int main() try {
  setenv("HALO_DIRECT", "1", 1);
  Worker w(16);
  auto req = std::make_unique<Request[]>(batch_max);
  auto ref = std::make_unique<BatchReply>();
  int cases = 0, sums = 0;
  for (int layer = 0; layer < layers; ++layer) {
    for (auto mode : {batch_mmq, batch_q8, batch_fp}) {
      for (bool unique : {false, true})
        for (int n : {1, 2, 3, 4, 8}) {
          for (int t = 0; t < n; ++t) {
            auto &r = req[t];
            r.model = w.model;
            r.layer = layer;
            r.reserved = mode | n;
            r.clamp = (layer % 2) ? 7.f : 0.f;
            r.count = !unique && t % 2 ? 2 : 1;
            r.ids[0] = unique ? t : 0;
            r.ids[1] = t + 1;
            r.weights[0] = r.weights[1] = 1.f;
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
          if (ref->count != unsigned(unique ? n : n + n / 2) ||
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
          ++cases;
        }
    }
  }
  printf("weighted MMQ reductions passed: %d cases\n", sums);
  printf("mapped I/O parity passed: %d cases\n", cases);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "parity: %s\n", e.what());
  return 1;
}
