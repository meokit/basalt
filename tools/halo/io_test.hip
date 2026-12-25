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
  int cases = 0;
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
          ++cases;
        }
    }
  }
  printf("mapped I/O parity passed: %d cases\n", cases);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "parity: %s\n", e.what());
  return 1;
}
