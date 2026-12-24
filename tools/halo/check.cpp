// Independent GGML CPU reference and transport exerciser for a Basalt v2 pack.
#include "ggml.h"
#include "wire.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <vector>

using namespace halo;
struct Section {
  char name[64];
  uint64_t off, size;
  uint64_t digest[4];
  char pad[16];
};
static_assert(sizeof(Section) == 128);
struct Layout {
  int gu, down;
  uint64_t offset, bytes;
};
struct Pack {
  std::ifstream f;
  Section data{};
  Layout table[layers]{};
  explicit Pack(const char *path) : f(path, std::ios::binary) {
    char head[64];
    f.read(head, sizeof(head));
    check(f && !memcmp(head, "BASALTMF\x02\0\0\0", 12), "not Basalt v2");
    Section s{}, layout{};
    for (int i = 0; i < 511; i++) {
      f.read((char *)&s, sizeof(s));
      if (!strncmp(s.name, "experts", 64))
        data = s;
      if (!strncmp(s.name, "experts.layout", 64))
        layout = s;
    }
    check(data.size && layout.size && layout.size < 65536, "missing sections");
    f.seekg(layout.off);
    std::string text(layout.size, ' ');
    f.read(text.data(), text.size());
    std::istringstream in(text);
    std::string header;
    std::getline(in, header);
    uint64_t end = 0;
    for (int i = 0; i < layers; i++) {
      auto &l = table[i];
      int id;
      check(bool(in >> id >> l.gu >> l.down >> l.offset >> l.bytes) &&
                id == i && l.offset == end && l.bytes <= 16 * 1024 * 1024 &&
                l.gu >= 0 && l.gu < GGML_TYPE_COUNT && l.down >= 0 &&
                l.down < GGML_TYPE_COUNT,
            "layout");
      end += experts * l.bytes;
    }
    check(end == data.size, "size mismatch");
  }
  Row reference(const Request &req) {
    const auto &l = table[req.layer];
    std::vector<uint8_t> buf(l.bytes);
    Row scratch{}, result{};
    float mid[ff];
    for (int e = 0; e < req.count; e++) {
      f.seekg(data.off + l.offset + l.bytes * req.ids[e]);
      check(bool(f.read((char *)buf.data(), buf.size())), "expert read");
      auto matrix = [&](int type, size_t off, int row, int n, const float *x) {
        auto t = ggml_type(type);
        size_t stride = ggml_row_size(t, n);
        auto deq = ggml_get_type_traits(t)->to_float;
        check(deq && off + (row + 1) * stride <= buf.size(), "invalid matrix");
        deq(&buf[off + row * stride], scratch.data(), n);
        double acc = 0;
        for (int j = 0; j < n; j++)
          acc += double(scratch[j]) * x[j];
        return float(acc);
      };
      for (int r = 0; r < ff; r++) {
        float g = matrix(l.gu, 0, r, dim, req.x.data());
        float u = matrix(l.gu, 0, r + ff, dim, req.x.data());
        if (req.clamp > 0) {
          g = std::min(g, req.clamp);
          u = std::clamp(u, -req.clamp, req.clamp);
        }
        mid[r] = g / (1 + std::exp(-g)) * u * req.weights[e];
      }
      size_t off = 2 * ff * ggml_row_size(ggml_type(l.gu), dim);
      for (int j = 0; j < dim; j++)
        result[j] += matrix(l.down, off, j, ff, mid);
    }
    return result;
  }
};
static void check_batch(int fd, uint64_t model) {
  using Clock = std::chrono::steady_clock;
  std::vector<Request> a(batch_max);
  std::vector<Row> serial(pairs_max);
  auto b = std::make_unique<BatchReply>();
  std::mt19937 rng(2981);
  std::normal_distribution<float> gen;
  uint64_t seq = 0;
  int nt = 0, np = 0;
  auto init = [&](int layer, int n) {
    np = 0;
    nt = n;
    for (int i = 0; i < nt; i++) {
      auto &r = a[i];
      r.layer = layer;
      r.model = model;
      r.clamp = layer % 2 ? 0.25f : 0.f;
      r.count = 1 + (i + 2) % top;
      np += r.count;
      for (int j = 0; j < r.count; j++) {
        r.ids[j] = (layer * 7 + i * 2 + j) % experts;
        r.weights[j] = 1;
      }
      for (auto &v : r.x)
        v = gen(rng);
    }
  };
  auto run = [&](uint32_t mode) {
    if (!mode) {
      int pos = 0;
      for (int i = 0; i < nt; i++) {
        auto &r = a[i];
        r.seq = ++seq;
        r.reserved = separate;
        auto reply = call(fd, r);
        serial[pos++] = reply.y;
        if (r.count > 1)
          check(transfer(fd, &serial[pos], (r.count - 1) * sizeof(Row), false),
                "missing rows");
        pos += r.count - 1;
      }
      return;
    }
    ++seq;
    for (int i = 0; i < nt; i++) {
      a[i].reserved = mode | nt;
      a[i].seq = seq;
    }
    transfer(fd, a.data(), sizeof(Request) * nt, true);
    check(transfer(fd, b.get(), BatchReply::bytes(np), false) &&
              b->tag == magic && b->seq == seq && b->count == unsigned(np),
          "batch reply");
  };
  auto parity = [&]() {
    run(batch_q8);
    std::vector<Row> expected(b->rows, b->rows + np);
    run(batch_mmq);
    for (int i = 0; i < np; i++) {
      if (expected[i] != b->rows[i]) {
        double err = 0, den = 0;
        for (int j = 0; j < dim; j++) {
          double ref = expected[i][j], diff = b->rows[i][j] - ref;
          err += diff * diff;
          den += ref * ref;
        }
        fprintf(stderr, "layer %d row %d MMQ mismatch rel %.9g\n", a[0].layer,
                i, sqrt(err / den));
        throw std::runtime_error("MMQ mismatch");
      }
    }
  };
  double worst = 0, err = 0, norm = 0;
  int num = 0;
  for (int l = 0; l < layers; l++) {
    init(l, l == 39 ? batch_max : l % 8 + 1);
    run(0);
    run(batch_fp);
    for (int i = 0; i < np; i++)
      check(serial[i] == b->rows[i], "FP32 batch mismatch");
    parity();
    for (int i = 0; i < np; i++) {
      double e = 0, d = 0;
      for (int j = 0; j < dim; j++) {
        double x = serial[i][j], v = x - b->rows[i][j];
        e += v * v;
        d += x * x;
      }
      check(std::isfinite(e) && d > 0, "nonfinite or empty output");
      worst = std::max(worst, sqrt(e / d));
      err += e;
      norm += d;
      num++;
    }
  }
  printf("FP32 parity %d rows, Q8_1 relL2 %.7g worst %.7g\n", num,
         sqrt(err / norm), worst);
  fflush(stdout);
  check(sqrt(err / norm) < 0.05 && worst < 0.2, "Q8 error outlier");
  for (int l : {0, 1, 2, 10, 20, 25, 35}) {
    init(l, batch_max);
    for (int i = 0; i < nt; i++)
      for (int j = 0; j < a[i].count; j++)
        a[i].ids[j] = j;
    parity();
    for (int i = 0; i < nt; i++)
      for (int j = 0; j < a[i].count; j++)
        a[i].ids[j] = i * top + j;
    parity();
  }
  printf("MMQ rows match Q8 MMVQ, including repeated and distinct experts\n");
  auto measure = [&](int layer, int n, int pattern) {
    parity();
    printf("layer=%d ", layer);

    std::vector<double> t[2];
    for (int i = 0; i < 27; i++)
      for (int k = 0; k < 2; k++) {
        int m = k ^ (i % 2);
        auto start = Clock::now();
        run(m ? batch_mmq : batch_q8);
        if (i >= 2)
          t[m].push_back(
              std::chrono::duration<double, std::micro>(Clock::now() - start)
                  .count());
      }
    for (auto &v : t)
      std::sort(v.begin(), v.end());
    printf("tokens=%d pairs=%d pattern=%d p50_us mmvq=%.1f mmq=%.1f\n", n, np,
           pattern, t[0][12], t[1][12]);
    fflush(stdout);
  };
  // Low overlap: 18 routes, one double and one triple, 15 distinct experts.
  for (int layer : {1, 10, 20, 25, 37}) {
    init(layer, 4);
    for (int i = 0; i < nt; i++) {
      for (int j = 0; j < a[i].count; j++)
        a[i].ids[j] = i * top + j;
      if (i < 3)
        a[i].ids[0] = 0;
      if (i < 2)
        a[i].ids[1] = 1;
    }
    measure(layer, 4, 2);
  }
  for (int n : {1, 4, 8, 16, 32}) {
    init(25, n);
    measure(25, n, 0);
    if (n > 1) {
      for (int i = 0; i < nt; i++)
        for (int j = 0; j < a[i].count; j++)
          a[i].ids[j] = j;
      measure(25, n, 1);
    }
  }
}
int main(int argc, char **argv) try {
  check(argc == 2, "usage: halo-check PACK.basalt");
  Pack pack(argv[1]);
  auto ctx = ggml_init({1024 * 1024, nullptr, true});
  check(ctx, "ggml_init");
  int fd = open_stream();
  if (std::getenv("BASALT_HALO_CHECK_BATCH")) {
    check_batch(fd, pack.data.digest[0]);
    close(fd);
    ggml_free(ctx);
    return 0;
  }
  std::mt19937 rng(1234);
  std::normal_distribution<float> gaussian;
  Request r;
  r.model = pack.data.digest[0];
  int failures = 0;
  Row first{};
  for (int step = 0; step <= layers; ++step) {
    int layer = step % layers;
    r.layer = layer;
    r.count = layer == 39 ? top : 1 + layer % top;
    r.clamp = layer % 2 ? 0.25f : 0.f;
    if (step == layers)
      rng.seed(1234);
    gaussian.reset();
    for (float &v : r.x)
      v = gaussian(rng);
    for (int i = 0; i < top; i++) {
      r.ids[i] = (layer * 13 + i * 71) % experts;
      r.weights[i] = float(i + 1) / 10;
    }
    r.seq++;
    auto out = call(fd, r);
    if (!step)
      first = out.y;
    if (step == layers)
      check(first == out.y, "different output after reloading first expert");
    // Decode needs each unweighted row in its original top-k position.
    Request split = r;
    split.reserved = separate;
    split.seq = ++r.seq;
    std::fill_n(split.weights, top, 1.f);
    auto first_row = call(fd, split);
    check(first_row.reserved == separate, "missing separate rows");
    Row rows[top];
    rows[0] = first_row.y;
    if (r.count > 1)
      check(transfer(fd, rows + 1, (r.count - 1) * sizeof(Row), false),
            "missing row payload");
    for (int e = 0; e < r.count; e++) {
      Request one = r;
      one.seq = ++r.seq;
      one.count = 1;
      one.ids[0] = r.ids[e];
      one.weights[0] = 1;
      check(call(fd, one).y == rows[e], "separate expert row mismatch");
    }
    auto ref = pack.reference(r);
    double err = 0, den = 0;
    for (int j = 0; j < dim; j++) {
      double diff = double(out.y[j]) - ref[j];
      err += diff * diff;
      den += double(ref[j]) * ref[j];
    }
    double rel = sqrt(err / den);
    printf("layer=%d gu=%d down=%d n=%d misses=%u relL2=%.7g\n", layer,
           pack.table[layer].gu, pack.table[layer].down, r.count, out.misses,
           rel);
    if (!(rel < 1e-4))
      failures++;
    fflush(stdout);
  }
  check(!failures, "parity failed");
  using Clock = std::chrono::steady_clock;
  r.layer = 25;
  for (int k = 1; k <= top; k++) {
    r.count = k;
    std::vector<double> times;
    for (int i = 0; i < 110; i++) {
      r.seq++;
      auto start = Clock::now();
      auto out = call(fd, r);
      auto us = std::chrono::duration<double, std::micro>(Clock::now() - start)
                    .count();
      if (i >= 10) {
        check(out.misses == 0, "unexpected eviction");
        times.push_back(us);
      }
    }
    std::sort(times.begin(), times.end());
    printf("experts=%d warm_rtt_us p50=%.1f p95=%.1f\n", k, times[49],
           times[94]);
  }
  close(fd);
  ggml_free(ctx);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "check: %s\n", e.what());
  return 1;
}
