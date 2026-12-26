#include "balance.hpp"
#include <cstdio>
#include <memory>

using namespace halo;
struct Jobs {
  int experts[balance_tokens * top]{};
  bool dev[balance_tokens * top]{}, peer[balance_tokens * top]{},
      host[balance_tokens * top]{}, fetched[balance_tokens * top]{},
      dropped[balance_tokens * top]{}, reading[balance_tokens * top]{};
};

int main() try {
  auto req = std::make_unique<Request[]>(batch_max);
  auto reply = std::make_unique<BatchReply>();
  for (int n : {1, 4, batch_max}) {
    int rows = 0;
    for (int t = 0; t < n; ++t) {
      req[t].count = n == 1 ? top : t % top + 1;
      for (int j = 0; j < req[t].count; ++j) {
        req[t].weights[j] = (j + 1) / 8.f;
        reply->rows[rows++].fill(float(10 * t + j));
      }
    }
    reply->count = rows;
    reduce_rows(req.get(), n, *reply);
    check(int(reply->count) == n, "wrong sum length");
    for (int t = 0; t < n; ++t) {
      float expected = 0;
      for (int j = 0; j < req[t].count; ++j)
        expected += (10 * t + j) * req[t].weights[j];
      for (float v : reply->rows[t]) check(v == expected, "wrong sum");
    }
  }
  Feedback f;
  for (int i = 0; i < 160; ++i) f.observe(f.cpu_first() ? 2 : 300);
  check(f.offset == -25, "slow CPU");
  for (int i = 0; i < 192; ++i) f.observe(f.cpu_first() ? 200 : 0);
  check(f.offset == 30, "slow Halo");
  for (int i = 0; i < 16; ++i) f.observe(7);
  check(f.offset == 30, "deadband");
  int cases = 0;
  for (int l : {0, 19, 20, 39})
    for (int t : {1, 2, 3, 4, 5, 6, 8, balance_tokens})
      for (int total = 0; total <= t * top; total++)
        for (int cold = 0; cold <= total; cold++)
          for (int dup = 0; dup <= total - cold; dup++) {
            int local = total - cold;
            int pct = t == 1 ? 80 : 70;
            int expected = 0, best = 100000;
            for (int j = 0; j <= dup; ++j) {
              int n = cold + j;
              int cpu = (local - j) * (l < 20 ? 115 : 145);
              int remote =
                  n ? 110 + 14 * (t - 1) + n * (l < 20 ? 80 : 93) + 11 * (n - 1)
                    : 0;
              int score = std::max(cpu, (remote * pct + 99) / 100);
              if (score < best) {
                best = score;
                expected = j;
              }
            }
            Jobs lk;
            Residency flags;
            for (int i = 0; i < total; ++i) {
              lk.experts[i] = total - i;
              lk.dropped[i] = i < cold;
              lk.host[i] = i >= cold;
              flags.flags[l][total - i] = i >= total - dup;
            }
            auto plan = assign(flags, l, t, total, cold, lk);
            check(plan.moved == expected && plan.candidates == dup,
                  "incorrect assignment count");
            for (int j = 0; j < plan.moved; j++)
              check(plan.index[j] == total - dup + j, "route order changed");
            ++cases;
          }
  Jobs lk;
  Residency r;
  r.flags[0].set();
  std::fill_n(lk.host, 12, true);
  lk.dev[0] = lk.peer[1] = lk.fetched[2] = lk.dropped[3] = lk.reading[4] = true;
  lk.host[5] = false;
  auto a = assign(r, 0, 2, 12, 0, lk);
  check(a.candidates == 6 && a.moved > 0 && a.index[0] == 6,
        "ineligible expert moved");
  std::printf("balance: %d cost cases and eligibility passed\n", cases);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
