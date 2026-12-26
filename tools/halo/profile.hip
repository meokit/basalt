// Offline stage timings for the actual worker. No stream endpoint needed.
#include <chrono>
#include <hip/hip_runtime.h>
using Clock = std::chrono::steady_clock;
static hipEvent_t event[6];
static Clock::time_point stamp[6];
static bool detailed;
static void mark(int);
#define HALO_MARK(i) mark(i)
#define HALO_IO_TEST
#include "worker.hip"

static void mark(int i) {
  if (!detailed) return;
  if (i) ck(hipEventRecord(event[i], nullptr));
  stamp[i] = Clock::now();
}
static double us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}
int main(int argc, char **argv) try {
  int reps = argc == 2 ? std::stoi(argv[1]) : 12;
  check(reps > 0 && reps <= 1000, "invalid repeats");
  setenv("HALO_DIRECT", "1", 1);
  const bool rotate = std::getenv("HALO_ROTATE") != nullptr;
  const int slots = rotate ? 32 : 16;
  Worker w(slots);
  for (auto &e : event) ck(hipEventCreate(&e));
  auto req = std::make_unique<Request[]>(4);
  auto storage = std::make_unique<BatchReply>();
  puts("layer,gu,down,n,pairs,unique,direct,events,wall,reduce,prep,h2d,submit,join,input,gate,hidden,proj");
  struct Shape { int n, pairs, unique; };
  for (int l = 0; l < layers; ++l) {
    uint32_t misses = 0;
    for (int e = 0; e < (rotate ? slots : 12); ++e) w.load(l,e,misses);
    for (auto s : {Shape{1,1,1}, {1,2,2}, {1,4,4}, {2,3,3}, {3,5,5},
                   {4,7,7}, {4,7,6}, {4,8,4}, {4,12,12}}) {
      int pos = 0;
      for (int t = 0; t < s.n; ++t) {
        auto &r = req[t];
        r.model = w.model;
        r.layer = l;
        r.reserved = batch_sum | s.n;
        r.clamp = 7.f;
        r.count = s.pairs / s.n + (t < s.pairs % s.n);
        for (int j = 0; j < r.count; ++j) {
          r.ids[j] = pos++ % s.unique;
          r.weights[j] = 0.125f * (j + 1);
        }
        for (int j = 0; j < dim; ++j) r.x[j] = ((j + t + l) % 17 - 8) / 16.f;
      }
      for (int k = -6; k < reps * 4; ++k) {
        const int mode = (k + 8 + l) % 4;
        if (rotate) {
          int i = 0;
          for (int t = 0; t < s.n; ++t)
            for (int j = 0; j < req[t].count; ++j)
              req[t].ids[j] = ((k + 6) * 13 + i++ % s.unique) % slots;
        }
        w.direct = mode & 1;
        detailed = mode & 2;
        auto &out = w.direct ? *w.response : *storage;
        out.misses = 0;
        auto start = Clock::now();
        w.batch<true>(req.get(), s.n, out);
        auto end = Clock::now();
        reduce_rows(req.get(), s.n, out);
        auto done = Clock::now();
        check(!out.misses && std::isfinite(out.rows[0][0]), "bad profile output");
        if (k < 0) continue;
        printf("%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f", l,w.table[l].gu,
               w.table[l].d,s.n,s.pairs,s.unique,int(w.direct),int(detailed),
               us(start,end),us(end,done));
        if (detailed) {
          printf(",%.3f,%.3f,%.3f,%.3f",us(start,stamp[0]),us(stamp[0],stamp[1]),
                 us(stamp[1],stamp[5]),us(stamp[5],end));
          for (int i = 1; i <= 4; ++i) {
            float ms = 0;
            ck(hipEventElapsedTime(&ms,event[i],event[i+1]));
            printf(",%.3f",ms * 1000);
          }
        } else printf(",,,,,,,,");
        puts("");
      }
    }
  }
  for (auto e : event) ck(hipEventDestroy(e));
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr,"profile: %s\n",e.what());
  return 1;
}
