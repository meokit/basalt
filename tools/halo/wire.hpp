#pragma once
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace halo {
constexpr int dim = 5120, ff = 2304, top = 6, layers = 40, experts = 384;
constexpr uint64_t magic = 0x314f4c4148544242ull;
using Row = std::array<float, dim>;
struct Request {
  uint64_t tag = magic, model = 0, seq = 0;
  int layer = 0, count = 0;
  float clamp = 0;
  int ids[top]{};
  float weights[top]{};
  uint32_t reserved = 0;
  Row x{};
};
constexpr uint32_t separate = 0x484c4f31;
struct Reply {
  uint64_t tag = magic, seq = 0;
  uint32_t misses = 0, reserved = 0;
  Row y{};
};
static_assert(sizeof(Request) == 88 + 4 * dim && sizeof(Reply) == 24 + 4 * dim);

inline void check(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}
inline bool transfer(int fd, void *data, size_t bytes, bool send) {
  auto p = static_cast<char *>(data);
  while (bytes) {
    ssize_t n = send ? write(fd, p, bytes) : read(fd, p, bytes);
    if (n < 0 && errno == EINTR)
      continue;
    if (!n && !send && p == data)
      return false;
    check(n > 0, "stream interrupted");
    bytes -= n;
    p += n;
  }
  return true;
}
inline int open_stream() {
  int fd = open("/dev/tbstream0", O_RDWR | O_CLOEXEC);
  check(fd >= 0, "cannot open tbstream0");
  return fd;
}
inline Reply call(int fd, Request &r) {
  Reply out;
  transfer(fd, &r, sizeof(r), true);
  check(transfer(fd, &out, sizeof(out), false) && out.tag == magic &&
            out.seq == r.seq,
        "invalid response");
  return out;
}
} // namespace halo

namespace halo {
constexpr int batch_max = 32, pairs_max = batch_max * top;
constexpr uint32_t batch_sum = 0x42530000;
constexpr uint32_t batch_mmq = 0x424d0000;
constexpr uint32_t batch_fp = 0x42460000, batch_q8 = 0x42510000;
inline bool batched(uint32_t mode) {
  return (mode & ~255u) == batch_sum || (mode & ~255u) == batch_mmq || (mode & ~255u) == batch_fp ||
         (mode & ~255u) == batch_q8;
}
struct BatchReply {
  uint64_t tag = magic, seq = 0;
  uint32_t misses = 0, count = 0;
  Row rows[pairs_max];
  static size_t bytes(size_t n) {
    check(n > 0 && n <= pairs_max, "response count");
    return 24 + n * sizeof(Row);
  }
};
// Input rows are packed in request order. Each destination precedes
// or aliases its first source, so the reply can be compacted in place.
inline void reduce_rows(const Request *req, int n, BatchReply &out) {
  check(n >= 1 && n <= batch_max && out.count <= pairs_max, "invalid reduction size");
  int src = 0;
  for (int t = 0; t < n; ++t) {
    const auto &r = req[t];
    check(r.count > 0 && r.count <= top && unsigned(src + r.count) <= out.count,
          "invalid reduction range");
    auto &dst = out.rows[t];
    for (int j = 0; j < dim; ++j)
      dst[j] = out.rows[src][j] * r.weights[0];
    for (int e = 1; e < r.count; ++e)
      for (int j = 0; j < dim; ++j)
        dst[j] += out.rows[src + e][j] * r.weights[e];
    src += r.count;
  }
  check(unsigned(src) == out.count, "invalid reduction count");
  out.count = n;
}
static_assert(sizeof(BatchReply) == 24 + pairs_max * sizeof(Row));
} // namespace halo
