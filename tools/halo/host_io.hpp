#pragma once
#include "wire.hpp"
#include <chrono>
#include <poll.h>
namespace halo {
// Spin only while a response is expected. Fall back to poll for slow
// experts, file reads and disconnected endpoints.
inline void host_io(int fd, void *buf, size_t size, bool send) {
  using Clock = std::chrono::steady_clock;
  static const unsigned spin = []() {
    const char *v = getenv("BASALT_HALO_POLL_US");
    if (!v)
      return 0u;
    char *end = nullptr;
    auto n = strtoul(v, &end, 10);
    check(end != v && !*end && n <= 2000, "invalid BASALT_HALO_POLL_US");
    return unsigned(n);
  }();
  auto p = static_cast<char *>(buf);
  auto start = Clock::now();
  auto deadline = start + std::chrono::seconds(10);
  auto until = start + std::chrono::microseconds(spin);
  while (size) {
    auto n = send ? write(fd, p, size) : read(fd, p, size);
    if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
      auto now = Clock::now();
      if (!send && now < until) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
        continue;
      }
      auto left =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count();
      check(left > 0, "Halo timeout");
      pollfd f{fd, short(send ? POLLOUT : POLLIN), 0};
      int rc = poll(&f, 1, int(left));
      check(rc >= 0 || errno == EINTR, "Halo poll failed");
      continue;
    }
    check(n > 0, "Halo disconnected");
    p += n;
    size -= n;
  }
}
} // namespace halo
