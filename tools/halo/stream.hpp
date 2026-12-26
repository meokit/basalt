#pragma once
#include <chrono>
#include <cstring>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#ifdef HALO_ZC
#include <thunderbolt-stream.h>
#endif

namespace halo {
#ifdef HALO_ZC
// Each request is one contiguous stream write from the host. The stream
// must fill non-final frames. Only one request is outstanding per link.
struct Ring {
  int fd;
  tbstream_zc_info info{};
  unsigned char *base = nullptr, *gpu = nullptr;
  unsigned tx = 0, inflight = 0, held = 0, first = 0;
  size_t size = 0;
  using Clock = std::chrono::steady_clock;
  Clock::time_point until{};
  unsigned spin = 0;
  static constexpr unsigned page = 4096;
  const bool direct_rx;
  Ring(int f, unsigned spin_us, bool rx) : fd(f), spin(spin_us), direct_rx(rx) {
    check(ioctl(fd, TBSTREAM_ZC_ENABLE) == 0 &&
              ioctl(fd, TBSTREAM_ZC_GET_INFO, &info) == 0,
          "enable stream ring");
    check(info.frame_size == page && info.ring_size >= 1024 &&
              info.tx_pool_offset == 0 &&
              info.rx_pool_offset == size_t(info.ring_size) * page,
          "ring geometry");
    size = info.rx_pool_offset;
    void *p =
        mmap(nullptr, 2 * size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    check(p != MAP_FAILED, "map DMA ring");
    base = static_cast<unsigned char *>(p);
    if (hipHostRegister(base, 2 * size, hipHostRegisterMapped) != hipSuccess) {
      munmap(base, 2 * size);
      throw std::runtime_error("register DMA ring");
    }
    void *dev = nullptr;
    if (hipHostGetDevicePointer(&dev, base, 0) != hipSuccess) {
      (void)hipHostUnregister(base);
      munmap(base, 2 * size);
      throw std::runtime_error("alias DMA ring");
    }
    gpu = static_cast<unsigned char *>(dev);
  }
  ~Ring() {
    (void)hipHostUnregister(base);
    munmap(base, 2 * size);
  }
  bool next(tbstream_zc_event &e) {
    tbstream_zc_reap r{1, 0, reinterpret_cast<uintptr_t>(&e)};
    for (;;) {
      r.flags = spin && Clock::now() < until ? TBSTREAM_ZC_REAP_NONBLOCK : 0;
      int rc = ioctl(fd, TBSTREAM_ZC_REAP, &r);
      if (rc < 0 && errno == EINTR)
        continue;
      if (rc < 0 && errno == EAGAIN && r.flags) {
        __builtin_ia32_pause();
        continue;
      }
      check(rc == 1, "reap DMA completion");
      if (e.type == TBSTREAM_ZC_EV_CLOSE)
        return false;
      if (e.type == TBSTREAM_ZC_EV_RX)
        return true;
      check(e.type == TBSTREAM_ZC_EV_TX_DONE && e.nframes <= inflight,
            "TX completion");
      inflight -= e.nframes;
    }
  }
  const Request *input = nullptr;
  bool receive(Request *r) {
    input = nullptr;
    size_t want = sizeof(Request), got = 0;
    while (got < want) {
      tbstream_zc_event e{};
      if (!next(e)) {
        check(!got, "partial DMA request");
        return false;
      }
      if (!got)
        first = e.first;
      check(e.first == (first + held) % info.ring_size && e.nframes > 0 &&
                e.nframes <= info.ring_size - held &&
                e.bytes <= size_t(e.nframes) * page &&
                e.bytes > size_t(e.nframes - 1) * page,
            "invalid RX frame");
      if (!got) {
        check(e.bytes >= offsetof(Request, x), "short header");
        memcpy(r, base + size + first * page, offsetof(Request, x));
        if (batched(r->reserved)) {
          unsigned n = r->reserved & 255;
          check(n && n <= batch_max, "invalid request count");
          want *= n;
        }
      }
      held += e.nframes;
      got += e.bytes;
      check(got == want || (got < want && got == size_t(held) * page),
            "non-contiguous RX, check stream driver");
    }
    const auto *src = base + size + first * page;
    if (direct_rx && first + held <= info.ring_size && batched(r->reserved) &&
        (r->reserved & ~255u) != batch_fp) {
      for (size_t t = 1; t < want / sizeof(Request); t++)
        memcpy(r + t, src + t * sizeof(Request), offsetof(Request, x));
      input = reinterpret_cast<const Request *>(gpu + size + first * page);
    } else {
      size_t span = std::min(want, size - first * page);
      memcpy(r, src, span);
      if (span < want)
        memcpy(reinterpret_cast<unsigned char *>(r) + span, base + size,
               want - span);
    }
    return true;
  }
  float *output(size_t len) {
    unsigned count = (len + page - 1) / page;
    check(count < info.ring_size && inflight + count < info.ring_size,
          "DMA TX backpressure");
    if (tx + count > info.ring_size)
      return nullptr;
    return reinterpret_cast<float *>(gpu + tx * page +
                                     offsetof(BatchReply, rows));
  }
  void send(const void *ptr, size_t bytes, bool device_rows = false) {
    unsigned frames = (bytes + page - 1) / page;
    check(frames && frames + inflight < info.ring_size, "DMA TX full");
    size_t len = device_rows ? offsetof(BatchReply, rows) : bytes;
    size_t span = std::min(len, size - tx * page);
    memcpy(base + tx * page, ptr, span);
    if (span < len)
      memcpy(base, static_cast<const unsigned char *>(ptr) + span, len - span);
    tbstream_zc_tx submit{frames, unsigned(bytes - (frames - 1) * page), 0, 0};
    check(ioctl(fd, TBSTREAM_ZC_SUBMIT_TX, &submit) == 0 && submit.first == tx,
          "submit DMA");
    inflight += frames;
    tx = (tx + frames) % info.ring_size;
    if (held) {
      check(ioctl(fd, TBSTREAM_ZC_POST_RX, &held) == 0, "release RX");
      held = 0;
    }
    until = Clock::now() + std::chrono::microseconds(spin);
  }
};
__global__ void quantize_dma(const Request *r, block_q8_1 *q) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  quantize_lane(reinterpret_cast<const float *>(&r[i / dim].x)[i % dim], i, q);
}
#endif
} // namespace halo
