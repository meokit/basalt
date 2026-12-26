#pragma once
#include "models/deepseek41/pack.hpp"
#ifdef __linux__
#include "../../../tools/halo/balance.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <poll.h>
#include <mutex>
#include <thread>
#endif

namespace basalt::models::deepseek41 {
#ifdef __linux__
// Serialize access to the single point-to-point endpoint. A failed exchange
// poisons it: the next request must never consume a previous reply.
class HaloLink {
  public:
    halo::Feedback feedback[halo::layers][halo::balance_tokens]{};
    uint64_t candidates = 0, moved = 0;
    int fd = -1;
    std::mutex mutex;
    std::string path;
    uint64_t model = 0, seq = 0, misses = 0, total = 0, windows = 0;
    bool poisoned = false;
    halo::Request requests[halo::batch_max];
    halo::BatchReply result;
    uint64_t tokens = 0;
    uint64_t send_ns = 0, recv_ns = 0, copy_ns = 0, bytes_out = 0, bytes_in = 0;
    halo::Reply reply;
    ~HaloLink() {
        if (fd >= 0)
            close(fd);
    }
    void connect(const Pack &pack) {
        halo::check(!poisoned, "restart after failed Halo exchange");
        if (fd >= 0) {
            halo::check(path == pack.file.path(), "Halo model changed");
            return;
        }
        const auto &g = pack.geo;
        halo::check(g.n_embd == halo::dim && g.n_ff_exp == halo::ff && g.n_used == halo::top &&
                        g.n_layers == halo::layers && g.n_expert == halo::experts,
                    "unsupported Halo geometry");
        path = pack.file.path();
        std::ifstream f(path, std::ios::binary);
        char h[128];
        halo::check(f.read(h, 64) && !memcmp(h, "BASALTMF\x02\0\0\0", 12), "Halo needs v2 pack");
        for (int i = 0; i < 511 && f.read(h, 128); i++) {
            if (!strncmp(h, "experts", 64)) {
                memcpy(&model, h + 80, 8);
                break;
            }
        }
        halo::check(model != 0, "missing expert digest");
        fd = open("/dev/tbstream0", O_RDWR | O_NONBLOCK | O_CLOEXEC);
        halo::check(fd >= 0, "cannot open Halo stream");
    }
    void io(void *buf, size_t size, bool send) {
        auto p = static_cast<char *>(buf);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (size) {
            auto n = send ? write(fd, p, size) : read(fd, p, size);
            if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
                const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - std::chrono::steady_clock::now()).count();
                halo::check(left > 0, "Halo timeout");
                pollfd pfd{fd, short(send ? POLLOUT : POLLIN), 0};
                const int r = poll(&pfd, 1, (int) left);
                halo::check(r >= 0, "Halo poll failed");
                continue;
            }
            halo::check(n > 0, "Halo disconnected");
            p += n;
            size -= n;
        }
    }
};
#endif
class HaloRows {
    bool remote_[core::ExpertTier::kMaxK]{};
#ifdef __linux__
    halo::Feedback *feedback_ = nullptr;
    HaloLink *link_ = nullptr;
    std::unique_lock<std::mutex> lock_;
    int row_ = 0, tokens_ = 0;
    int dest_[halo::pairs_max], reply_rows_ = 0;
    uint32_t mode_ = 0;
    const int *index_ = nullptr;
    const int32_t *ids_ = nullptr;
    const float *input_ = nullptr;
    float *output_ = nullptr;
    float weights_[halo::pairs_max];
    bool pending_ = false;
    void submit() {
        int n = 0;
        reply_rows_ = 0;
        while (row_ < tokens_ && n < (mode_ ? halo::batch_max : 1)) {
            int t = row_++;
            auto &r = link_->requests[n];
            r.count = 0;
            for (int j = 0; j < halo::top; j++) {
                int pos = t * halo::top + j;
                if (!remote_[index_ ? index_[pos] : pos])
                    continue;
                const bool sum = mode_ == halo::batch_sum;
                if (!sum || !r.count) dest_[reply_rows_++] = pos;
                r.ids[r.count] = ids_[pos];
                r.weights[r.count] = sum ? weights_[pos] : 1.f;
                if (sum) weights_[pos] = r.count ? 0.f : 1.f;
                ++r.count;
            }
            if (!r.count)
                continue;
            r.layer = link_->requests[0].layer;
            r.clamp = link_->requests[0].clamp;
            r.model = link_->model;
            r.seq = link_->seq + 1;
            memcpy(r.x.data(), input_ + t * halo::dim, sizeof(r.x));
            link_->total += r.count;
            n++;
        }
        if (!n)
            return;
        for (int t = 0; t < n; t++)
            link_->requests[t].reserved = mode_ ? mode_ | uint32_t(n) : halo::separate;
        link_->seq++;
        link_->tokens += n;
        pending_ = true;
        const bool profile = getenv("BASALT_HALO_TIMING") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        link_->io(link_->requests, n * sizeof(halo::Request), true);
        if (profile) {
            const auto t1 = std::chrono::steady_clock::now();
            link_->send_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            link_->bytes_out += n * sizeof(halo::Request);
        }
    }
#endif
  public:
    static int configured_mode() {
#ifdef __linux__
        static const int enabled = [] {
            const char *v = getenv("BASALT_HALO");
            if (v && !strcmp(v, "mmq")) return 4;
            if (v && !strcmp(v, "q8"))
                return 3;
            if (v && !strcmp(v, "batch"))
                return 2;
            return v && !strcmp(v, "1") ? 1 : 0;
        }();
        return enabled;
#else
        return 0;
#endif
    }
    // Lookup and fetch consult the same mask before and after submit.
    // A query must never change an in-flight weighted reply to MMQ.
    bool *mask() { return configured_mode() ? remote_ : nullptr; }
    bool remote(int i) const { return remote_[i]; }
    // A zero-weight lane must still point at a valid, finite row.
    // The tier zero row only exists when lossy routing is enabled.
    int output_row(int pos) const {
#ifdef __linux__
        if (mode_ == halo::batch_sum && weights_[pos] == 0.f) return dest_[0];
#endif
        return pos;
    }
    const float *sum_weights() const {
#ifdef __linux__
        if (mode_ == halo::batch_sum) return weights_;
#endif
        return nullptr;
    }
    bool active() const {
#ifdef __linux__
        return pending_;
#else
        return false;
#endif
    }
    bool start(core::ExpertTier &tier, core::ExpertTier::Lookup &lk, const Pack &pack, int layer, int count,
               int tokens, const int32_t *ids, const int *index, const float *x, float *output, bool sum, std::string &err) {
#ifdef __linux__
        const int enabled = configured_mode();
        if (!enabled) return true;
        mode_ = enabled == 4 ? halo::batch_mmq : enabled == 3 ? halo::batch_q8 : enabled == 2 ? halo::batch_fp : 0;
        static const std::string list = [] {
            const char *path = std::getenv("BASALT_HALO_RESIDENT");
            return std::string(path ? path : "");
        }();
        const bool balance = !list.empty() && mode_ && tokens <= halo::balance_tokens;
        int cold = int(std::count(remote_, remote_ + count, true));
        if (!balance && !cold) return true;
        static HaloLink link;
        link_ = &link;
        lock_ = std::unique_lock<std::mutex>(link.mutex);
        try {
            if (balance && !link.misses) {
                static const halo::Residency resident = [] {
                    halo::Residency r;
                    r.load(list.c_str());
                    return r;
                }();
                static const bool adaptive = [] {
                    const char *v = getenv("BASALT_HALO_ADAPT");
                    return v && !strcmp(v, "1");
                }();
                auto &f = link.feedback[layer][tokens - 1];
                const auto a = halo::assign(resident, layer, tokens, count, cold, lk, adaptive ? f.offset : 0);
                if (adaptive && a.candidates && cold + a.moved) feedback_ = &f;
                link.candidates += a.candidates;
                link.moved += a.moved;
                for (int j = 0; j < a.moved; ++j) {
                    remote_[a.index[j]] = true;
                    tier.assign_external(lk, a.index[j]);
                }
                cold += a.moved;
            }
            if (!cold) {
                lock_.unlock();
                return true;
            }
            link.connect(pack);
            if (sum) {
                for (int t = 0; t < tokens; ++t) {
                    int hits = 0;
                    for (int j = 0; j < halo::top; ++j) {
                        const int pos = t * halo::top + j;
                        hits += remote_[index ? index[pos] : pos];
                    }
                    if (hits > 1) {
                        mode_ = halo::batch_sum;
                        memcpy(weights_, output, tokens * halo::top * sizeof(float));
                        break;
                    }
                }
            }
            link.requests[0].layer = layer;
            link.requests[0].clamp = std::max(0.f, pack.geo.clamp_exp[layer]);
            ids_ = ids;
            index_ = index;
            tokens_ = tokens;
            input_ = x;
            output_ = output;
            ++link.windows;
            submit();
        } catch (const std::exception &e) {
            err = e.what();
            return false;
        }
#endif
        return true;
    }
    template<class Join>
    bool finish_both(bool cpu, Join &join, std::string &err) {
#ifdef __linux__
        if (feedback_ && cpu) {
            using Clock = std::chrono::steady_clock;
            const bool first = feedback_->cpu_first();
            if (first) join.now();
            else if (!finish(err)) return false;
            const auto t = Clock::now();
            if (!first) join.now();
            else if (!finish(err)) return false;
            const int tail = int(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t).count());
            if (!link_->misses) {
                feedback_->observe(tail);
                if (feedback_->samples % 64 == 0)
                    fprintf(stderr, "[halo-adapt] layer=%d tokens=%d samples=%d offset=%d\n",
                            int(link_->requests[0].layer), tokens_, feedback_->samples, feedback_->offset);
            }
            return true;
        }
#endif
        if (!finish(err)) return false;
        if (cpu) join.now();
        return true;
    }
    bool finish(std::string &err) {
#ifdef __linux__
        try {
            while (pending_) {
                auto &l = *link_;
                if (mode_) {
                    auto &result = l.result;
                    const bool profile = getenv("BASALT_HALO_TIMING") != nullptr;
                    const auto r0 = std::chrono::steady_clock::now();
                    l.io(&result, halo::BatchReply::bytes(reply_rows_), false);
                    const auto r1 = std::chrono::steady_clock::now();
                    halo::check(result.tag == halo::magic && result.seq == l.seq && result.count == uint32_t(reply_rows_),
                                "invalid Halo batch");
                    for (int i = 0; i < reply_rows_; i++)
                        memcpy(output_ + dest_[i] * halo::dim, result.rows[i].data(), sizeof(halo::Row));
                    if (profile) {
                        const auto r2 = std::chrono::steady_clock::now();
                        l.recv_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(r1 - r0).count();
                        l.copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(r2 - r1).count();
                        l.bytes_in += halo::BatchReply::bytes(reply_rows_);
                    }
                    l.misses += result.misses;
                } else {
                    auto &r = l.reply;
                    l.io(&r, sizeof(r), false);
                    halo::check(r.tag == halo::magic && r.seq == l.seq && r.reserved == halo::separate,
                                "invalid Halo reply");
                    memcpy(output_ + dest_[0] * halo::dim, r.y.data(), sizeof(r.y));
                    for (int i = 1; i < reply_rows_; i++)
                        l.io(output_ + dest_[i] * halo::dim, sizeof(r.y), false);
                    l.misses += r.misses;
                }
                if (l.seq == 1 || l.seq % 512 == 0) {
                    fprintf(stderr, "[halo] windows=%lu requests=%lu tokens=%lu experts=%lu misses=%lu\n", l.windows,
                            l.seq, l.tokens, l.total, l.misses);
                    if (l.candidates)
                        fprintf(stderr, "[halo-balance] candidates=%lu moved=%lu misses=%lu\n", l.candidates, l.moved, l.misses);
                    if (getenv("BASALT_HALO_TIMING"))
                        fprintf(stderr, "[halo-time] seq=%lu send_ms=%.1f recv_ms=%.1f copy_ms=%.1f out_mib=%.1f in_mib=%.1f avg_pairs=%.2f\n",
                                l.seq, l.send_ns / 1e6, l.recv_ns / 1e6, l.copy_ns / 1e6,
                                l.bytes_out / 1048576.0, l.bytes_in / 1048576.0, l.total / (double) l.seq);
                }
                pending_ = false;
                submit();
            }
        } catch (const std::exception &e) {
            err = e.what();
            return false;
        }
#endif
        return true;
    }
    ~HaloRows() {
#ifdef __linux__
        if (pending_)
            link_->poisoned = true;
#endif
    }
};
} // namespace basalt::models::deepseek41
