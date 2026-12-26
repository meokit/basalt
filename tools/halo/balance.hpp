#pragma once
#include "wire.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <fstream>

namespace halo {
constexpr int balance_tokens = 16;
static_assert(balance_tokens <= batch_max);
// DSX peer.rs minimizes the slower branch, preferring fewer transfers on
// ties. Basalt sends a separate FP32 row per token/expert assignment.
inline int move_count(int layer, int tokens, int local, int cold, int shared,
                      int percent) {
  const int cpu = layer < 20 ? 115 : 145;
  const int gpu = layer < 20 ? 80 : 93;
  int best = 0, best_cost = local * cpu;
  for (int j = 0; j <= shared; ++j) {
    const int n = cold + j;
    const int remote = n ? 110 + (tokens - 1) * 14 + n * gpu + (n - 1) * 11 : 0;
    const int cost = std::max((local - j) * cpu, (remote * percent + 99) / 100);
    if (j == 0 || cost < best_cost) {
      best_cost = cost;
      best = j;
    }
  }
  return best;
}

// Alternate which branch joins first. Only the tail of the second
// branch is evidence of imbalance. Ignore tiny tails and cap outliers.
struct Feedback {
  int samples = 0, offset = 0, sum = 0;
  bool cpu_first() const { return samples % 2 != 0; }
  void observe(int tail_us) {
    const int excess = std::clamp(tail_us - 8, 0, 160);
    sum += cpu_first() ? excess : -excess;
    if (++samples % 16 == 0) {
      offset = std::clamp(offset + std::clamp(sum / 64, -5, 5), -25, 30);
      sum = 0;
    }
  }
};

struct Residency {
  std::array<std::bitset<experts>, layers> flags{};
  void load(const char *path) {
    std::ifstream f(path);
    check(bool(f), "cannot open Halo residency list");
    int layer, id;
    size_t count = 0;
    while (f >> std::ws && !f.eof()) {
      check(bool(f >> layer >> id) && layer >= 0 && layer < layers && id >= 0 &&
                id < experts && !flags[layer][id],
            "invalid Halo residency list");
      flags[layer].set(id);
      ++count;
    }
    check(count && f.eof(), "empty or unreadable Halo residency list");
  }
};
// Indices refer to the tier's unique expert list. The wire builder expands
// them back to the original token order, including repeated experts.
struct Assignment {
  std::array<int, balance_tokens * top> index{};
  int candidates = 0, moved = 0;
};

template <class Lookup>
Assignment assign(const Residency &resident, int layer, int tokens, int count,
                  int cold, const Lookup &lk, int offset = 0) {
  check(layer >= 0 && layer < layers && tokens >= 1 && tokens <= balance_tokens &&
            count >= 0 && count <= tokens * top,
        "invalid Halo balance geometry");
  Assignment a;
  int local = 0;
  for (int i = 0; i < count; ++i) {
    if (lk.dropped[i] || lk.dev[i] || lk.peer[i] || !lk.host[i] ||
        lk.reading[i] || lk.fetched[i])
      continue;
    ++local;
    const int e = lk.experts[i];
    if (e >= 0 && e < experts && resident.flags[layer][e])
      a.index[a.candidates++] = i;
  }
  a.moved = move_count(layer, tokens, local, cold, a.candidates,
                       (tokens == 1 ? 80 : 70) + offset);
  return a;
}
} // namespace halo
