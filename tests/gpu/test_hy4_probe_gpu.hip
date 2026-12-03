// Hy4-flash's probe (hy4_forward_probe, OsmosProbe): a calibration's window on the forward - each named step once a
// layer, its size the step's own, where the layer has it (eg_x on an Engram layer, ffn_down_x on a dense one, the
// experts' on a MoE one); a read's experts' tables (route_idx in range, each token's picks apart; route_rows each pick
// its own row; exp_h finite); none of the experts' tables on a decode's math; and the forward's bits the same with a
// probe as without, either math. needs the GGUF (OSMOS_TEST_HY4: its path) whole in GPU memory; skipped (77)
// without.
extern "C" {
#include <fcntl.h>
#include <unistd.h>

#include "osmos/err.h"
#include "osmos/hy4/forward.h"
#include "osmos/model/gguf.h"
}

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "hy4_fixture.h"

constexpr uint32_t kTokens = 96;  // a prompt past one expert tile's rows, short enough to run in seconds

struct Seen {
  std::map<std::pair<std::string, int>, std::vector<uint64_t>> n;  // (step, layer) -> each call's n
  std::map<int, std::vector<int32_t>> idx, rows;                   // a layer's route_idx / route_rows, host copies
  bool finite = true;                                              // every exp_h value
};

static void probe(const char* step, int layer, int index, void* dev, uint64_t n, bool ints, void* arg) {
  Seen* s = (Seen*) arg;
  CHECK(index == -1);
  s->n[{step, layer}].push_back(n);
  const std::string name(step);
  CHECK(ints == (name == "route_idx" || name == "route_rows"));
  if (ints) {
    std::vector<int32_t> h(n);
    CHECK(hipMemcpy(h.data(), dev, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
    (name == "route_idx" ? s->idx : s->rows)[layer] = std::move(h);
  } else if (name == "exp_h") {
    std::vector<float> h(n);
    CHECK(hipMemcpy(h.data(), dev, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (float v : h) s->finite = s->finite && std::isfinite(v);
  }
}

static uint64_t fnv(const void* p, size_t n, uint64_t h) {
  const uint8_t* b = (const uint8_t*) p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

// the prompt in one step (a read, or a decode's math), every row kept: its logits' hash
static uint64_t run(Hy4Forward* f, const std::vector<int32_t>& ids, uint32_t V, bool read, Seen* seen) {
  char err[OSMOS_ERR] = "";
  hy4_forward_probe(f, seen ? probe : nullptr, seen);
  Hy4Seq* s = hy4_seq_create(f, err);
  CHECK(s);
  const uint32_t T = (uint32_t) ids.size();
  Hy4Seq* const seqs[1] = {s};
  const uint32_t lens[1] = {T};
  if (!(read ? hy4_step_read : hy4_step_runs)(f, seqs, lens, 1, ids.data(), err)) std::printf("  refused: %s\n", err);
  CHECK(hy4_seq_position(s) == (int32_t) T);
  hy4_forward_probe(f, nullptr, nullptr);
  uint64_t h = 0xcbf29ce484222325ull;
  std::vector<float> row(V);
  for (uint32_t r = 0; r < T; r++) {
    const float* d = hy4_row_logits(f, r);
    CHECK(d && hipMemcpy(row.data(), d, (size_t) V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    h = fnv(row.data(), (size_t) V * 4, h);
  }
  hy4_seq_destroy(s);
  return h;
}

int main() {
  const char* home = getenv("HOME") ? getenv("HOME") : "";
  char path[512], err[OSMOS_ERR] = "", gerr[OSMOS_ERR] = "";
  std::snprintf(path, sizeof path, "%s", getenv("OSMOS_TEST_HY4") ? getenv("OSMOS_TEST_HY4") : "");
  if (!path[0]) std::snprintf(path, sizeof path, "%s/Models/hy4-flash/Hy4-flash-Q3_K-00001-of-00002.gguf", home);
  int devs = 0;
  Gguf* g = nullptr;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0 || !(g = gguf_create(path, gerr))) {
    std::printf("[test_hy4_probe_gpu] skipped: no GPU or no model (%s)\n", gerr);
    return 77;
  }
  Hy4Weights* w = hy4_weights_create(g, err);
  if (!w) std::printf("  refused: %s\n", err);
  CHECK(w);
  std::vector<int> fds(g->n_files);
  for (int i = 0; i < g->n_files; i++) CHECK((fds[i] = open(g->paths[i], O_RDONLY)) >= 0);
  const Hy4Geometry& G = w->geo;
  const uint32_t T = kTokens, V = (uint32_t) G.n_vocab;
  std::vector<int32_t> ids(T);
  for (uint32_t t = 0; t < T; t++) ids[t] = (int32_t) (1000 + t * 7919 % 50000);
  Hy4Options o = {T, T + 64, T, false};
  o.budget = FIT_BUDGET_NOW;
  Hy4Forward* f = hy4_forward_create(w, fds.data(), &o, err);
  if (!f) std::printf("  refused: %s\n", err);
  CHECK(f);
  std::printf("[test_hy4_probe_gpu] %u ids, %d layers (%d dense), %u logits a row\n", T, G.n_layers, G.n_dense, V);

  const uint32_t D = (uint32_t) G.n_embd, K = (uint32_t) G.n_used, E = (uint32_t) G.n_experts;
  const uint32_t lat = (uint32_t) G.latent, ffe = (uint32_t) G.ff_exp, sh = ffe * (uint32_t) G.n_shexp;
  const uint32_t cols = (uint32_t) ((G.engram_ngram - 1) * G.engram_heads), edim = (uint32_t) G.engram_dim;
  for (int pass = 0; pass < 2; pass++) {
    const bool read = pass == 0;
    const char* math = read ? "read" : "decode's math";
    const uint64_t plain = run(f, ids, V, read, nullptr);
    Seen seen;
    const uint64_t probed = run(f, ids, V, read, &seen);
    CHECK(probed == plain);  // a probe sees, it does not change
    auto once = [&](const char* step, int l, uint64_t n) {
      auto it = seen.n.find({step, l});
      if (it == seen.n.end() || it->second.size() != 1 || it->second[0] != n)
        std::printf("  %s: %s layer %d seen %zu times (n %llu, want %llu)\n", math, step, l,
                    it == seen.n.end() ? (size_t) 0 : it->second.size(),
                    it == seen.n.end() || it->second.empty() ? 0ull : (unsigned long long) it->second[0],
                    (unsigned long long) n);
      CHECK(it != seen.n.end() && it->second.size() == 1 && it->second[0] == n);
    };
    auto never = [&](const char* step, int l) { CHECK(!seen.n.count({step, l})); };
    size_t calls = 0;
    for (auto& [k, v] : seen.n) calls += v.size();
    for (int l = 0; l < G.n_layers; l++) {
      const uint32_t H = (uint32_t) G.n_heads[l];
      once("attn_x", l, (uint64_t) T * D);
      once("q_x", l, (uint64_t) T * G.q_lora);
      once("attn_out_x", l, (uint64_t) T * H * G.v_dim);
      once("ffn_x", l, (uint64_t) T * D);
      if (G.engram[l])
        once("eg_x", l, (uint64_t) T * cols * edim);
      else
        never("eg_x", l);
      if (l < G.n_dense) {
        once("ffn_down_x", l, (uint64_t) T * G.n_ff);
        for (const char* s : {"rin", "routed_up_x", "sh_down_x", "route_idx", "route_rows", "exp_h"}) never(s, l);
        continue;
      }
      never("ffn_down_x", l);
      once("rin", l, (uint64_t) T * lat);
      once("routed_up_x", l, (uint64_t) T * lat);
      once("sh_down_x", l, (uint64_t) T * sh);
      if (!read) {
        for (const char* s : {"route_idx", "route_rows", "exp_h"}) never(s, l);
        continue;
      }
      once("route_idx", l, (uint64_t) T * K);
      once("route_rows", l, (uint64_t) T * K);
      once("exp_h", l, (uint64_t) T * K * ffe);
      const std::vector<int32_t>&idx = seen.idx[l], &rows = seen.rows[l];
      std::vector<int32_t> sorted(rows);
      std::sort(sorted.begin(), sorted.end());
      for (uint32_t q = 0; q < T * K; q++) CHECK(sorted[q] == (int32_t) q);  // each pick its own row
      for (uint32_t t = 0; t < T; t++) {
        std::vector<int32_t> mine(idx.begin() + t * K, idx.begin() + (t + 1) * K);
        for (int32_t e : mine) CHECK(e >= 0 && (uint32_t) e < E);
        std::sort(mine.begin(), mine.end());
        CHECK(std::adjacent_find(mine.begin(), mine.end()) == mine.end());  // a token's picks apart
      }
    }
    once("head_x", -1, (uint64_t) T * D);
    CHECK(seen.finite);
    std::printf("  %s: %zu steps seen, the logits' bits the same with the probe (%016llx)\n", math, calls,
                (unsigned long long) probed);
  }
  hy4_forward_destroy(f);
  hy4_weights_destroy(w);
  for (int fd : fds) close(fd);
  gguf_destroy(g);
  std::printf("[test_hy4_probe_gpu] ok\n");
  return 0;
}
