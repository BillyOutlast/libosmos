// Inkling-2's multi-sequence step (osmos/ink2/forward.h ink2_step): every run's rows through the layers together - one
// pass of the layer stack a step, whatever its sequences (ink2_forward_passes) - and each sequence's logits the bits
// of stepping it alone: a prompt's read of uneven runs, decode rounds of a token a run, verify-sized rounds of uneven
// runs (past MV_MAX_TOKENS in all: the int8 decode in parts). Mini's reference (looped) and Small's pack (unlooped)
// where they are there; every expert in memory (Mini) and half streamed; int8 on and off. skipped (77) without either model
// or a GPU
extern "C" {
#include "osmos/ink2/forward.h"
#include "osmos/ink2/weights.h"
#include "osmos/model/gguf.h"
}

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "q4x_ref.h"

constexpr const char* kMini = "%s/Models/inkling2-mini/osmos/ink2-mini-00001-of-00002.gguf";
constexpr const char* kSmall = "%s/Models/osmos/osmos-evo-inkling/Inkling-2-Small-UD-IQ1_S-00001-of-00005.gguf";
constexpr uint32_t kRuns = 4;
constexpr uint32_t kPrompt[kRuns] = {23, 9, 31, 4};  // a prompt's read: uneven runs
constexpr uint32_t kVerify[kRuns] = {5, 1, 3, 2};    // a drafted round's: 11 rows, past MV_MAX_TOKENS
constexpr uint32_t kDecodes = 6;                     // rounds of a token a run
constexpr uint32_t kMaxTokens = 128;

static Ink2Forward* forward(const Ink2Weights* w, bool whole, bool no_int8, uint32_t max_ctx = 1024,
                            uint32_t kv_tokens = 4096) {
  uint64_t experts = 0;
  for (int l = 0; l < w->geo.n_layers; l++)
    experts += w->layer[l].exp_gate->bytes + w->layer[l].exp_up->bytes + w->layer[l].exp_down->bytes;
  Ink2Options o = {};
  o.max_ctx = max_ctx, o.max_tokens = kMaxTokens, o.room = whole ? 2 * experts : experts / 2, o.logit_rows = kMaxTokens;
  o.no_int8 = no_int8, o.kv_tokens = kv_tokens;
  char err[OSMOS_ERR] = "";
  Ink2Forward* f = ink2_forward_create(w, &o, err);
  if (!f) std::fprintf(stderr, "  ink2_forward_create: %s\n", err);
  CHECK(f && ink2_forward_whole(f) == whole);
  return f;
}

// one step of runs (seqs[i] the next lens[i] of its tokens): its kept rows' logits, in slot order
static std::vector<float> step(Ink2Forward* f, Ink2Seq* const* seqs, const uint32_t* lens, uint32_t runs,
                               const std::vector<int32_t>& tokens, bool read, uint32_t V) {
  char err[OSMOS_ERR] = "";
  uint32_t total = 0;
  for (uint32_t i = 0; i < runs; i++) total += lens[i];
  ink2_forward_reading(f, read);
  const bool ok = ink2_step(f, seqs, lens, runs, tokens.data(), err);
  ink2_forward_reading(f, false);
  if (!ok) std::fprintf(stderr, "  ink2_step: %s\n", err);
  CHECK(ok);
  return host_of(ink2_logits(f), (size_t) total * V);
}

static void one(const Ink2Weights* w, const char* name, bool whole, bool no_int8) {
  Ink2Forward* f = forward(w, whole, no_int8);
  ink2_forward_kv_shuffle(f, 42);
  const uint32_t V = (uint32_t) w->geo.n_vocab;
  char err[OSMOS_ERR] = "";
  Ink2Seq *alone[kRuns], *together[kRuns];
  for (uint32_t i = 0; i < kRuns; i++) {
    alone[i] = ink2_seq_create(f, err), together[i] = ink2_seq_create(f, err);
    CHECK(alone[i] && together[i]);
  }
  std::mt19937 rng(7);
  std::uniform_int_distribution<int32_t> tok(0, (int32_t) V - 1);
  // a round: each sequence's tokens drawn, stepped alone (one run a step), then together (every run one step)
  auto round = [&](const uint32_t* lens, bool read, const char* what) {
    std::vector<std::vector<int32_t>> own(kRuns);
    std::vector<int32_t> all;
    for (uint32_t i = 0; i < kRuns; i++) {
      for (uint32_t t = 0; t < lens[i]; t++) own[i].push_back(tok(rng));
      all.insert(all.end(), own[i].begin(), own[i].end());
    }
    std::vector<float> want;
    for (uint32_t i = 0; i < kRuns; i++) {
      const std::vector<float> rows = step(f, &alone[i], &lens[i], 1, own[i], read, V);
      want.insert(want.end(), rows.begin(), rows.end());
    }
    const uint64_t passes = ink2_forward_passes(f);
    const std::vector<float> got = step(f, together, lens, kRuns, all, read, V);
    const uint64_t took = ink2_forward_passes(f) - passes;
    if (took != 1)
      std::fprintf(stderr, "  %s, %s: a step of %u runs took %llu passes of the layers, not 1\n", name, what, kRuns,
                   (unsigned long long) took);
    CHECK(took == 1);
    CHECK(got.size() == want.size());
    if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float))) {
      size_t at = 0;
      while (got[at] == want[at]) at++;
      std::fprintf(stderr, "  %s, %s: row %zu's logits not stepping it alone's (%g vs %g)\n", name, what, at / V,
                   got[at], want[at]);
      CHECK(false);
    }
  };
  round(kPrompt, true, "a prompt's read");
  const uint32_t one_each[kRuns] = {1, 1, 1, 1};
  for (uint32_t d = 0; d < kDecodes; d++) round(one_each, false, "a decode round");
  round(kVerify, false, "a verify round");
  round(one_each, false, "a decode after it");
  std::printf("  %s, %s, int8 %s: %u sequences a step - one pass of the layers, each one's logits stepping it alone's "
              "(a prompt of runs %u/%u/%u/%u, %u decode rounds, a verify of %u/%u/%u/%u)\n",
              name, whole ? "every expert in memory" : "half streamed", no_int8 ? "off" : "on", kRuns, kPrompt[0],
              kPrompt[1], kPrompt[2], kPrompt[3], kDecodes + 1, kVerify[0], kVerify[1], kVerify[2], kVerify[3]);
  for (uint32_t i = 0; i < kRuns; i++) ink2_seq_destroy(alone[i]), ink2_seq_destroy(together[i]);
  ink2_forward_destroy(f);
}

struct MemState {
  std::vector<uint8_t> buf;
  size_t off = 0;
};
static bool mem_sink(void* ctx, const void* src, uint64_t n) {
  auto* m = static_cast<MemState*>(ctx);
  const auto* p = static_cast<const uint8_t*>(src);
  m->buf.insert(m->buf.end(), p, p + n);
  return true;
}
static bool mem_source(void* ctx, void* dst, uint64_t n) {
  auto* m = static_cast<MemState*>(ctx);
  if (m->off + n > m->buf.size()) return false;
  std::memcpy(dst, m->buf.data() + m->off, n);
  m->off += n;
  return true;
}

// Paged KV pool lifecycle across the 512-token page boundary: shuffled non-contiguous bit-exactness, tight-pool
// non-breaking refusal, save/load round-trip across page reshuffles, mark_load and rollback page trimming
static void paged_lifecycle(const Ink2Weights* w, const char* name, bool whole) {
  const uint32_t V = (uint32_t) w->geo.n_vocab;
  char err[OSMOS_ERR] = "";
  std::mt19937 rng(220);
  std::uniform_int_distribution<int32_t> tok(0, (int32_t) V - 1);
  std::vector<int32_t> ids(600);
  for (auto& x : ids) x = tok(rng);

  // 1) Cross-page shuffled bit-exactness + save/load + mark_load + rollback page trimming
  Ink2Forward* f = forward(w, whole, false, 1536, 3072);  // 6 pages
  CHECK(ink2_forward_kv_pages(f) == 6 && ink2_forward_kv_used(f) == 0 && ink2_forward_kv_bytes(f) > 0);
  Ink2Seq* ref = ink2_seq_create(f, err);
  CHECK(ref);
  auto feed = [&](Ink2Seq* s, uint32_t from, uint32_t to) -> std::vector<float> {
    std::vector<float> last;
    for (uint32_t at = from; at < to;) {
      const uint32_t n = std::min(kMaxTokens, to - at);
      last = step(f, &s, &n, 1, std::vector<int32_t>(ids.begin() + at, ids.begin() + at + n), n > 1, V);
      at += n;
    }
    return last;
  };
  const auto ref_400 = feed(ref, 0, 400);
  CHECK(ink2_seq_pages(ref) == 1 && ink2_forward_kv_used(f) == 1);
  const auto ref_540 = feed(ref, 400, 540);
  CHECK(ink2_seq_pages(ref) == 2 && ink2_forward_kv_used(f) == 2);
  const auto ref_541 = feed(ref, 540, 541);

  // Shuffled pool: second sequence gets non-contiguous physical pages
  ink2_forward_kv_shuffle(f, 1337);
  Ink2Seq* sh = ink2_seq_create(f, err);
  CHECK(sh);
  const auto sh_400 = feed(sh, 0, 400);
  CHECK(sh_400 == ref_400 && ink2_seq_pages(sh) == 1 && ink2_forward_kv_used(f) == 3);
  std::vector<uint8_t> mark(ink2_seq_mark_bytes(sh));
  CHECK(ink2_seq_mark_save(sh, mark.data(), mark.size(), err));
  const auto sh_540 = feed(sh, 400, 540);
  CHECK(sh_540 == ref_540 && ink2_seq_pages(sh) == 2 && ink2_forward_kv_used(f) == 4);

  // Save/load across shuffled pages
  MemState saved;
  CHECK(ink2_seq_save_to(sh, mem_sink, &saved, err));
  CHECK(saved.buf.size() == ink2_seq_state_bytes(sh));
  ink2_forward_kv_shuffle(f, 9999);
  Ink2Seq* loaded = ink2_seq_create(f, err);
  CHECK(loaded && ink2_seq_load_from(loaded, saved.buf.size(), mem_source, &saved, err));
  CHECK(ink2_seq_position(loaded) == 540 && ink2_seq_pages(loaded) == 2 && ink2_forward_kv_used(f) == 6);
  const auto ld_541 = feed(loaded, 540, 541);
  CHECK(ld_541 == ref_541);
  ink2_seq_destroy(loaded);
  CHECK(ink2_forward_kv_used(f) == 4);

  // mark_load releases tail page (2 -> 1) and reproduces bit-exact continuation
  CHECK(ink2_seq_mark_load(sh, mark.data(), mark.size(), err));
  CHECK(ink2_seq_position(sh) == 400 && ink2_seq_pages(sh) == 1 && ink2_forward_kv_used(f) == 3);
  CHECK(feed(sh, 400, 540) == ref_540);
  CHECK(ink2_seq_pages(sh) == 2 && ink2_forward_kv_used(f) == 4);

  // Rollback across page boundary (510 -> 514 -> rollback 4 -> 510) trims tail page
  CHECK(ink2_seq_reset(sh, err) && ink2_seq_pages(sh) == 0 && ink2_forward_kv_used(f) == 2);
  feed(sh, 0, 510);
  CHECK(ink2_seq_pages(sh) == 1 && ink2_forward_kv_used(f) == 3);
  feed(sh, 510, 514);
  CHECK(ink2_seq_pages(sh) == 2 && ink2_forward_kv_used(f) == 4);
  CHECK(ink2_seq_rollback(sh, 4) && ink2_seq_position(sh) == 510 && ink2_seq_pages(sh) == 1 &&
        ink2_forward_kv_used(f) == 3);

  ink2_seq_destroy(sh), ink2_seq_destroy(ref);
  CHECK(ink2_forward_kv_used(f) == 0);
  ink2_forward_destroy(f);

  // 2) Tight pool (1 page = 512 tokens): non-breaking refusal keeps both sequences healthy
  Ink2Forward* tf = forward(w, whole, false, 1024, 512);
  CHECK(ink2_forward_kv_pages(tf) == 1 && ink2_forward_kv_used(tf) == 0);
  Ink2Seq *a = ink2_seq_create(tf, err), *b = ink2_seq_create(tf, err);
  CHECK(a && b);
  uint32_t n = 16;
  CHECK(ink2_step(tf, &a, &n, 1, ids.data(), err));
  CHECK(ink2_seq_position(a) == 16 && ink2_seq_pages(a) == 1 && ink2_forward_kv_used(tf) == 1);
  // b refused cleanly (0 pages free), remains at pos 0 and healthy
  n = 4;
  CHECK(!ink2_step(tf, &b, &n, 1, ids.data(), err) && ink2_forward_kv_full(tf));
  CHECK(ink2_seq_position(b) == 0 && ink2_seq_pages(b) == 0 && ink2_forward_kv_used(tf) == 1);
  // a advances to 500, then refuses crossing 512 cleanly, remains healthy and finishes to 512
  for (uint32_t at = 16; at < 500;) {
    n = std::min(kMaxTokens, 500 - at);
    CHECK(ink2_step(tf, &a, &n, 1, ids.data() + at, err));
    at += n;
  }
  CHECK(ink2_seq_position(a) == 500 && ink2_seq_pages(a) == 1 && !ink2_forward_kv_full(tf));
  n = 20;
  CHECK(!ink2_step(tf, &a, &n, 1, ids.data() + 500, err) && ink2_forward_kv_full(tf));
  CHECK(ink2_seq_position(a) == 500 && ink2_seq_pages(a) == 1);  // untouched and healthy
  n = 12;
  CHECK(ink2_step(tf, &a, &n, 1, ids.data() + 500, err));
  CHECK(ink2_seq_position(a) == 512 && ink2_seq_pages(a) == 1);
  // resetting a frees the 1 page -> b steps cleanly
  CHECK(ink2_seq_reset(a, err) && ink2_forward_kv_used(tf) == 0);
  n = 4;
  CHECK(ink2_step(tf, &b, &n, 1, ids.data(), err));
  CHECK(ink2_seq_position(b) == 4 && ink2_seq_pages(b) == 1 && ink2_forward_kv_used(tf) == 1);
  ink2_seq_destroy(a), ink2_seq_destroy(b);
  CHECK(ink2_forward_kv_used(tf) == 0);
  ink2_forward_destroy(tf);
  std::printf("  %s: paged KV lifecycle (cross-512 shuffled bit-exact, save/load, mark/rollback trim, tight-pool "
              "non-breaking refusal)\n",
              name);
}

static bool model(const char* fmt, const char* name, bool whole_too) {
  char path[512], gerr[OSMOS_ERR] = "", err[OSMOS_ERR] = "";
  std::snprintf(path, sizeof path, fmt, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (access(path, R_OK)) {
    std::printf("  %s: not here (%s)\n", name, path);
    return false;
  }
  Gguf* m = gguf_create(path, gerr);
  CHECK(m);
  Ink2Weights* w = ink2_weights_create(m, err);
  if (!w) std::fprintf(stderr, "  %s\n", err);
  CHECK(w);
  for (int whole = whole_too; whole >= 0; whole--)
    for (int no_int8 = 0; no_int8 <= 1; no_int8++) one(w, name, whole, no_int8);
  paged_lifecycle(w, name, whole_too);
  ink2_weights_destroy(w);
  gguf_destroy(m);
  return true;
}

int main() {
  std::printf("[test_ink2_batch_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_ink2_batch_gpu] skipped: no GPU\n");
    return 77;
  }
  const bool mini = model(kMini, "Inkling-2-Mini's reference (looped)", true);
  const bool small = model(kSmall, "Inkling-2-Small (unlooped)", false);  // (its experts past the GPU: streamed)
  if (!mini && !small) {
    std::printf("[test_ink2_batch_gpu] skipped: neither model\n");
    return 77;
  }
  std::printf("[test_ink2_batch_gpu] ok\n");
  return 0;
}
