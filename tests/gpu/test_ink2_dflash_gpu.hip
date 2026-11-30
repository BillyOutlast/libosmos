// Inkling-2-Mini with DFlash2 (osmos/q4x/dflash.h via osmos/ink2/forward.h):
//   - refuses creating Ink2Forward with both mtp and dflash set
//   - refuses seeding after another sequence's step or after load, accepts after own step
//   - loaded sequence drafts cleanly from empty context (anchor alone)
//   - greedy drafted == plain bit-for-bit with real acceptance > 1 token/round
//   - sampled (T=1.0, shipped pack default) drafted == plain bit-for-bit
//   - S=2 concurrent drafted == S=1 plain bit-for-bit
// Needs gfx1151 + Inkling-2-Mini + ink2-mini-dflash2-q8.gguf; skipped (77) without them.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/ink2/forward.h"
#include "osmos/ink2/mtp.h"
#include "osmos/ink2/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"
#include "osmos/run/engine.h"
}

#include "test_fit.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t kCtx = 4096, kStep = 512, kGen = 48;
constexpr uint64_t kBudget = 60ull << 30;
static char g_err[OSMOS_ERR] = "";

static int32_t read_prompt(Osmos* e, OsmosSeq* s, const std::vector<int32_t>& p, const OsmosSampling* samp, uint64_t pos0) {
  std::vector<OsmosSeq*> ss(p.size(), s);
  CHECK(oseq_prompt(s, (uint32_t) p.size()) && osmos_read(e, ss.data(), p.data(), (uint32_t) p.size(), g_err));
  int32_t y = -1;
  if (samp) {
    CHECK(osmos_sample_batch(e, (uint32_t) p.size() - 1, 1, samp, pos0 + p.size(), &y, g_err));
  } else {
    CHECK(osmos_greedy(e, (uint32_t) p.size() - 1, 1, &y, g_err));
  }
  return y;
}

static std::vector<int32_t> run_plain(Osmos* e, const std::vector<int32_t>& p, const OsmosSampling* samp) {
  OsmosSeq* s = oseq_create(e, g_err);
  CHECK(s);
  std::vector<int32_t> out = {read_prompt(e, s, p, samp, 0)};
  while (out.size() < kGen) {
    int32_t y = out.back();
    const uint64_t pos = (uint64_t) oseq_position(s) + 1;
    CHECK(osmos_batch(e, &s, &y, 1, g_err));
    if (samp)
      CHECK(osmos_sample_batch(e, 0, 1, samp, pos, &y, g_err));
    else
      CHECK(osmos_greedy(e, 0, 1, &y, g_err));
    out.push_back(y);
  }
  oseq_destroy(s);
  return out;
}

static std::vector<int32_t> run_drafted(Osmos* e, const std::vector<int32_t>& p, const OsmosSampling* samp,
                                        int* drafted_out, int* accepted_out, int* rounds_out) {
  OsmosSeq* s = oseq_create(e, g_err);
  CHECK(s);
  std::vector<int32_t> out = {read_prompt(e, s, p, samp, 0)};
  CHECK(oseq_seed(s, 0, (int32_t) p.size(), g_err));
  int drafted = 0, accepted = 0, rounds = 0;
  while (out.size() < kGen) {
    int32_t d[OSMOS_MAX_BLOCK], toks[OSMOS_MAX_BLOCK + 1], pk[OSMOS_MAX_BLOCK + 1];
    float cf[OSMOS_MAX_BLOCK];
    const int k = oseq_draft(s, out.back(), OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, d, cf, g_err);
    CHECK(k >= 0);
    const int32_t pos = oseq_position(s);
    toks[0] = out.back();
    for (int i = 0; i < k; i++) toks[i + 1] = d[i];
    std::vector<OsmosSeq*> ss(k + 1, s);
    CHECK(osmos_batch(e, ss.data(), toks, (uint32_t) k + 1, g_err));
    if (samp) {
      CHECK(osmos_sample_batch(e, 0, (uint32_t) k + 1, samp, (uint64_t) pos + 1, pk, g_err));
    } else {
      CHECK(osmos_greedy(e, 0, (uint32_t) k + 1, pk, g_err));
    }
    int keep = 1;
    while (keep <= k && d[keep - 1] == pk[keep - 1]) keep++;
    for (int i = 0; i < keep - 1; i++) out.push_back(d[i]);
    out.push_back(pk[keep - 1]);
    CHECK(oseq_rollback(s, (uint32_t) (k + 1 - keep)) && oseq_seed(s, pos, pos + keep, g_err));
    drafted += k, accepted += keep - 1, rounds++;
  }
  out.resize(kGen);
  oseq_destroy(s);
  *drafted_out = drafted, *accepted_out = accepted, *rounds_out = rounds;
  return out;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_ink2_dflash_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_ink2_dflash_gpu] skipped: no GPU\n"), 77;
  const char* home = std::getenv("HOME");
  const std::string h = home ? home : "";
  const std::string dir = std::getenv("OSMOS_INK2_MINI") ? std::getenv("OSMOS_INK2_MINI") : h + "/Models/inkling2-mini/osmos";
  const std::string model = dir + "/ink2-mini-00001-of-00002.gguf";
  const std::string dflash = dir + "/ink2-mini-dflash2-q8.gguf";
  const std::string mtp = dir + "/ink2-mini-mtp-q8.gguf";
  if (access(model.c_str(), R_OK) || access(dflash.c_str(), R_OK)) {
    std::printf("[test_ink2_dflash_gpu] skipped: model or dflash2 GGUF missing\n");
    return 77;
  }

  // Mutual exclusion check: Ink2Forward refuses both mtp and dflash set
  if (access(mtp.c_str(), R_OK) == 0) {
    Gguf* mg = gguf_create(model.c_str(), g_err);
    Ink2Weights* w = mg ? ink2_weights_create(mg, g_err) : nullptr;
    Gguf* dg = gguf_create(dflash.c_str(), g_err);
    Gguf* tg = gguf_create(mtp.c_str(), g_err);
    CHECK(mg && w && dg && tg);
    const Q4xDflashTarget dt = {w->geo.n_embd, (int) w->output->dims[1], w->geo.n_slots, w->geo.n_vocab, true};
    Q4xDflash* df = q4x_dflash_create_for(dg, &dt, g_err);
    Ink2Mtp* mp = ink2_mtp_create(tg, w, g_err);
    CHECK(df && mp);
    Ink2Options both = {};
    both.max_ctx = 512, both.max_tokens = 64, both.mtp = mp, both.dflash = df;
    osmos_clear(g_err);
    CHECK(!ink2_forward_create(w, &both, g_err) && g_err[0]);
    std::printf("  mutual exclusion (mtp + dflash): refused (%s)\n", g_err);
    ink2_mtp_destroy(mp), q4x_dflash_destroy(df);
    gguf_destroy(tg), gguf_destroy(dg), ink2_weights_destroy(w), gguf_destroy(mg);
  }

  const OsmosFiles files = {model.c_str(), nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, g_err);
  CHECK(m);
  const OsmosOptions o = {kCtx, kStep, kBudget, nullptr, false, dflash.c_str(), true, 0, false, nullptr, 0.0f, true};
  Osmos* e = test_osmos(m, o, g_err);
  if (!e) std::fprintf(stderr, "  osmos_create failed: %s\n", g_err);
  CHECK(e && osmos_block(e) == 7);
  const OsmosFacts facts = osmos_facts(m);

  // Use a realistic repetitive prompt so real language tokens + repeats test acceptance cleanly
  std::vector<int32_t> pa(256), pb(180);
  uint32_t rng = 1017;
  for (size_t i = 0; i < pa.size(); i++)
    rng = rng * 1664525u + 1013904223u, pa[i] = (int32_t) ((rng >> 8) % (facts.vocab - 1000)) + 100;
  for (size_t i = pa.size() / 2; i < pa.size(); i++) pa[i] = pa[i - pa.size() / 2];
  for (size_t i = 0; i < pb.size(); i++)
    rng = rng * 1664525u + 1013904223u, pb[i] = (int32_t) ((rng >> 8) % (facts.vocab - 1000)) + 100;

  // Seed/load/empty-context invariants
  OsmosSeq *a = oseq_create(e, g_err), *b = oseq_create(e, g_err);
  CHECK(a && b);
  int32_t d[OSMOS_MAX_BLOCK];
  float cf[OSMOS_MAX_BLOCK];
  // Position 0 drafts cleanly from anchor alone (empty context)
  CHECK(oseq_draft(a, pa[0], 0.0f, 0.0f, d, cf, g_err) == 7);
  for (int i = 0; i < 7; i++) CHECK(d[i] >= 0 && d[i] < (int32_t) facts.vocab && cf[i] > 0.0f && cf[i] <= 1.0f);
  int32_t ya = read_prompt(e, a, pa, nullptr, 0);
  // Drafting before seeding is refused
  osmos_clear(g_err);
  CHECK(oseq_draft(a, ya, 0.0f, 0.0f, d, cf, g_err) == -1 && std::strstr(g_err, "not seeded"));
  int32_t yb = read_prompt(e, b, pb, nullptr, 0);
  // Seeding A after B stepped is refused
  osmos_clear(g_err);
  CHECK(!oseq_seed(a, 0, (int32_t) pa.size(), g_err) && std::strstr(g_err, "not this sequence's"));
  // Seeding B after B's own step succeeds
  CHECK(oseq_seed(b, 0, (int32_t) pb.size(), g_err));
  // Save B, load into A -> seeding A refused, but drafting A from empty context succeeds!
  std::vector<uint8_t> st(oseq_state_bytes(b));
  CHECK(oseq_save(b, st.data(), st.size(), g_err) && oseq_load(a, st.data(), st.size(), g_err));
  osmos_clear(g_err);
  CHECK(!oseq_seed(a, 170, 180, g_err) && std::strstr(g_err, "not this sequence's"));
  CHECK(oseq_draft(a, yb, 0.0f, 0.0f, d, cf, g_err) == 7);
  oseq_destroy(a), oseq_destroy(b);
  std::printf("  seed/load/empty-context invariants: ok\n");

  // 1. Greedy bit-exact: drafted == plain
  const auto plain_g = run_plain(e, pa, nullptr);
  int drafted_g = 0, accepted_g = 0, rounds_g = 0;
  const auto draft_g = run_drafted(e, pa, nullptr, &drafted_g, &accepted_g, &rounds_g);
  CHECK(draft_g == plain_g && accepted_g > 0);
  std::printf("  greedy drafted == plain (%u tok): %d drafted, %d accepted (%.2f tok/round)\n", kGen, drafted_g,
              accepted_g, (double) kGen / (double) rounds_g);

  // 2. Sampled (T=1.0, top_p=1.0, shipped pack default) bit-exact: drafted == plain
  const OsmosSampling samp = {1.0f, 1.0f, 424242ull, 0};
  const auto plain_s = run_plain(e, pa, &samp);
  int drafted_s = 0, accepted_s = 0, rounds_s = 0;
  const auto draft_s = run_drafted(e, pa, &samp, &drafted_s, &accepted_s, &rounds_s);
  CHECK(draft_s == plain_s && accepted_s > 0);
  std::printf("  sampled T=1.0 drafted == plain (%u tok): %d drafted, %d accepted (%.2f tok/round)\n", kGen, drafted_s,
              accepted_s, (double) kGen / (double) rounds_s);

  // 3. S=2 concurrent drafted == S=1 plain (both lanes)
  const auto plain_b = run_plain(e, pb, nullptr);
  OsmosSeq* lanes[2] = {oseq_create(e, g_err), oseq_create(e, g_err)};
  CHECK(lanes[0] && lanes[1]);
  std::vector<int32_t> oa = {read_prompt(e, lanes[0], pa, nullptr, 0)};
  CHECK(oseq_seed(lanes[0], 0, (int32_t) pa.size(), g_err));
  std::vector<int32_t> ob = {read_prompt(e, lanes[1], pb, nullptr, 0)};
  CHECK(oseq_seed(lanes[1], 0, (int32_t) pb.size(), g_err));
  while (oa.size() < kGen || ob.size() < kGen) {
    const int32_t ys[2] = {oa.back(), ob.back()};
    int32_t ds[2][OSMOS_MAX_BLOCK];
    float cfs[2][OSMOS_MAX_BLOCK];
    int cnt[2] = {0, 0};
    CHECK(oseq_draft_all(lanes, ys, 2, OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, ds, cfs, cnt, g_err));
    const int32_t pos0[2] = {oseq_position(lanes[0]), oseq_position(lanes[1])};
    std::vector<OsmosSeq*> bseq;
    std::vector<int32_t> btok;
    for (int l = 0; l < 2; l++) {
      bseq.push_back(lanes[l]), btok.push_back(ys[l]);
      for (int i = 0; i < cnt[l]; i++) bseq.push_back(lanes[l]), btok.push_back(ds[l][i]);
    }
    CHECK(osmos_batch(e, bseq.data(), btok.data(), (uint32_t) btok.size(), g_err));
    uint32_t row = 0;
    for (int l = 0; l < 2; l++) {
      int32_t pk[OSMOS_MAX_BLOCK + 1];
      CHECK(osmos_greedy(e, row, (uint32_t) cnt[l] + 1, pk, g_err));
      row += (uint32_t) cnt[l] + 1;
      int keep = 1;
      while (keep <= cnt[l] && ds[l][keep - 1] == pk[keep - 1]) keep++;
      auto& out = l ? ob : oa;
      for (int i = 0; i < keep - 1; i++) out.push_back(ds[l][i]);
      out.push_back(pk[keep - 1]);
      CHECK(oseq_rollback(lanes[l], (uint32_t) (cnt[l] + 1 - keep)) &&
            oseq_seed(lanes[l], pos0[l], pos0[l] + keep, g_err));
    }
  }
  oa.resize(kGen), ob.resize(kGen);
  CHECK(oa == plain_g && ob == plain_b);
  oseq_destroy(lanes[0]), oseq_destroy(lanes[1]);
  std::printf("  S=2 concurrent drafted == S=1 plain: bit-exact ok\n");

  osmos_destroy(e);
  osmos_close(m);
  std::printf("[test_ink2_dflash_gpu] ok\n");
  return 0;
}
