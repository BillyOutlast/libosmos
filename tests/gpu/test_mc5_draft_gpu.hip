// MiniCPM5's DSpark through the engine (osmos/run/engine.h): a seed after another sequence's step, or after a load,
// refused; then a drafted decode the bits of the plain one - the server's rounds (drafts after y, [y, drafts] one
// step, the agreeing prefix kept, the rest rolled back, the kept positions seeded) - at the engine's floors and at
// none (every draft verified: the most rollbacks), on the model's own answer (oracle/mc5_dspark.py's fixture ids: a
// prompt of real text, drafts that land). OpenBMB's Q4_K_M and DSpark (OSMOS_TEST_MC5, OSMOS_TEST_MC5_DSPARK) and
// ~/osmos-oracle/mc5_dspark_chat.bin; skipped (77) without.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/run/engine.h"
}

#include "oracle_fixture.h"
#include "test_fit.h"

constexpr uint32_t kCtx = 4096, kStep = 512, kPrompt = 300, kGen = 96;

static char g_err[OSMOS_ERR] = "";

static int32_t read(Osmos* e, OsmosSeq* s, const std::vector<int32_t>& p) {
  std::vector<OsmosSeq*> ss(p.size(), s);
  CHECK(oseq_prompt(s, (uint32_t) p.size()) && osmos_read(e, ss.data(), p.data(), (uint32_t) p.size(), g_err));
  int32_t y;
  CHECK(osmos_greedy(e, (uint32_t) p.size() - 1, 1, &y, g_err));
  return y;
}

/* kGen tokens drafted at the floors given: the same as plain, and the drafted / accepted counts */
static void drafted(Osmos* e, const OsmosFacts& facts, const std::vector<int32_t>& pa, const std::vector<int32_t>& plain,
                    float conf_min, float cum_min, const char* what) {
  OsmosSeq* s = oseq_create(e, g_err);
  CHECK(s);
  std::vector<int32_t> out = {read(e, s, pa)};
  CHECK(oseq_seed(s, kPrompt > facts.seed_window ? (int32_t) (kPrompt - facts.seed_window) : 0, kPrompt, g_err));
  int rounds = 0, drafts = 0, accepted = 0;
  while (out.size() < kGen) {
    int32_t d[OSMOS_MAX_BLOCK], toks[OSMOS_MAX_BLOCK + 1], pk[OSMOS_MAX_BLOCK + 1];
    float cf[OSMOS_MAX_BLOCK];
    const int k = oseq_draft(s, out.back(), conf_min, cum_min, d, cf, g_err);
    if (k < 0) std::printf("  draft refused: %s\n", g_err);
    CHECK(k >= 0);
    const int32_t pos = oseq_position(s);
    toks[0] = out.back();
    for (int i = 0; i < k; i++) toks[i + 1] = d[i];
    std::vector<OsmosSeq*> ss(k + 1, s);
    CHECK(osmos_batch(e, ss.data(), toks, (uint32_t) k + 1, g_err) && osmos_greedy(e, 0, (uint32_t) k + 1, pk, g_err));
    int keep = 1;
    while (keep <= k && d[keep - 1] == pk[keep - 1]) keep++;
    for (int i = 0; i < keep - 1; i++) out.push_back(d[i]);
    out.push_back(pk[keep - 1]);
    CHECK(oseq_rollback(s, (uint32_t) (k + 1 - keep)) && oseq_seed(s, pos, pos + keep, g_err));
    rounds++, drafts += k, accepted += keep - 1;
  }
  out.resize(kGen);
  CHECK(out == plain);
  std::printf("  %s: %u tokens the bits of plain greedy in %d rounds - %d drafted, %d accepted (%.2f tokens a round)\n",
              what, kGen, rounds, drafts, accepted, (double) (kGen - 1) / rounds);
  CHECK(accepted > 0);
  oseq_destroy(s);
}

int main() {
  std::printf("[test_mc5_draft_gpu] start\n");
  const char* home = std::getenv("HOME") ? std::getenv("HOME") : "";
  const std::string model = std::getenv("OSMOS_TEST_MC5") ? std::getenv("OSMOS_TEST_MC5")
                                                           : std::string(home) + "/Models/minicpm5/q4km/MiniCPM5-15B-A2.5B-Q4_K_M.gguf";
  const std::string draft = std::getenv("OSMOS_TEST_MC5_DSPARK")
                                ? std::getenv("OSMOS_TEST_MC5_DSPARK")
                                : std::string(home) + "/Models/minicpm5/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf";
  const std::string ref = std::string(home) + "/osmos-oracle/mc5_dspark_chat.bin";
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev || access(model.c_str(), R_OK) || access(draft.c_str(), R_OK) ||
      !load(ref.c_str())) {
    std::printf("[test_mc5_draft_gpu] skipped: no GPU, model, drafter or %s\n", ref.c_str());
    return 77;
  }
  const std::vector<float>& fid = A("ids");
  CHECK(fid.size() >= kPrompt);
  std::vector<int32_t> pa(kPrompt);
  for (uint32_t t = 0; t < kPrompt; t++) pa[t] = (int32_t) fid[t];
  const OsmosFiles files = {model.c_str(), nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, g_err);
  CHECK(m);
  OsmosOptions o = {};
  o.max_ctx = kCtx, o.max_tokens = kStep, o.budget = 1ull << 40, o.drafter = draft.c_str();
  Osmos* e = test_osmos(m, o, g_err);
  if (!e) std::fprintf(stderr, "  %s\n", g_err);
  CHECK(e && osmos_block(e) == 7);
  const OsmosFacts facts = osmos_facts(m);

  OsmosSeq *a = oseq_create(e, g_err), *b = oseq_create(e, g_err);
  CHECK(a && b);
  read(e, a, pa);
  read(e, b, std::vector<int32_t>(pa.begin(), pa.begin() + 200));
  CHECK(!oseq_seed(a, kPrompt - 8, kPrompt, g_err));  // b's step since: its taps not a's
  CHECK(oseq_seed(b, 0, 200, g_err));                 // its own: taken
  std::vector<uint8_t> st(oseq_state_bytes(b));
  CHECK(oseq_save(b, st.data(), st.size(), g_err) && oseq_load(a, st.data(), st.size(), g_err));
  CHECK(!oseq_seed(a, 190, 200, g_err));  // loaded: no step of its own
  std::printf("  a seed after another sequence's step, and after a load: refused; after its own step: taken\n");
  oseq_destroy(a), oseq_destroy(b);

  OsmosSeq* p = oseq_create(e, g_err);
  std::vector<int32_t> plain = {read(e, p, pa)};
  while (plain.size() < kGen) {
    int32_t y = plain.back();
    CHECK(osmos_batch(e, &p, &y, 1, g_err) && osmos_greedy(e, 0, 1, &y, g_err));
    plain.push_back(y);
  }
  oseq_destroy(p);
  drafted(e, facts, pa, plain, OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, "the engine's floors");
  drafted(e, facts, pa, plain, 0.0f, 0.0f, "no floors (every draft verified)");
  osmos_destroy(e);
  osmos_close(m);
  std::printf("[test_mc5_draft_gpu] ok\n");
  return 0;
}
