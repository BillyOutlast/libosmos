// DSpark on MiniCPM5 (osmos/mc5/forward.h's mc5_dspark_*: the shared DFlash core's DSpark mode) against the reference
// (oracle/mc5_dspark.py: vLLM's / llama.cpp's math in F32 on the drafter's own values, fed the target's own hidden
// states): the model's own answer (the fixture's ids) stepped to each of the reference's anchors, the drafter seeded
// with the step's rows, a round drafted at the anchor - its picks against the reference's whole-vocabulary chain, its
// confidences where the picks agree, and each round's drafts accepted by the text's next tokens against the
// reference's. OpenBMB's Q8_0 and DSpark GGUFs (OSMOS_TEST_MC5, OSMOS_TEST_MC5_DSPARK) and
// ~/osmos-oracle/mc5_dspark_chat.bin (OSMOS_TEST_MC5_DSPARK_REF); skipped (77) without.
extern "C" {
#include "osmos/err.h"
#include "osmos/mc5/forward.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"
}

#include "oracle_fixture.h"

// the bounds, measured (2026-12-03, the shipped Q8_0: the picks the reference's 762 / 766 of 798, 3.97 a round
// against the reference's 3.94, the confidences within 0.060; first on Q4_K_M, not shipped: 114 rounds of the model's
// own answer; the drafter's own BF16, then its
// Q8_0 copy - the engine's: 758 of 798, 3.96 a round, 0.042): the picks the reference's 752 of 798 (0.942) - the target's taps osmos's (its KL 4e-3 against the reference's) and a near-tie
// moving a chain from there; accepted a round 3.94 against the reference's 3.85; the confidences within 0.040 where
// the chains agree. the bounds with room; a wrong term far past them (DESIGN.md "0.23.0 step 3": the markov term
// dropped, the taps a layer off)
constexpr double kAgreeMin = 0.85, kAcceptLossMax = 0.3, kConfTol = 0.1;
constexpr uint32_t kBlock = 7;

static std::string env_or(const char* var, const char* home, const char* rel) {
  const char* v = getenv(var);
  return v ? std::string(v) : std::string(home) + rel;
}

int main() {
  const char* home = getenv("HOME") ? getenv("HOME") : "";
  const std::string model = env_or("OSMOS_TEST_MC5", home, "/Models/minicpm5/q8_0/MiniCPM5-15B-A2.5B-Q8_0.gguf");
  const std::string draft = env_or("OSMOS_TEST_MC5_DSPARK", home, "/Models/minicpm5/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf");
  const std::string ref = env_or("OSMOS_TEST_MC5_DSPARK_REF", home, "/osmos-oracle/mc5_dspark_chat.bin");
  char err[OSMOS_ERR] = "", gerr[OSMOS_ERR] = "";
  int devs = 0;
  Gguf *g = nullptr, *dg = nullptr;
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs || !load(ref.c_str()) || !(g = gguf_create(model.c_str(), gerr)) ||
      !(dg = gguf_create(draft.c_str(), gerr))) {
    std::printf("[test_mc5_dspark_gpu] skipped: no GPU, no %s (oracle/mc5_dspark.py), or no model or drafter (%s)\n",
                ref.c_str(), gerr);
    return 77;
  }
  Mc5Weights* w = mc5_weights_create(g, err);
  CHECK(w);
  const Q4xDflashTarget tgt = {w->geo.n_embd, w->geo.n_vocab, w->geo.n_layers, 0, false};
  Q4xDflash* df = q4x_dflash_create_for(dg, &tgt, err);
  if (!df) std::printf("  drafter refused: %s\n", err);
  CHECK(df);
  const std::vector<float>& fid = A("ids");
  const std::vector<float>& anchors = A("anchors");
  const std::vector<float>& want = A("drafts");
  const std::vector<float>& want_conf = A("conf");
  const std::vector<float>& want_acc = A("accepted");
  const uint32_t T = (uint32_t) fid.size(), R = (uint32_t) anchors.size();
  std::vector<int32_t> ids(T);
  for (uint32_t t = 0; t < T; t++) ids[t] = (int32_t) fid[t];
  for (int q8 = 0; q8 < 2; q8++) {
    Mc5Options o = {};
  o.max_tokens = T, o.max_ctx = T + 64, o.logit_rows = 32, o.budget = FIT_BUDGET_NOW, o.dspark = df, o.dspark_q8 = q8;
  o.kv_tokens = 9 * (T + 64 + KV_PAGE_TOKENS);  // (the lanes' check: s, 4 lanes, and 4 clones at once)
  Mc5Forward* f = mc5_forward_create(w, &o, err);
  if (!f) std::printf("  refused: %s\n", err);
  CHECK(f);
  Mc5Seq* s = mc5_seq_create(f, err);
  CHECK(s);
  std::printf("[test_mc5_dspark_gpu] %u ids, %u rounds of %u, the drafter %s\n", T, R, kBlock, q8 ? "Q8_0" : "BF16");

  uint32_t at = 0, agree = 0, places = 0, conf_n = 0;
  double acc_sum = 0, ref_acc_sum = 0, conf_worst = 0;
  for (uint32_t k = 0; k < R; k++) {
    const uint32_t p = (uint32_t) anchors[k];
    Mc5Seq* const one[1] = {s};
    const uint32_t len[1] = {p - at};
    CHECK(mc5_seq_prompt(s, p));
    if (!mc5_step_read(f, one, len, 1, ids.data() + at, err)) std::printf("  step refused: %s\n", err), std::exit(1);
    if (!mc5_dspark_seed(f, s, (int32_t) at, (int32_t) p, err)) std::printf("  seed refused: %s\n", err), std::exit(1);
    at = p;
    int32_t d[kBlock];
    float c[kBlock];
    const int n = mc5_dspark_draft(f, s, ids[p], kBlock, 0.0f, 0.0f, d, c, err);
    if (n < 0) std::printf("  draft refused: %s\n", err), std::exit(1);
    CHECK(n == (int) kBlock);
    bool same = true;
    for (uint32_t i = 0; i < kBlock; i++) {
      const int32_t r = (int32_t) want[(size_t) k * kBlock + i];
      places++, agree += d[i] == r;
      if (same && d[i] == r)  // (a confidence comparable while the chains still agree: the same prev)
        conf_worst = std::fmax(conf_worst, std::fabs(c[i] - want_conf[(size_t) k * kBlock + i])), conf_n++;
      same = same && d[i] == r;
    }
    uint32_t acc = 0;
    while (acc < kBlock && p + 1 + acc < T && d[acc] == ids[p + 1 + acc]) acc++;
    acc_sum += acc, ref_acc_sum += want_acc[k];
  }
  const double agree_r = (double) agree / places, acc = acc_sum / R, ref_acc = ref_acc_sum / R;
  std::printf("  the picks the reference's %u of %u (%.3f); accepted a round %.2f (the reference's %.2f); confidences "
              "within %.3g where the chains agree (%u places)\n",
              agree, places, agree_r, acc, ref_acc, conf_worst, conf_n);
  CHECK(agree_r >= kAgreeMin && ref_acc - acc <= kAcceptLossMax && conf_worst <= kConfTol);

  // a round past a rollback: the context's rows past the position dropped, seeded again - the same drafts
  {
    int32_t d1[kBlock], d2[kBlock];
    float c1[kBlock], c2[kBlock];
    const int n1 = mc5_dspark_draft(f, s, ids[at], kBlock, 0.0f, 0.0f, d1, c1, err);
    Mc5Seq* const one[1] = {s};
    const uint32_t len[1] = {4};
    CHECK(mc5_seq_prompt(s, at + 4) && mc5_step_runs(f, one, len, 1, ids.data() + at, err));
    CHECK(mc5_dspark_seed(f, s, (int32_t) at, (int32_t) at + 4, err));
    CHECK(mc5_seq_rollback(s, 4));
    CHECK(mc5_dspark_draft(f, s, ids[at], kBlock, 0.0f, 0.0f, d2, c2, err) == n1);
    CHECK(std::memcmp(d1, d2, sizeof d1) == 0 && std::memcmp(c1, c2, sizeof c1) == 0);
    std::printf("  a round after 4 tokens seeded and rolled back: the drafts and confidences the same bits\n");
  }

  // lanes (mc5_dspark_draft_all): sequences at different positions drafted together, their order mixed - each lane's
  // count, drafts and confidences the bits of drafting it alone
  {
    constexpr uint32_t kLanes = 4;
    const uint32_t lens[kLanes] = {97, 230, 401, 517};
    Mc5Seq* ls[kLanes];
    int32_t y[kLanes], alone[kLanes][kBlock], together[kLanes][kBlock];
    float ac[kLanes][kBlock], tc[kLanes][kBlock];
    int an[kLanes], tn[kLanes];
    for (uint32_t i = 0; i < kLanes; i++) {
      ls[i] = mc5_seq_create(f, err);
      CHECK(ls[i] && lens[i] + 1 < T);
      Mc5Seq* const one[1] = {ls[i]};
      CHECK(mc5_seq_prompt(ls[i], lens[i]) && mc5_step_read(f, one, &lens[i], 1, ids.data(), err));
      CHECK(mc5_dspark_seed(f, ls[i], 0, (int32_t) lens[i], err));
      y[i] = ids[lens[i]];
      std::memset(alone[i], 0, sizeof alone[i]), std::memset(ac[i], 0, sizeof ac[i]);
      an[i] = mc5_dspark_draft(f, ls[i], y[i], kBlock, 0.0f, 0.0f, alone[i], ac[i], err);
      CHECK(an[i] > 0);
    }
    const uint32_t order[kLanes] = {2, 0, 3, 1};
    Mc5Seq* os[kLanes];
    int32_t oy[kLanes];
    for (uint32_t i = 0; i < kLanes; i++) os[i] = ls[order[i]], oy[i] = y[order[i]];
    std::memset(together, 0, sizeof together), std::memset(tc, 0, sizeof tc);
    CHECK(mc5_dspark_draft_all(f, os, oy, kLanes, kBlock, 0.0f, 0.0f, &together[0][0], &tc[0][0], kBlock, tn, err));
    for (uint32_t i = 0; i < kLanes; i++) {
      const uint32_t j = order[i];
      CHECK(tn[i] == an[j] && std::memcmp(together[i], alone[j], sizeof alone[j]) == 0 &&
            std::memcmp(tc[i], ac[j], sizeof ac[j]) == 0);
    }
    std::printf("  %u lanes drafted together (positions %u .. %u, order mixed): each the bits of drafting it alone\n",
                kLanes, lens[0], lens[kLanes - 1]);
    // batched seeding (mc5_dspark_seed_all): step all 4 lanes together with varying counts, rollback different tails,
    // seed together in mixed order vs individually on clones -> bit-exact drafts and confidences
    Mc5Seq* cl[kLanes];
    for (uint32_t i = 0; i < kLanes; i++) {
      cl[i] = mc5_seq_create(f, err);
      CHECK(cl[i]);
      Mc5Seq* const one[1] = {cl[i]};
      CHECK(mc5_seq_prompt(cl[i], lens[i]) && mc5_step_read(f, one, &lens[i], 1, ids.data(), err));
      CHECK(mc5_dspark_seed(f, cl[i], 0, (int32_t) lens[i], err));
    }
    const uint32_t step_n[kLanes] = {5, 3, 6, 4};
    const uint32_t keep_n[kLanes] = {3, 3, 2, 1};
    std::vector<int32_t> batch_tok;
    for (uint32_t i = 0; i < kLanes; i++)
      for (uint32_t t = 0; t < step_n[i]; t++) batch_tok.push_back(ids[lens[i] + t]);
    // individual seed on clones
    CHECK(mc5_step_runs(f, cl, step_n, kLanes, batch_tok.data(), err));
    for (uint32_t i = 0; i < kLanes; i++) {
      CHECK(mc5_seq_rollback(cl[i], step_n[i] - keep_n[i]));
      CHECK(mc5_dspark_seed(f, cl[i], (int32_t) lens[i], (int32_t) (lens[i] + keep_n[i]), err));
      y[i] = ids[lens[i] + keep_n[i]];
      an[i] = mc5_dspark_draft(f, cl[i], y[i], kBlock, 0.0f, 0.0f, alone[i], ac[i], err);
      CHECK(an[i] > 0);
    }
    // batched seed in mixed order on ls
    CHECK(mc5_step_runs(f, ls, step_n, kLanes, batch_tok.data(), err));
    int32_t s_from[kLanes], s_to[kLanes];
    for (uint32_t i = 0; i < kLanes; i++) {
      CHECK(mc5_seq_rollback(ls[i], step_n[i] - keep_n[i]));
      const uint32_t j = order[i];
      os[i] = ls[j], s_from[i] = (int32_t) lens[j], s_to[i] = (int32_t) (lens[j] + keep_n[j]), oy[i] = y[j];
    }
    Mc5Seq* dup[2] = {ls[0], ls[0]};
    int32_t dfrom[2] = {(int32_t) lens[0], (int32_t) lens[0]}, dto[2] = {(int32_t) (lens[0] + 1), (int32_t) (lens[0] + 1)};
    CHECK(!mc5_dspark_seed_all(f, dup, dfrom, dto, 2, err));  // duplicate sequence refused
    CHECK(mc5_dspark_seed_all(f, os, s_from, s_to, kLanes, err));
    std::memset(together, 0, sizeof together), std::memset(tc, 0, sizeof tc);
    CHECK(mc5_dspark_draft_all(f, os, oy, kLanes, kBlock, 0.0f, 0.0f, &together[0][0], &tc[0][0], kBlock, tn, err));
    for (uint32_t i = 0; i < kLanes; i++) {
      const uint32_t j = order[i];
      CHECK(tn[i] == an[j] && std::memcmp(together[i], alone[j], sizeof alone[j]) == 0 &&
            std::memcmp(tc[i], ac[j], sizeof ac[j]) == 0);
    }
    std::printf("  %u lanes seeded together (mc5_dspark_seed_all, varying rollbacks & mixed order): bit-exact\n", kLanes);
    // the serve round's recovery (tools/serve/round.c): one lane's positions refused fails the batch; each lane then
    // seeded alone - the good ones again over rows the batch already wrote - and the drafts still each lane's own bits
    int32_t bad_to[kLanes];
    for (uint32_t i = 0; i < kLanes; i++) bad_to[i] = s_to[i];
    bad_to[1] = mc5_seq_position(os[1]) + 1;  // past its position
    CHECK(!mc5_dspark_seed_all(f, os, s_from, bad_to, kLanes, err));
    for (uint32_t i = 0; i < kLanes; i++) CHECK(mc5_dspark_seed(f, os[i], s_from[i], bad_to[i], err) == (i != 1));
    std::memset(together, 0, sizeof together), std::memset(tc, 0, sizeof tc);
    CHECK(mc5_dspark_draft_all(f, os, oy, kLanes, kBlock, 0.0f, 0.0f, &together[0][0], &tc[0][0], kBlock, tn, err));
    for (uint32_t i = 0; i < kLanes; i++) {
      const uint32_t j = order[i];
      CHECK(tn[i] == an[j] && std::memcmp(together[i], alone[j], sizeof alone[j]) == 0 &&
            std::memcmp(tc[i], ac[j], sizeof ac[j]) == 0);
    }
    std::printf("  a batch with one lane refused: the rest seeded alone again, each draft its own bits\n");
    for (uint32_t i = 0; i < kLanes; i++) mc5_seq_destroy(cl[i]), mc5_seq_destroy(ls[i]);
  }

  mc5_seq_destroy(s);
  mc5_forward_destroy(f);
  }
  q4x_dflash_destroy(df);
  mc5_weights_destroy(w);
  gguf_destroy(dg);
  gguf_destroy(g);
  std::printf("[test_mc5_dspark_gpu] ok\n");
  return 0;
}
