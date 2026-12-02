// the drafter's contract (osmos/run/engine.h oseq_draft_all, engine_impl.h's draft_all): n sequences' drafts the
// drafter one pass for them all (OsmosStats' draft_passes: one a call, whatever n), and each sequence's drafts, their
// confidences and count the bits of drafting it alone - four sequences of their own prompts, then kContinue tokens of
// the model's own greedy continuation (text a drafter is sure of: drafts to compare), at the engine's floors and at
// none. every pack with a drafter here (Mini and Small: Inkling's DSpark; Qwen:
// its MTP head; Hy4: DFly2; DeepSeek: DSpark), its pack's options, a budget of what the machine has room for (a pack's
// names as arguments: those alone); 77 if none
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "osmos/run/engine.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

struct DraftPack {
  const char *name, *model, *drafter, *picks;  // under $HOME (picks NULL: none)
  bool no_guess, kv_q8, no_int8;               // its pack's settings (osmos.json)
};

static const DraftPack kPacks[] = {
    {"inkling-2-mini", "/Models/osmos/inkling-2-mini/Inkling-2-Mini-00001-of-00002.gguf",
     "/Models/osmos/inkling-2-mini/ink2-mini-mtp-q8.gguf", nullptr, false, true, true},
    {"qwen38-ud-iq3_xxs", "/Models/osmos/qwen38-ud-iq3_xxs/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf",
     "/Models/osmos/qwen38-ud-iq3_xxs/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", nullptr, false, false, false},
    {"hy4-flash", "/Models/osmos/hy4-flash/Hy4-flash-Q3_K-00001-of-00002.gguf",
     "/Models/osmos/hy4-flash/model-00148-of-00148.safetensors", nullptr, false, false, false},
    {"osmos-evo", "/Models/osmos/osmos-evo/DeepSeek-V4.1-Flash-1017-osmos-evo-A2-00001-of-00005.gguf",
     "/Models/osmos/osmos-evo/dspark", "/Models/osmos/osmos-evo/osmos-picks.bin", true, false, false},
    {"osmos-evo-inkling", "/Models/osmos/osmos-evo-inkling/Inkling-2-Small-UD-IQ1_S-00001-of-00005.gguf",
     "/Models/osmos/osmos-evo-inkling/ink2-mtp-q5k.gguf", "/Models/osmos/osmos-evo-inkling/osmos-picks.bin", false,
     false, false},
};
constexpr uint32_t kSeqs = 4;
constexpr uint32_t kPrompt[kSeqs] = {37, 61, 23, 90};  // each its own prompt (a seeded draw of the vocabulary)
constexpr uint32_t kContinue = 24;                    // the continuation's tokens, each stepped and seeded
constexpr uint64_t kRamKept = 8ull << 30;             // the engine's own: FIT_RAM_FREE (osmos/run/fit.h)

static std::string home(const char* p) {
  const char* h = std::getenv("HOME");
  return p ? std::string(h ? h : "") + p : std::string();
}

static uint64_t passes(const Osmos* e) {
  OsmosStats st = {};
  osmos_stats(e, &st);
  return st.draft_passes;
}

// a sequence of its own prompt, read and seeded, then its greedy continuation stepped and seeded; its next token
static OsmosSeq* prompted(Osmos* e, uint32_t i, uint32_t V, int32_t* y) {
  char err[OSMOS_ERR] = "";
  OsmosSeq* s = oseq_create(e, err);
  if (!s) std::fprintf(stderr, "  oseq_create: %s\n", err);
  CHECK(s);
  std::vector<int32_t> ids(kPrompt[i]);
  for (uint32_t t = 0; t < kPrompt[i]; t++) ids[t] = (int32_t) ((1000003ull * (i + 1) + 7919ull * t) % V);
  std::vector<OsmosSeq*> ss(kPrompt[i], s);
  CHECK(osmos_read(e, ss.data(), ids.data(), kPrompt[i], err) || (std::fprintf(stderr, "  %s\n", err), false));
  CHECK(oseq_seed(s, 0, (int32_t) kPrompt[i], err) || (std::fprintf(stderr, "  %s\n", err), false));
  CHECK(osmos_greedy(e, kPrompt[i] - 1, 1, y, err));
  for (uint32_t t = 0; t < kContinue; t++) {
    const int32_t at = oseq_position(s);
    CHECK(osmos_batch(e, &s, y, 1, err) || (std::fprintf(stderr, "  %s\n", err), false));
    CHECK(oseq_seed(s, at, at + 1, err) && osmos_greedy(e, 0, 1, y, err));
  }
  return s;
}

static bool one(const DraftPack& p) {
  const std::string model = home(p.model), drafter = home(p.drafter), picks = home(p.picks);
  if (access(model.c_str(), R_OK) || access(drafter.c_str(), R_OK))
    return std::printf("  %s: no pack or drafter, skipped\n", p.name), false;
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model.c_str(), nullptr, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  const uint32_t V = osmos_facts(m).vocab;
  uint64_t room = 0;
  CHECK(osmos_machine_room(kRamKept, &room) && room);
  OsmosOptions o = {};
  o.max_ctx = 1024, o.kv_tokens = 4096, o.drafter = drafter.c_str(), o.picks = p.picks ? picks.c_str() : nullptr;
  o.no_guess = p.no_guess, o.kv_q8 = p.kv_q8, o.no_int8 = p.no_int8;
  o.budget = osmos_facts(m).streams ? room / 2 : 0;  // (the experts' half: the dense weights, steps and sequences room)
  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  %s: %s\n", p.name, err);
  CHECK(e && osmos_block(e) > 0);
  OsmosSeq *alone[kSeqs], *together[kSeqs];
  int32_t y[kSeqs], y2[kSeqs];
  for (uint32_t i = 0; i < kSeqs; i++) alone[i] = prompted(e, i, V, &y[i]), together[i] = prompted(e, i, V, &y2[i]);
  CHECK(!std::memcmp(y, y2, sizeof y));  // (the same prompts: the same picks)
  for (const float floor : {1.0f, 0.0f}) {  // the engine's floors, and none
    const float conf_min = floor ? OSMOS_DRAFT_CONF_MIN : 0.0f, cum_min = floor ? OSMOS_DRAFT_CUM_MIN : 0.0f;
    int32_t want[kSeqs][OSMOS_MAX_BLOCK] = {}, got[kSeqs][OSMOS_MAX_BLOCK] = {};
    float want_c[kSeqs][OSMOS_MAX_BLOCK] = {}, got_c[kSeqs][OSMOS_MAX_BLOCK] = {};
    int want_n[kSeqs] = {}, got_n[kSeqs] = {};
    for (uint32_t i = 0; i < kSeqs; i++)
      CHECK(oseq_draft_all(&alone[i], &y[i], 1, conf_min, cum_min, &want[i], &want_c[i], &want_n[i], err) ||
            (std::fprintf(stderr, "  %s\n", err), false));
    const uint64_t before = passes(e);
    CHECK(oseq_draft_all(together, y, kSeqs, conf_min, cum_min, got, got_c, got_n, err) ||
          (std::fprintf(stderr, "  %s\n", err), false));
    const uint64_t took = passes(e) - before;
    if (took != 1)
      std::fprintf(stderr, "  %s: %u sequences' drafts took %llu passes of the drafter, not 1\n", p.name, kSeqs,
                   (unsigned long long) took);
    CHECK(took == 1);
    for (uint32_t i = 0; i < kSeqs; i++) {
      if (got_n[i] != want_n[i] || std::memcmp(got[i], want[i], (size_t) want_n[i] * sizeof **got) ||
          std::memcmp(got_c[i], want_c[i], (size_t) want_n[i] * sizeof **got_c))
        std::fprintf(stderr, "  %s: sequence %u's drafts (%d) not drafting it alone's (%d)\n", p.name, i, got_n[i],
                     want_n[i]);
      CHECK(got_n[i] == want_n[i] && !std::memcmp(got[i], want[i], (size_t) want_n[i] * sizeof **got) &&
            !std::memcmp(got_c[i], want_c[i], (size_t) want_n[i] * sizeof **got_c));
    }
    std::printf("  %s, %s: %u sequences' drafts one pass of the drafter, each one's (%d %d %d %d) drafting it "
                "alone's bits\n",
                p.name, floor ? "the engine's floors" : "no floor", kSeqs, got_n[0], got_n[1], got_n[2], got_n[3]);
  }
  for (uint32_t i = 0; i < kSeqs; i++) oseq_destroy(alone[i]), oseq_destroy(together[i]);
  osmos_destroy(e);
  osmos_close(m);
  return true;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_engine_draft_all_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_engine_draft_all_gpu] skipped: no GPU\n"), 77;
  bool any = false;
  for (const DraftPack& p : kPacks) {
    bool named = argc < 2;
    for (int a = 1; a < argc; a++) named |= !std::strcmp(argv[a], p.name);
    if (named) any |= one(p);
  }
  if (!any) return std::printf("[test_engine_draft_all_gpu] skipped: no pack with a drafter\n"), 77;
  std::printf("[test_engine_draft_all_gpu] ok\n");
  return 0;
}
