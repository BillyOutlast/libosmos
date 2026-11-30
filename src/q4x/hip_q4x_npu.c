/* the NPU beside the GPU in a Qwen prompt step's routed experts (forward.h's q4x_forward_npu; npu.h). Qwen's
   tables are built on the GPU (q4x_expert_tiles), so the NPU's parts are chosen there too: npu_select_q4x_static takes
   every live entry (full 128-token or partial < 128) belonging to a statically assigned expert npu_owns_expert(e, E,
   share) across all 4 runs — independent of chunk size, batch size, and prefix reuse — zeroes their counts (mm_group
   skips them), and packs chunk 0 before GPU matmuls launch. Full parts write directly into b.ga / b.up / b.y; partial
   tails stage through registered npu_tail_c0/c1 and copy only their valid rows via npu_copy_tail. */
#include <stdio.h>
#include <stdlib.h>

#include "osmos/gpu/mm.h"
#include "osmos/mem/host_slots.h"
#include "osmos/model/qtype.h"
#include "q4x_impl.h"
#include "osmos/err.h"

/* the NPU's part is the tables' 128-token run (npu_pack.h, q4x_ops.h's runs, q4x_moe.hip's kPart) */
_Static_assert(NPU_TOKENS == (unsigned)MM_TILE << (Q4X_TILE_RUNS - 1), "the NPU's part not the tables' last run");

#define Q4X_NPU_BATCH 128u
#define Q4X_NPU_MAX_TAILS 64u

void q4x_npu_destroy(Q4xForward *f)
{
  npu_close(f->npu), f->npu = NULL;
  if (f->npu_packed)
    (void)hipEventDestroy(f->npu_packed), f->npu_packed = NULL;
  void *host[] = {f->npu_sel, f->npu_nsel, f->npu_tails};
  void *dev[] = {f->npu_tok, f->npu_slot, f->npu_tail_c0, f->npu_tail_c1};
  for (int i = 0; i < 3; i++)
    if (host[i])
      (void)ledger_host_free(f->ledger, host[i]);
  for (int i = 0; i < 4; i++)
    if (dev[i])
      (void)ledger_free(f->ledger, dev[i]);
  f->npu_sel = NULL, f->npu_nsel = NULL, f->npu_tails = NULL;
  f->npu_tok = f->npu_slot = NULL, f->npu_tail_c0 = f->npu_tail_c1 = NULL;
  free(f->npu_w0), free(f->npu_w1), free(f->npu_c0), free(f->npu_c1);
  f->npu_w0 = f->npu_w1 = NULL, f->npu_c0 = f->npu_c1 = NULL;
  f->npu_batch = f->npu_tail_cap = f->npu_pack0 = 0;
}

bool q4x_npu_make(Q4xForward *f, const char *dir, float share, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  if (!dir || !(share > 0.0f && share < 1.0f))
    return osmos_fail(err, "the NPU: a directory and a share in (0, 1)");
  if (f->mem && !q4x_forward_whole(f)) /* its weights read in place: every expert's pages fixed */
    return osmos_fail(err, "the NPU: the experts streamed (a budget under every expert's) - the NPU reads every "
                         "one in place");
  /* the kernels' shapes (fused_ds.py MODEL=qwen): 2560 -> 640 -> 2560 */
  if (g->n_embd != 2560 || g->ff_exp != 640)
    return osmos_fail(err, "the NPU: the kernels are Qwen3.8-Flash-Next's (2560 -> 640 -> 2560)");
  const uint32_t e_npu = npu_expert_count((uint32_t)g->n_experts, share);
  if (!e_npu)
    return osmos_fail(err, "the NPU: share too small for any expert");
  q4x_npu_destroy(f);
  const uint64_t n = f->max_tokens, k = (uint64_t)g->n_used, D = (uint64_t)g->n_embd, ff = (uint64_t)g->ff_exp;
  const uint32_t batch = Q4X_NPU_BATCH;
  const uint32_t tail_cap = e_npu < Q4X_NPU_MAX_TAILS ? e_npu : Q4X_NPU_MAX_TAILS;
  const uint64_t tail_c0_bytes = (uint64_t)tail_cap * NPU_TOKENS * D * sizeof(float);
  const uint64_t tail_c1_bytes = (uint64_t)tail_cap * NPU_TOKENS * ff * sizeof(float);
  const unsigned mapped = hipHostMallocMapped | hipHostMallocCoherent;
  const size_t rows = (size_t)NPU_SELECT_MAX * NPU_TOKENS * sizeof(int32_t);
  if (ledger_malloc(f->ledger, (void **)&f->npu_tail_c0, tail_c0_bytes) != hipSuccess ||
      ledger_malloc(f->ledger, (void **)&f->npu_tail_c1, tail_c1_bytes) != hipSuccess ||
      ledger_host_malloc(f->ledger, (void **)&f->npu_sel, (size_t)NPU_SELECT_MAX * sizeof *f->npu_sel, mapped) !=
          hipSuccess ||
      ledger_host_malloc(f->ledger, (void **)&f->npu_nsel, sizeof *f->npu_nsel, mapped) != hipSuccess ||
      ledger_host_malloc(f->ledger, (void **)&f->npu_tails, (size_t)tail_cap * sizeof *f->npu_tails, mapped) !=
          hipSuccess ||
      ledger_malloc(f->ledger, (void **)&f->npu_tok, rows) != hipSuccess ||
      ledger_malloc(f->ledger, (void **)&f->npu_slot, rows) != hipSuccess ||
      !(f->npu_w0 = malloc(batch * sizeof *f->npu_w0)) || !(f->npu_w1 = malloc(batch * sizeof *f->npu_w1)) ||
      !(f->npu_c0 = malloc(batch * sizeof *f->npu_c0)) || !(f->npu_c1 = malloc(batch * sizeof *f->npu_c1)) ||
      hipEventCreateWithFlags(&f->npu_packed, hipEventDisableTiming) != hipSuccess)
  {
    q4x_npu_destroy(f);
    return osmos_fail(err, "the NPU: out of memory");
  }
  char nerr[OSMOS_ERR] = "";
  Q4xBuf *b = &f->b;
  bool ok = (f->npu = npu_open(f->ledger, dir, (uint32_t)D, (uint32_t)ff, batch, nerr)) &&
            /* where its rows go: the step's gate, up and down outputs + tail staging slots */
            npu_device(f->npu, b->ga, n * k * ff * sizeof(float), nerr) &&
            npu_device(f->npu, b->up, n * k * ff * sizeof(float), nerr) &&
            npu_device(f->npu, b->y, n * k * D * sizeof(float), nerr) &&
            npu_device(f->npu, f->npu_tail_c0, tail_c0_bytes, nerr) &&
            npu_device(f->npu, f->npu_tail_c1, tail_c1_bytes, nerr) &&
            /* the experts on a membrane (q4x_forward_whole): its host pages, every expert in them */
            (!f->mem || (npu_region(f->npu, host_slots_base(f->exp_slots), host_slots_bytes(f->exp_slots), nerr) &&
                         npu_region(f->npu, host_slots_base(f->exp_stream), host_slots_bytes(f->exp_stream), nerr)));
  int layers = 0;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Q4xLayer *L = &f->w->layer[l];
    f->npu_layer[l] = L->exp_gate && L->exp_up && L->exp_down && L->exp_gate->type == L->exp_up->type &&
                      npu_has(f->npu, NPU_GATE_UP, L->exp_gate->type) && npu_has(f->npu, NPU_DOWN, L->exp_down->type);
    if (!f->npu_layer[l])
      continue;
    layers++;
    /* IQ2_S gate+up takes ~1.8x IQ3_XXS on XDNA 2: scale its static expert count proportionally (still pure function
       of (e, E, layer_type, share) — 100% split & batch invariant!) */
    const float lshare = L->exp_gate->type == QTYPE_IQ2_S ? share * 0.55f : share;
    uint32_t lk = npu_expert_count((uint32_t)g->n_experts, lshare);
    f->npu_exp_k[l] = lk ? lk : 1u;
    const GgufTensor *t[3] = {L->exp_gate, L->exp_up, L->exp_down};
    for (int i = 0; ok && !f->mem && i < 3; i++) /* resident: its weights read in place, the tensor's own hipMalloc */
      ok = npu_device(f->npu, (void *)q4x_dev(f, t[i]), t[i]->bytes, nerr);
  }
  if (!ok)
  {
    q4x_npu_destroy(f);
    return osmos_fail(err, "%s", nerr);
  }
  if (!layers)
  {
    q4x_npu_destroy(f);
    return osmos_fail(err, "the NPU: no layer's experts in formats the kernels take");
  }
  f->npu_share = share, f->npu_batch = batch, f->npu_tail_cap = tail_cap;
  return true;
}

int q4x_npu_take(Q4xForward *f, const Q4xLayer *L, uint32_t n, const Q4xExpertBounds *bd, const Q4xExpertTiles *et,
                 uint32_t D, uint32_t ff)
{
  const Q4xGeometry *g = &f->w->geo;
  const int l = (int)(L - f->w->layer);
  /* every prompt read (f->reading, at ANY chunk size n >= 1 for 100% split/batch/prefix invariance), never decode or
     verify (drafted == plain); model layers with kernels */
  if (!f->npu || !f->reading || l < 0 || l >= g->n_layers || !f->npu_layer[l] || !bd->entries)
    return 0;
  const uint32_t k = f->npu_exp_k[l];
  if (!k)
    return 0;
  /* speculative pre-pack count for chunk 0 (1.5x skew headroom + k partial tails so overflow rarely triggers) */
  const float lshare = (float)k / (float)g->n_experts;
  uint32_t est = (uint32_t)((double)n * (double)g->n_used * (double)lshare / NPU_TOKENS * 1.5) + k;
  const uint32_t max_possible = n * (uint32_t)g->n_used;
  if (est > max_possible)
    est = max_possible;
  if (est > f->npu_batch)
    est = f->npu_batch;
  if (!est)
    est = 1;
  Q4xBuf *b = &f->b;
  if (!npu_select_q4x_static(et->cnt, bd->entries, et->off, (uint32_t)g->n_experts, k, est, NPU_SELECT_MAX,
                             (const void *const *)et->ptr[0], et->xg, et->yg, et->xd, et->yd, et->gidx, D, ff,
                             f->npu_sel, f->npu_nsel, f->npu_tok, f->npu_slot, NULL) ||
      !npu_pack_a(b->mixed, D, f->npu_tok, est, npu_a(f->npu), NULL) ||
      hipEventRecord(f->npu_packed, NULL) != hipSuccess)
    return -1;
  f->npu_pack0 = est, f->npu_wanted += est;
  return (int)est;
}

static uint32_t q4x_chunk_len(const Q4xForward *f, uint32_t off, uint32_t parts, uint32_t max_n)
{
  uint32_t n = 0, tails = 0;
  while (off + n < parts && n < max_n)
  {
    if (f->npu_sel[off + n].valid < NPU_TOKENS)
    {
      if (tails >= f->npu_tail_cap)
        break;
      tails++;
    }
    n++;
  }
  return n;
}

/* launch the NPU over all selected parts (chunk 0 already packed on NULL stream and overlapping GPU experts(); any
   overflow chunks pack & tail-copy on s2 without stalling behind NULL), staging partial tails via npu_copy_tail */
static bool run(Q4xForward *f, const Q4xLayer *L, NpuKind kind, uint32_t D, uint32_t ff)
{
  char nerr[OSMOS_ERR] = "";
  if (hipEventSynchronize(f->npu_packed) != hipSuccess)
    return fprintf(stderr, "q4x: the NPU's packing failed\n"), false;
  const uint32_t parts = *f->npu_nsel;
  if (parts > NPU_SELECT_MAX)
    return fprintf(stderr, "q4x: the NPU: %u parts exceeded cap %u\n", parts, NPU_SELECT_MAX), false;
  if (kind == NPU_GATE_UP)
    f->npu_taken += parts;
  if (!parts)
    return true;
  const bool gu = kind == NPU_GATE_UP;
  const GgufTensor *t = gu ? L->exp_gate : L->exp_down;
  const QTypeInfo *qi = qtype_info(t->type);
  if (!qi)
    return false;
  const uint64_t w_bytes = (uint64_t)ff * D / qi->values * qi->bytes; /* an expert's matrix: D x ff either way */
  const uint32_t cols = gu ? ff : D;
  Q4xBuf *b = &f->b;
  const bool multi = q4x_chunk_len(f, 0, parts, f->npu_pack0) < parts;
  for (uint32_t off = 0; off < parts;)
  {
    const uint32_t lim = off == 0 ? f->npu_pack0 : f->npu_batch;
    const uint32_t chunk = q4x_chunk_len(f, off, parts, lim);
    if (!chunk)
      return fprintf(stderr, "q4x: the NPU: empty chunk\n"), false;
    if (off > 0)
    {
      const bool packed = gu ? npu_pack_a(b->mixed, D, f->npu_tok + (uint64_t)off * NPU_TOKENS, chunk, npu_a(f->npu),
                                          f->s2)
                             : npu_pack_a_x16(b->xe16, ff, f->npu_slot + (uint64_t)off * NPU_TOKENS, chunk, true,
                                              npu_a(f->npu), f->s2);
      if (!packed || hipEventRecord(f->npu_packed, f->s2) != hipSuccess ||
          hipEventSynchronize(f->npu_packed) != hipSuccess)
        return fprintf(stderr, "q4x: the NPU's chunk packing failed\n"), false;
    }
    uint32_t n_tails = 0;
    for (uint32_t p = 0; p < chunk; p++)
    {
      const NpuPart *s = &f->npu_sel[off + p];
      float *dst0 = gu ? b->ga + s->yg : b->y + s->yd;
      float *dst1 = gu ? b->up + s->yg : NULL;
      if (gu)
        f->npu_w0[p] = s->gate, f->npu_w1[p] = s->up;
      else
        f->npu_w0[p] = f->npu_w1[p] = s->down;
      if (s->valid == NPU_TOKENS)
      {
        f->npu_c0[p] = dst0;
        f->npu_c1[p] = gu ? dst1 : dst0;
      }
      else
      {
        float *s0 = f->npu_tail_c0 + (uint64_t)n_tails * NPU_TOKENS * cols;
        float *s1 = gu ? f->npu_tail_c1 + (uint64_t)n_tails * NPU_TOKENS * cols : NULL;
        f->npu_c0[p] = s0;
        f->npu_c1[p] = gu ? s1 : s0;
        f->npu_tails[n_tails++] = (NpuTailCopy){s0, s1, dst0, dst1, s->valid};
      }
    }
    if (!npu_run(f->npu, kind, t->type, chunk, f->npu_w0, f->npu_w1, w_bytes, f->npu_c0, f->npu_c1, nerr))
      return fprintf(stderr, "q4x: the NPU: %s\n", nerr), false;
    if (n_tails)
    {
      hipStream_t st = multi ? f->s2 : NULL;
      if (!npu_copy_tail(f->npu_tails, n_tails, cols, st))
        return fprintf(stderr, "q4x: the NPU's tail copy failed\n"), false;
      if (multi &&
          (hipEventRecord(f->npu_packed, f->s2) != hipSuccess || hipEventSynchronize(f->npu_packed) != hipSuccess))
        return fprintf(stderr, "q4x: the NPU's tail sync failed\n"), false;
    }
    off += chunk;
  }
  return true;
}

bool q4x_npu_gate_up(Q4xForward *f, const Q4xLayer *L, uint32_t D, uint32_t ff)
{
  return run(f, L, NPU_GATE_UP, D, ff);
}

/* the down's parts packed from b.xe16's slots (the swiglu's, queued before) - before the GPU's down is queued */
bool q4x_npu_pack_down(Q4xForward *f, uint32_t ff)
{
  const uint32_t nsel = *f->npu_nsel;
  if (!nsel)
    return true;
  const uint32_t pack0 = nsel < f->npu_batch ? nsel : f->npu_batch;
  f->npu_pack0 = pack0;
  return npu_pack_a_x16(f->b.xe16, ff, f->npu_slot, pack0, true, npu_a(f->npu), NULL) &&
         hipEventRecord(f->npu_packed, NULL) == hipSuccess;
}

bool q4x_npu_down(Q4xForward *f, const Q4xLayer *L, uint32_t D, uint32_t ff)
{
  return !*f->npu_nsel || run(f, L, NPU_DOWN, D, ff);
}

void q4x_forward_npu_stats(const Q4xForward *f, uint64_t *calls, uint64_t *parts, double *wait_us, uint64_t *wanted,
                           uint64_t *taken)
{
  const NpuStats st = npu_stats(f ? f->npu : NULL);
  *calls = st.calls, *parts = st.parts, *wait_us = st.wait_us;
  *wanted = f ? f->npu_wanted : 0, *taken = f ? f->npu_taken : 0;
}
