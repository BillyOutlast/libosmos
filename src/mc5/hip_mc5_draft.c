/* DSpark on MiniCPM5 (osmos/mc5/forward.h: mc5_dspark_seed, mc5_dspark_draft, mc5_dspark_draft_all): the shared
   DFlash core's math (osmos/dflash/dflash_core.h: DSpark's mode - no convolutions, the markov chain and the confidence
   head) through MiniCPM5's calls - its taps, its embedding and head, every matrix the matvec's on the drafter's own
   BF16 (the reference's values), the step's stream. a round's drafts capped where its verify would leave the
   sequence's reach */
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
#include "mc5_impl.h"
#include "osmos/err.h"

#define READ_PIECE (64ull << 20)

static const void *ddev(const Mc5Forward *f, const GgufTensor *t) { return f->df_dev[t - f->df->model->tensors]; }

static const void *h_dev(void *c, const GgufTensor *t) { return ddev((const Mc5Forward *)c, t); }

static uint32_t h_type(void *c, const GgufTensor *t)
{
  const Mc5Forward *f = c;
  return f->df_type[t - f->df->model->tensors];
}

static bool h_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                  float *y, uint32_t ys)
{
  const Mc5Forward *f = c;
  return mv_strided(h_type(c, t), ddev(f, t), rows, cols, x, xs, n, y, ys, f->st);
}

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Mc5Forward *f = c;
  return ops_embed(f->w->embed->type, mc5_dev(f, f->w->embed), (uint32_t)f->w->geo.n_embd, tok, n, 1, h, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  const Mc5Forward *f = c;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  return mv_strided(f->w->output->type, mc5_dev(f, f->w->output), V, (uint32_t)f->w->geo.n_embd, x, xs, n, logits, V,
                    f->st);
}

static DfHost host(Mc5Forward *f)
{
  return (DfHost){f, f->st, h_dev, h_mat, NULL, h_embed, h_head, NULL, NULL, NULL, h_type};
}

/* the drafter's BF16 matrices and markov rows as Q8_0 (ggml's quantize_row_q8_0, q4x_kv_put's): each decoded to F32
   on the GPU, rounded into its Q8_0 rows, the BF16 freed - the confidence head kept (read at a value's offset) */
static bool to_q8(Mc5Forward *f, const Q4xDflash *df)
{
  const Gguf *g = df->model;
  bool ok = true;
  for (size_t i = 0; ok && i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    if (t->type != QTYPE_BF16 || t->n_dims != 2 || t == df->conf_proj || t->dims[0] % Q4X_KV_BLOCK)
      continue;
    const uint64_t rows = t->dims[1], cols = t->dims[0];
    float *x = NULL;
    void *q = NULL;
    ok = ledger_malloc(f->ledger, (void **)&x, rows * cols * F) == hipSuccess &&
         ledger_malloc(f->ledger, &q, rows * q4x_kv_row_bytes((uint32_t)cols)) == hipSuccess &&
         quant_dequant(QTYPE_BF16, f->df_dev[i], rows * cols, x, f->st) &&
         q4x_kv_put(x, NULL, (uint32_t)rows, (uint32_t)cols, q, NULL, f->st) &&
         hipStreamSynchronize((hipStream_t)f->st) == hipSuccess;
    if (x)
      ledger_free(f->ledger, x);
    if (ok)
      ledger_free(f->ledger, f->df_dev[i]), f->df_dev[i] = q, f->df_type[i] = QTYPE_Q8_0;
    else if (q)
      ledger_free(f->ledger, q);
  }
  return ok;
}

static DfRings rings(const Mc5Forward *f, Mc5Seq *s) { return (DfRings){s->dk, s->dv, f->df_ring}; }

bool mc5_df_make(Mc5Forward *f, const Q4xDflash *df, uint32_t window, bool q8, char *err)
{
  const Mc5Geometry *g = &f->w->geo;
  for (int l = 0; l < MC5_MAX_LAYERS; l++)
    f->tap_of[l] = -1;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab || dg->n_taps < 1 || !dg->confidence || dg->conv_group)
    return osmos_fail(err, "a drafter not of these weights (its width, its vocabulary, no taps) or not DSpark");
  for (int i = 0; i < dg->n_taps; i++)
  {
    if (dg->taps[i] < 0 || dg->taps[i] >= g->n_layers)
      return osmos_fail(err, "a drafter's tap past the model's layers");
    f->tap_of[dg->taps[i]] = i;
  }
  if (window && (window < (uint32_t)dg->block || window > Q4X_DFLASH_WINDOW_MAX))
    return osmos_fail(err, "the drafter's window below its block or past Q4X_DFLASH_WINDOW_MAX");
  Q4xDflashGeometry gw = *dg; /* (the window the forward's: the core's attention made for it) */
  gw.window = window ? (int)window : dg->window;
  gw.block = dg->block * MC5_DRAFT_LANES; /* (the buffers' block rows: MC5_DRAFT_LANES lanes' blocks, df_draft_lanes) */
  f->df = df;
  f->df_ring = (uint32_t)gw.window + MC5_MAX_BACK + 1 < f->max_ctx ? (uint32_t)gw.window + MC5_MAX_BACK + 1 : f->max_ctx;
  const uint64_t T = (uint64_t)dg->n_taps * (uint64_t)dg->n_embd;
  if (!(f->df_type = malloc((size_t)df->model->n_tensors * sizeof *f->df_type)))
    return osmos_fail(err, "out of memory");
  for (size_t i = 0; i < df->model->n_tensors; i++)
    f->df_type[i] = df->model->tensors[i].type;
  return (gpu_upload_table(f->ledger, df->model, READ_PIECE, NULL, NULL, &f->df_dev, err) &&
          (!q8 || to_q8(f, df) || osmos_fail(err, "the drafter's Q8_0 copy not made (GPU memory)")) &&
          mc5_alloc(&f->bufs, &f->taps, (uint64_t)f->max_tokens * T * F) &&
          df_buffers(&f->d, f->ledger, &gw, f->max_tokens, f->max_ctx, f->df_ring)) ||
         osmos_fail(err, "%s", err && err[0] ? err : "GPU memory refused (the drafter's buffers)");
}

bool mc5_dspark_seed(Mc5Forward *f, Mc5Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  if (!f || !s || s->f != f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another");
  if (s->step_n && s->step_id != f->steps)
    return osmos_fail(err, "the drafter's taps another step's: seed right after the sequence's step");
  if (from >= to || !s->step_n || from < s->step_pos0 || to > s->step_pos0 + (int32_t)s->step_n || to > s->pos)
    return osmos_fail(err, "positions not of the sequence's last step, or past its position");
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd;
  const float *taps = f->taps + (uint64_t)(s->step_t0 + (uint32_t)(from - s->step_pos0)) * T;
  const DfHost h = host(f);
  const DfRings r = rings(f, s);
  if (!df_seed(&h, f->df, &f->d, &r, taps, from, (uint32_t)(to - from)))
    return osmos_fail(err, "a GPU call failed (the drafter's context)");
  df_cursor_advance(&s->df_lo, &s->df_pos, from, to);
  return true;
}

/* a sequence's draft checked: its drafts' count (0: none to make) and its context's start, or -1 with why */
static int draft_plan(Mc5Forward *f, Mc5Seq *s, int32_t y, uint32_t max, int32_t *ctx_from, char err[OSMOS_ERR])
{
  if (!f || !s || s->f != f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward"), -1;
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another"), -1;
  const Q4xDflashGeometry *g = &f->df->geo;
  if (y < 0 || y >= g->n_vocab)
    return osmos_fail(err, "a token not of the vocabulary"), -1;
  if (s->df_pos != s->pos)
    return osmos_fail(err, "the drafter's context not seeded to the sequence's position"), -1;
  /* the block's every place a draft (from the anchor's): block of them, each a verify's row past y - its tokens
     within the sequence's reach */
  const uint32_t most = (uint32_t)g->block < MC5_MAX_BACK ? (uint32_t)g->block : MC5_MAX_BACK - 1;
  *ctx_from = df_ctx_from(s->pos, f->df_ring - MC5_MAX_BACK - 1, s->df_lo);
  return (int)df_draft_count(most + 1, f->max_ctx, s->pos, max, UINT32_MAX);
}

int mc5_dspark_draft(Mc5Forward *f, Mc5Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min,
                     int32_t *drafts, float *conf, char err[OSMOS_ERR])
{
  if (max && (!drafts || !conf))
    return osmos_fail(err, "no room for the drafts"), -1;
  int32_t ctx_from;
  const int n = draft_plan(f, s, y, max, &ctx_from, err);
  if (n <= 0)
    return n;
  const DfHost h = host(f);
  const DfRings r = rings(f, s);
  return df_draft(&h, f->df, &f->d, &r, y, s->pos, ctx_from, (uint32_t)n, conf_min, cum_min, drafts, conf, err);
}

bool mc5_dspark_draft_all(Mc5Forward *f, Mc5Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                          float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                          char err[OSMOS_ERR])
{
  if (!s || !y || !counts || lanes > MC5_DRAFT_LANES || (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no sequences, tokens or counts, past MC5_DRAFT_LANES lanes, or no room");
  /* each lane checked as alone (a refusal before any work: none drafted); the lanes with drafts one pass */
  DfRings r[MC5_DRAFT_LANES];
  int32_t ly[MC5_DRAFT_LANES], pos0[MC5_DRAFT_LANES], from[MC5_DRAFT_LANES];
  uint32_t ln[MC5_DRAFT_LANES], at[MC5_DRAFT_LANES], k = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    int32_t ctx_from;
    const int n = draft_plan(f, s[i], y[i], max, &ctx_from, err);
    if (n < 0)
      return false;
    counts[i] = 0;
    if (n)
      r[k] = rings(f, s[i]), ly[k] = y[i], pos0[k] = s[i]->pos, from[k] = ctx_from, ln[k] = (uint32_t)n, at[k++] = i;
  }
  if (!k)
    return true;
  int32_t dr[MC5_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  float cf[MC5_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  int cn[MC5_DRAFT_LANES];
  const DfHost h = host(f);
  if (!df_draft_lanes(&h, f->df, &f->d, r, k, ly, pos0, from, ln, conf_min, cum_min, &dr[0][0], &cf[0][0],
                      Q4X_DFLASH_BLOCK_MAX, cn, err))
    return false;
  for (uint32_t j = 0; j < k; j++)
  {
    counts[at[j]] = cn[j];
    memcpy(drafts + (uint64_t)at[j] * stride, dr[j], (size_t)cn[j] * sizeof *drafts);
    memcpy(conf + (uint64_t)at[j] * stride, cf[j], (size_t)cn[j] * sizeof *conf);
  }
  return true;
}
