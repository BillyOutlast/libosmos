/* Inkling-2's drafter on the GPU (osmos/ink2/forward.h: ink2_seq_seed / ink2_seq_draft): DSpark with the RNN Markov
   head, TokenSpeed's inkling2_mtp.py's math (tools/convert/ink2_mtp_oracle.py holds it in PyTorch). the target's taps
   - h at the entry of its target layers and its final normed hidden - seed each drafter layer's context: its own
   mixture of them normed, its ctx keys (normed, RoPE'd) and values into the sequence's rings. a round's block: the
   anchor's normed embedding then mask rows at the sequence's position on, through the layers (attention over the
   context and the block, not causal), the target's head on rows 1 .. block - 1, then the Markov steps - each its
   GRU-like state over the step's previous pick, the folded head's correction, the softcap, the greatest - on the
   device, one after another */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/model/tensor.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/run/draft.h"
#include "osmos/run/gpu.h"
#include "osmos/err.h"

#define T_F32 0u
#define T_Q8_0 8u
#define Q8_0_BYTES(n) ((uint64_t)(n) / 32 * 34)


static uint32_t kvw(const Ink2Mtp *m) { return (uint32_t)m->n_kv_heads * INK2_MTP_HEAD; }
static uint32_t qw(const Ink2Mtp *m) { return (uint32_t)m->n_heads * INK2_MTP_HEAD; }

/* a local layer's ring: its window and a block back of the anchor, a round's block ahead; full layers are paged */
static uint32_t ring_rows(const Ink2Forward *f, int l)
{
  const Ink2Mtp *m = f->mtp;
  return m->local[l] ? (uint32_t)(m->window + 2 * m->block) : 0u;
}

/* layer l's attention: the block's B queries against its ring (local) or paged pool (full) and its own keys */
static AttnCoreDesc mtp_desc(const Ink2Forward *f, int l, uint32_t B)
{
  const Ink2Mtp *m = f->mtp;
  const bool local = m->local[l];
  const uint32_t rows = ring_rows(f, l);
  return (AttnCoreDesc){.heads = (uint32_t)m->n_heads, .kv_heads = (uint32_t)m->n_kv_heads, .dk = INK2_MTP_HEAD,
                        .dv = INK2_MTP_HEAD, .k_rows = ATTN_ROWS_F16, .v_rows = ATTN_ROWS_F16,
                        .window = local ? (uint32_t)(m->window + m->block - 1) : 0,
                        .scaling = 1.0f / sqrtf((float)INK2_MTP_HEAD), .term = ATTN_TERM_NONE, .sink = ATTN_SINK_NONE,
                        .gate = ATTN_GATE_NONE, .block = ATTN_BLOCK_DRAFT, .slots = rows, .max_tokens = B,
                        .max_keys = (local ? rows : f->max_ctx) + B, .page_size = local ? 0u : KV_PAGE_TOKENS};
}

/* the block's y0 = W0 x (and y1 = W1 x: W1 NULL, or of W0's type and cols) on n rows: mm where it tiles (the weights
   read once, a slab decoded once for the tile), else the matvec. *held: d->x16 holds this x (an mm before it on the
   same x), set by an mm */
static bool dmat(Ink2Forward *f, const GgufTensor *t0, const void *w0, float *y0, const GgufTensor *t1, const void *w1,
                 float *y1, const float *x, uint32_t n, bool *held)
{
  Ink2MtpDev *d = &f->md;
  const uint32_t type = ink2_type(t0), cols = (uint32_t)t0->dims[0], r0 = (uint32_t)t0->dims[1],
                 r1 = t1 ? (uint32_t)t1->dims[1] : 0;
  const bool mm = ink2_mm_takes(f, type, r0, cols) &&
                  (!t1 || (ink2_type(t1) == type && (uint32_t)t1->dims[0] == cols &&
                           ink2_mm_takes(f, type, r1, cols)));
  if (!mm)
    return ink2_mv(t0, w0, x, n, y0) && (!t1 || ink2_mv(t1, w1, x, n, y1));
  *held = mm_tokens(type, w0, r0, y0, r0, t1 ? w1 : NULL, r1, y1, r1, cols, x, cols, n, d->x16, d->overflow, *held,
                    NULL);
  return *held;
}

bool ink2_mtp_up(Ink2Forward *f, char *err)
{
  const Ink2Mtp *m = f->mtp;
  const Gguf *g = m->model;
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, R = (uint32_t)m->rank, T = f->max_tokens, B = (uint32_t)m->block,
                 VR = (uint32_t)f->w->output->dims[1], KV = kvw(m), Q = qw(m), F = (uint32_t)m->ff,
                 wide = F > Q ? (F > C ? F : C) : (Q > C ? Q : C), /* the block's widest input */
                 N = INK2_DRAFT_LANES, NB = N * B, X16 = (NB + MM_TILE - 1) / MM_TILE * MM_TILE; /* a pass's rows */
  bool ok = true;
  for (int l = 0; ok && l < m->n_layers; l++)
  {
    const Ink2MtpLayer *L = &m->layer[l];
    ok = ink2_up_raw_of(f, g, L->q, &d->wq[l]) && ink2_up_raw_of(f, g, L->k, &d->wk[l]) &&
         ink2_up_raw_of(f, g, L->v, &d->wv[l]) && ink2_up_raw_of(f, g, L->k_ctx, &d->wkc[l]) &&
         ink2_up_raw_of(f, g, L->v_ctx, &d->wvc[l]) && ink2_up_raw_of(f, g, L->o, &d->wo[l]) &&
         ink2_up_raw_of(f, g, L->gate, &d->wgate[l]) && ink2_up_raw_of(f, g, L->up, &d->wup[l]) &&
         ink2_up_raw_of(f, g, L->down, &d->wdown[l]) && ink2_up_f32_of(f, g, L->in_norm, &d->in_norm[l]) &&
         ink2_up_f32_of(f, g, L->post_norm, &d->post_norm[l]) && ink2_up_f32_of(f, g, L->dflare_norm, &d->dflare[l]) &&
         ink2_up_f32_of(f, g, L->q_norm, &d->q_norm[l]) && ink2_up_f32_of(f, g, L->k_norm, &d->k_norm[l]) &&
         ink2_up_f32_of(f, g, L->k_norm_ctx, &d->k_norm_ctx[l]);
  }
  ok = ok && ink2_up_f32_of(f, g, m->mask, &d->mask) && ink2_up_f32_of(f, g, m->norm, &d->norm) &&
       ink2_up_f32_of(f, g, m->m_dflare, &d->m_dflare) && ink2_up_f32_of(f, g, m->m_rnn_b, &d->rnn_b) &&
       ink2_up_raw_of(f, g, m->m_w1, &d->w1);
  if (!ok)
    return osmos_fail(err, "the drafter: a drafter tensor not read or uploaded");
  /* the mixtures: softmax over the taps, a stage a row */
  uint64_t n = 0;
  float *fw = tensor_f32(g, m->fuse, &n), *rnn = NULL, *hw = NULL, *hb = NULL;
  ok = fw && n == (uint64_t)(m->n_layers + 1) * m->n_taps;
  for (int st = 0; ok && st <= m->n_layers; st++)
  {
    float *row = fw + (size_t)st * m->n_taps, mx = row[0], sum = 0;
    for (int k = 1; k < m->n_taps; k++)
      mx = row[k] > mx ? row[k] : mx;
    for (int k = 0; k < m->n_taps; k++)
      sum += row[k] = expf(row[k] - mx);
    for (int k = 0; k < m->n_taps; k++)
      row[k] /= sum;
  }
  ok = ok && ink2_up_host(f, fw, n, &d->alpha);
  /* rnn_proj's columns apart: [state | prev] a step's own, [hidden | features] the step's invariant */
  ok = ok && (rnn = tensor_f32(g, m->m_rnn_w, &n)) != NULL;
  if (ok)
  {
    const uint32_t cols = 2 * R + 2 * C, rows = 3 * R;
    float *sp = malloc((size_t)rows * 2 * R * 4), *hf = malloc((size_t)rows * 2 * C * 4);
    ok = sp && hf;
    for (uint32_t r = 0; ok && r < rows; r++)
      memcpy(sp + (size_t)r * 2 * R, rnn + (size_t)r * cols, 2 * R * 4),
          memcpy(hf + (size_t)r * 2 * C, rnn + (size_t)r * cols + 2 * R, 2 * C * 4);
    ok = ok && ink2_up_host(f, sp, (uint64_t)rows * 2 * R, &d->w_sp) &&
         ink2_up_host(f, hf, (uint64_t)rows * 2 * C, &d->w_hf);
    free(sp), free(hf);
  }
  /* the fold: the target's head through hidden_out - its rank columns as tokens (the head's own quantized values,
     the base logits' head), transposed to [rows][rank] Q8_0 for the matvec (a step reads it whole); and the bias's */
  ok = ok && (hw = tensor_f32(g, m->m_hidden_w, &n)) != NULL && (hb = tensor_f32(g, m->m_hidden_b, &n)) != NULL;
  float *cols = NULL, *dcols = NULL, *dt = NULL, *db = NULL;
  if (ok)
  {
    cols = malloc((size_t)R * C * 4); /* hidden_out's weight [C][R] as R vectors of C */
    ok = cols != NULL;
    for (uint32_t r = 0; ok && r < R; r++)
      for (uint32_t c = 0; c < C; c++)
        cols[(size_t)r * C + c] = hw[(size_t)c * R + r];
    ok = ok && ledger_malloc(f->ledger, (void **)&dcols, (size_t)R * C * 4) == hipSuccess &&
         hipMemcpy(dcols, cols, (size_t)R * C * 4, hipMemcpyHostToDevice) == hipSuccess &&
         ledger_malloc(f->ledger, (void **)&dt, (size_t)R * VR * 4) == hipSuccess &&
         ledger_malloc(f->ledger, (void **)&db, (size_t)C * 4) == hipSuccess &&
         hipMemcpy(db, hb, (size_t)C * 4, hipMemcpyHostToDevice) == hipSuccess &&
         ink2_mv(f->w->output, f->output, dcols, R, dt) && ink2_dalloc(f, &d->fold, Q8_0_BYTES((uint64_t)VR * R)) &&
         ink2_transpose_q8_0(dt, R, VR, d->fold, NULL) && ink2_dalloc(f, (void **)&d->fold_b, (uint64_t)VR * 4) &&
         ink2_mv(f->w->output, f->output, db, 1, d->fold_b) && hipDeviceSynchronize() == hipSuccess;
  }
  free(fw), free(rnn), free(hw), free(hb), free(cols);
  void *tmp[] = {dcols, dt, db}; /* (the fold's staging) */
  for (size_t i = 0; i < sizeof tmp / sizeof *tmp; i++)
    if (tmp[i])
      ledger_free(f->ledger, tmp[i]);
  if (!ok)
    return osmos_fail(err, "the drafter: the drafter's mixtures, Markov projections or fold not made");
  const AttnCoreDesc ad = mtp_desc(f, 0, B); /* (every layer's scratch the same: its heads and block) */
  struct
  {
    void **p;
    uint64_t bytes;
  } b[] = {
      {(void **)&d->taps, (uint64_t)T * m->n_taps * C * 4}, {(void **)&d->mix, (uint64_t)T * C * 4},
      {(void **)&d->kctx, (uint64_t)T * KV * 4}, {(void **)&d->vctx, (uint64_t)T * KV * 4},
      {(void **)&d->x, (uint64_t)NB * C * 4}, {(void **)&d->res, (uint64_t)NB * C * 4}, {(void **)&d->nrm, (uint64_t)NB * C * 4},
      {(void **)&d->q, (uint64_t)NB * Q * 4}, {(void **)&d->kb, (uint64_t)NB * KV * 4}, {(void **)&d->vb, (uint64_t)NB * KV * 4},
      {(void **)&d->att, (uint64_t)NB * Q * 4}, {(void **)&d->ob, (uint64_t)NB * C * 4}, {(void **)&d->g, (uint64_t)NB * F * 4},
      {(void **)&d->u, (uint64_t)NB * F * 4}, {(void **)&d->hf, (uint64_t)NB * 2 * C * 4},
      {(void **)&d->inv, (uint64_t)NB * 3 * R * 4}, {(void **)&d->vec, (uint64_t)N * 2 * R * 4}, {(void **)&d->p, (uint64_t)N * 3 * R * 4},
      {(void **)&d->state, (uint64_t)N * R * 4}, {(void **)&d->latent, (uint64_t)N * R * 4}, {(void **)&d->corr, (uint64_t)N * VR * 4},
      {(void **)&d->base, (uint64_t)NB * VR * 4}, {(void **)&d->lg, (uint64_t)N * ink2_mtp_pick_scratch()},
      {(void **)&d->probs, NB * 4}, {(void **)&d->scr, (uint64_t)N * attn_core_scratch(&ad)},
      {(void **)&d->f_rnn, (uint64_t)N * C * 4},
      {(void **)&d->pos, NB * 4}, {(void **)&d->prev, N * 4}, {(void **)&d->ids, NB * 4},
      {&d->x16, (uint64_t)X16 * wide * 2}, {(void **)&d->overflow, 4},
  };
  for (size_t i = 0; i < sizeof b / sizeof *b; i++)
    if (!ink2_dalloc(f, b[i].p, b[i].bytes))
      return osmos_fail(err, "the drafter: GPU memory refused (the drafter's buffers)");
  {
    const uint32_t total_pages = kv_pool_total(f->kv_pool);
    const uint64_t mb = (uint64_t)total_pages * KV_PAGE_TOKENS * KV * sizeof(uint16_t);
    for (int l = 0; l < m->n_layers; l++)
    {
      if (m->local[l])
        continue;
      if (!ink2_dalloc(f, (void **)&f->mk_pool[l], mb) || !ink2_dalloc(f, (void **)&f->mv_pool[l], mb))
        return osmos_fail(err, "the drafter: GPU memory refused (the drafter's KV cache pool)");
      f->kv_bytes += 2 * mb;
    }
  }
  for (int l = 0; l < m->n_layers; l++)
  {
    const AttnCoreDesc ld = mtp_desc(f, l, B);
    if (!(d->attn[l] = attn_core_create(&ld, d->scr, (uint64_t)N * attn_core_scratch(&ad), err)))
      return false;
  }
  if (!gpu_bufs_host(&f->bufs, f->ledger, &d->pin_pos, (uint64_t)NB * 4) ||
      !gpu_bufs_host(&f->bufs, f->ledger, &d->pin_y, (uint64_t)N * 4) ||
      !gpu_bufs_host(&f->bufs, f->ledger, &d->pin_ids, (uint64_t)NB * 4) ||
      !gpu_bufs_host(&f->bufs, f->ledger, &d->pin_probs, (uint64_t)NB * 4) ||
      !gpu_bufs_host(&f->bufs, f->ledger, &d->pin_overflow, 4) ||
      !(d->ev = gpu_event_create()))
    return osmos_fail(err, "the drafter: pinned staging or wait event refused");
  *d->pin_overflow = 0;
  d->ovf = (OverflowFlag){d->overflow, 4, false, d->pin_overflow};
  return overflow_reset(&d->ovf, err);
}

bool ink2_mtp_seq_make(Ink2Seq *s)
{
  const Ink2Forward *f = s->f;
  const uint32_t KV = kvw(f->mtp);
  for (int l = 0; l < f->mtp->n_layers; l++)
  {
    s->mrows[l] = ring_rows(f, l);
    if (!s->mrows[l]) /* full MTP layer: shared f->mk_pool / f->mv_pool via s->kv */
      continue;
    const uint64_t bytes = (uint64_t)s->mrows[l] * KV * 2;
    if (ledger_malloc(f->ledger, (void **)&s->mk[l], bytes) != hipSuccess ||
        ledger_malloc(f->ledger, (void **)&s->mv[l], bytes) != hipSuccess)
      return false;
  }
  s->mfrom = s->mend = 0, s->mlast_ok = false;
  return ledger_malloc(f->ledger, (void **)&s->mlast, (uint64_t)f->mtp->n_taps * f->mtp->n_embd * 4) == hipSuccess;
}

void ink2_mtp_seq_free(Ink2Seq *s)
{
  OsmosLedger *l = s->f->ledger;
  for (int i = 0; i < INK2_MTP_MAX_LAYERS; i++)
  {
    if (s->mk[i])
      ledger_free(l, s->mk[i]);
    if (s->mv[i])
      ledger_free(l, s->mv[i]);
  }
  if (s->mlast)
    ledger_free(l, s->mlast);
}

bool ink2_mtp_tap(Ink2Forward *f, int slot, const float *x, uint32_t n, uint32_t row0)
{
  const uint32_t C = (uint32_t)f->mtp->n_embd, K = (uint32_t)f->mtp->n_taps;
  return hipMemcpy2DAsync(f->md.taps + ((uint64_t)row0 * K + (uint32_t)slot) * C, (uint64_t)K * C * 4, x,
                          (uint64_t)C * 4, (uint64_t)C * 4, n, hipMemcpyDeviceToDevice, NULL) == hipSuccess;
}

/* a pass's lanes' blocks: lane i's B rows from its sequence's position (async pinned H2D) */
static bool lane_positions(Ink2Forward *f, Ink2Seq *const *s, uint32_t lanes, uint32_t B)
{
  Ink2MtpDev *d = &f->md;
  for (uint32_t i = 0; i < lanes; i++)
    for (uint32_t r = 0; r < B; r++)
      d->pin_pos[i * B + r] = s[i]->pos + (int32_t)r;
  return hipMemcpyAsync(d->pos, d->pin_pos, (size_t)lanes * B * 4, hipMemcpyHostToDevice, NULL) == hipSuccess;
}

bool ink2_seq_seed(Ink2Forward *f, Ink2Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  if (f && f->df)
    return ink2_df_seed(f, s, from, to, err);
  if (!f || !s || s->f != f || !f->mtp)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (s->failed)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another");
  if (!overflow_settle(&f->md.ovf, err)) /* (a reset the drafter owes: refused with its cause while it fails) */
    return false;
  if (from >= to)
    return true;
  if (from < s->tap_pos0 || to > s->pos || (uint32_t)(to - s->tap_pos0) > f->max_tokens)
    return osmos_fail(err, "positions not of the sequence's last step, or past its position");
  if (!s->tap_step || s->tap_step != f->steps) /* the taps every step overwrites - another sequence's step since, or a
                                                 load (none since): its rings built from another's rows */
    return osmos_fail(err, "a seed after another step, or a load: the taps are not this sequence's (step it first)");
  const Ink2Mtp *m = f->mtp;
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, KV = kvw(m), K = (uint32_t)m->n_taps, n = (uint32_t)(to - from);
  const float *taps = d->taps + ((uint64_t)s->tap_row0 + (uint32_t)(from - s->tap_pos0)) * K * C;
  /* the context: the positions seeded since the last gap (committed only after GPU work succeeds) */
  const int32_t new_mfrom = (from > s->mend || from < s->mfrom) ? from : s->mfrom;
  bool ok = true;
  /* seed all n tokens per drafter layer in one full batch (d->mix/kctx/vctx hold max_tokens; f->x16 holds
     MM_MAX_TOKENS chunks for mm_tokens; q4x_df_rope_from computes pos0 + t on-device with zero H2D copies) */
  for (int l = 0; ok && l < m->n_layers; l++)
  {
    const Ink2MtpLayer *L = &m->layer[l];
    const uint32_t type = ink2_type(L->k_ctx), cols = (uint32_t)L->k_ctx->dims[0],
                   r0 = (uint32_t)L->k_ctx->dims[1], r1 = (uint32_t)L->v_ctx->dims[1];
    const bool mm = ink2_mm_takes(f, type, r0, cols) && ink2_type(L->v_ctx) == type &&
                    (uint32_t)L->v_ctx->dims[0] == cols && ink2_mm_takes(f, type, r1, cols);
    ok = ink2_mtp_mix(taps, K, d->alpha + (size_t)l * K, n, C, d->mix, NULL) &&
         ops_rms(d->mix, C, C, d->dflare[l], m->eps, n, d->mix, C, NULL) &&
         (mm ? mm_tokens(type, d->wkc[l], r0, d->kctx, r0, d->wvc[l], r1, d->vctx, r1, cols, d->mix, cols, n, f->x16,
                         d->overflow, false, NULL)
             : ink2_mv(L->k_ctx, d->wkc[l], d->mix, n, d->kctx) && ink2_mv(L->v_ctx, d->wvc[l], d->mix, n, d->vctx)) &&
         ops_rms(d->kctx, INK2_MTP_HEAD, INK2_MTP_HEAD, d->k_norm_ctx[l], m->eps, n * (uint32_t)m->n_kv_heads,
                 d->kctx, INK2_MTP_HEAD, NULL) &&
         q4x_df_rope_from(d->kctx, n, (uint32_t)m->n_kv_heads, KV, from, m->rope_base, NULL) &&
         (m->local[l] ? (ink2_mtp_kv_put(s->mk[l], s->mrows[l], d->kctx, n, KV, from, NULL) &&
                         ink2_mtp_kv_put(s->mv[l], s->mrows[l], d->vctx, n, KV, from, NULL))
                      : (ink2_mtp_kv_put_paged(f->mk_pool[l], s->kv.d_pages, KV_PAGE_TOKENS, d->kctx, n, KV, from,
                                               NULL) &&
                         ink2_mtp_kv_put_paged(f->mv_pool[l], s->kv.d_pages, KV_PAGE_TOKENS, d->vctx, n, KV, from,
                                               NULL)));
  }
  ok = ok && hipMemcpyAsync(s->mlast, taps + (uint64_t)(n - 1) * K * C, (uint64_t)K * C * 4, hipMemcpyDeviceToDevice,
                            NULL) == hipSuccess &&
       overflow_read(&d->ovf, NULL) && gpu_stream_wait(d->ev, NULL, n <= MV_MAX_TOKENS);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the drafter's context)");
  if (*d->pin_overflow)
    return overflow_reset(&d->ovf, NULL), osmos_fail(err, "the drafter's context past f16's range");
  s->mfrom = new_mfrom;
  s->mend = to, s->mlast_ok = true;
  return true;
}

/* a drafter layer over the block (B rows at positions pos .. ; d->x its input on the first, d->ob the last's MLP) */
/* a drafter layer over a pass's lanes' blocks (lane i's B rows from i * B; d->x their input on the first, d->ob the
   last's MLP): its matrices once over them all, each lane's attention on its own ring */
static bool layer(Ink2Forward *f, Ink2Seq *const *s, uint32_t lanes, int l, uint32_t B)
{
  const Ink2Mtp *m = f->mtp;
  const Ink2MtpLayer *L = &m->layer[l];
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, KV = kvw(m), Q = qw(m), H = (uint32_t)m->n_heads,
                 KH = (uint32_t)m->n_kv_heads, F = (uint32_t)m->ff, n = lanes * B;
  bool ok = true;
  if (l == 0) /* residual the input, normed */
    ok = hipMemcpyAsync(d->res, d->x, (uint64_t)n * C * 4, hipMemcpyDeviceToDevice, NULL) == hipSuccess;
  else /* residual += the last MLP's */
    ok = ink2_axpy(d->res, d->ob, (uint64_t)n * C, 1.0f, NULL);
  bool held = false, att = false, post = false, act = false;
  ok = ok && ops_rms(d->res, C, C, d->in_norm[l], m->eps, n, d->nrm, C, NULL) &&
       dmat(f, L->q, d->wq[l], d->q, NULL, NULL, NULL, d->nrm, n, &held) &&
       dmat(f, L->k, d->wk[l], d->kb, L->v, d->wv[l], d->vb, d->nrm, n, &held) &&
       ops_rms(d->q, INK2_MTP_HEAD, INK2_MTP_HEAD, d->q_norm[l], m->eps, n * H, d->q, INK2_MTP_HEAD, NULL) &&
       ops_rms(d->kb, INK2_MTP_HEAD, INK2_MTP_HEAD, d->k_norm[l], m->eps, n * KH, d->kb, INK2_MTP_HEAD, NULL) &&
       q4x_df_rope(d->q, n, H, Q, d->pos, m->rope_base, NULL) &&
       q4x_df_rope(d->kb, n, KH, KV, d->pos, m->rope_base, NULL);
  AttnStep ast[INK2_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
  {
    const int32_t pos = s[i]->pos;
    int32_t from = s[i]->mfrom;
    if (m->local[l] && (int64_t)pos - from > (int64_t)s[i]->mrows[l]) /* the local ring's newest */
      from = pos - (int32_t)s[i]->mrows[l];
    const uint64_t r0 = (uint64_t)i * B;
    ast[i] = (AttnStep){.q = d->q + r0 * Q, .n_tok = B, .pos0 = (uint32_t)pos, .out = d->att + r0 * Q,
                        .keys = {.k = m->local[l] ? s[i]->mk[l] : f->mk_pool[l],
                                 .v = m->local[l] ? s[i]->mv[l] : f->mv_pool[l],
                                 .key0 = (uint32_t)from,
                                 .own_k = d->kb + r0 * KV,
                                 .own_v = d->vb + r0 * KV,
                                 .block_table = m->local[l] ? NULL : s[i]->kv.d_pages}};
  }
  ok = ok && attn_core_run_many(d->attn[l], ast, lanes, NULL);
  return ok && dmat(f, L->o, d->wo[l], d->ob, NULL, NULL, NULL, d->att, n, &att) &&
         ink2_axpy(d->res, d->ob, (uint64_t)n * C, 1.0f, NULL) &&
         ops_rms(d->res, C, C, d->post_norm[l], m->eps, n, d->nrm, C, NULL) &&
         dmat(f, L->gate, d->wgate[l], d->g, L->up, d->wup[l], d->u, d->nrm, n, &post) &&
         q4x_swiglu(d->g, d->u, (uint64_t)n * F, d->g, NULL, NULL) &&
         dmat(f, L->down, d->wdown[l], d->ob, NULL, NULL, NULL, d->g, n, &act);
}

bool ink2_seq_draft_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                        float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                        char err[OSMOS_ERR])
{
  if (f && f->df)
  {
    if (!s || !y || !counts || !lanes || lanes > INK2_DRAFT_LANES || (max && (!drafts || !conf || stride < max)))
      return osmos_fail(err, "no forward with a drafter, no sequences or room, or not 1 .. INK2_DRAFT_LANES of them");
    for (uint32_t i = 0; i < lanes; i++)
      for (uint32_t j = 0; j < i; j++)
        if (s[j] == s[i])
          return osmos_fail(err, "a sequence twice");
    for (uint32_t i = 0; i < lanes; i++)
    {
      const int k = ink2_df_draft(f, s[i], y[i], max, conf_min, cum_min, drafts + (uint64_t)i * stride,
                                  conf + (uint64_t)i * stride, err);
      if (k < 0)
        return false;
      counts[i] = k;
    }
    return true;
  }
  if (!f || !f->mtp || !s || !y || !counts || !lanes || lanes > INK2_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, no sequences or room, or not 1 .. INK2_DRAFT_LANES of them");
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "a sequence of another forward");
    if (s[i]->failed)
      return osmos_fail(err, "a sequence after a failed step: load it, or make another");
    if (y[i] < 0 || y[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "a token not of the vocabulary");
    if (s[i]->mend != s[i]->pos || s[i]->mfrom >= s[i]->mend || !s[i]->mlast_ok)
      return osmos_fail(err, "the drafter's context not seeded to the sequence's position");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    counts[i] = 0;
  }
  if (!overflow_settle(&f->md.ovf, err))
    return false;
  const Ink2Mtp *m = f->mtp;
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, B = (uint32_t)m->block, R = (uint32_t)m->rank, K = (uint32_t)m->n_taps,
                 VR = (uint32_t)f->w->output->dims[1], V = (uint32_t)f->w->geo.n_vocab, n = lanes * B;
  const uint32_t steps = max < B - 1 ? max : B - 1;
  if (!steps)
    return true;
  bool held = false;
  /* each lane's block: its anchor's normed embedding (the target's; row i * B), then mask rows */
  memcpy(d->pin_y, y, (size_t)lanes * 4);
  bool ok = lane_positions(f, s, lanes, B) &&
            hipMemcpyAsync(d->prev, d->pin_y, (size_t)lanes * 4, hipMemcpyHostToDevice, NULL) == hipSuccess &&
            ops_embed(f->w->embed->type, f->embed, C, d->prev, lanes, 1, d->nrm, NULL) &&
            ops_rms(d->nrm, C, C, f->embed_norm, f->w->geo.rms_eps, lanes, d->x, B * C, NULL) &&
            ink2_mtp_fill_mask(d->x, d->mask, lanes, B, C, NULL);
  for (int l = 0; ok && l < m->n_layers; l++)
    ok = layer(f, s, lanes, l, B);
  /* the final norm, each lane's features (its last context position's taps mixed), the steps' invariant packed
     beside the draft rows (skipping unused row 0 per lane in the LM head via dead buffer d->x) */
  const float *mlasts[INK2_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
    mlasts[i] = s[i]->mlast;
  ok = ok && ink2_axpy(d->res, d->ob, (uint64_t)n * C, 1.0f, NULL) &&
       ops_rms(d->res, C, C, d->norm, m->eps, n, d->nrm, C, NULL) &&
       ink2_mtp_mix_ptrs(mlasts, lanes, K, d->alpha + (size_t)m->n_layers * K, C, d->f_rnn, NULL) &&
       ops_rms(d->f_rnn, C, C, d->m_dflare, m->eps, lanes, d->f_rnn, C, NULL) &&
       ink2_mtp_pack_hf(d->nrm, d->f_rnn, lanes, B, steps, C, d->hf, d->x, NULL) &&
       dmat(f, f->w->output, f->output, d->base, NULL, NULL, NULL, d->x, lanes * steps, &held) &&
       mv_strided(T_F32, d->w_hf, 3 * R, 2 * C, d->hf, 2 * C, lanes * steps, d->inv, 3 * R, NULL) &&
       hipMemsetAsync(d->state, 0, (uint64_t)lanes * R * 4, NULL) == hipSuccess;
  /* the Markov steps: every lane's together in batched launches - the state projection and the fold (the head's rank
     columns, read whole a step) once for them all, each lane's input, update and pick batched across lanes */
  for (uint32_t st = 0; ok && st < steps; st++)
  {
    ok = ink2_mtp_markov_in_many(d->state, d->w1, st ? d->ids + st - 1 : d->prev, st ? B : 1, lanes, R, d->vec, NULL) &&
         mv_run(T_F32, d->w_sp, 3 * R, 2 * R, d->vec, lanes, d->p, NULL) &&
         ink2_mtp_markov_gru_many(d->p, d->inv + (uint64_t)st * 3 * R, steps * 3 * R, d->rnn_b, lanes, R, d->state,
                                  d->latent, NULL) &&
         mv_run(T_Q8_0, d->fold, VR, R, d->latent, lanes, d->corr, NULL) &&
         ink2_mtp_markov_pick_many(d->base + (uint64_t)st * VR, steps * VR, d->corr, VR, d->fold_b,
                                   f->w->geo.logit_softcap, V, lanes, d->lg, d->ids + st, B, d->probs + st, B, NULL);
  }
  ok = ok && hipMemcpyAsync(d->pin_ids, d->ids, (size_t)n * 4, hipMemcpyDeviceToHost, NULL) == hipSuccess &&
       hipMemcpyAsync(d->pin_probs, d->probs, (size_t)n * 4, hipMemcpyDeviceToHost, NULL) == hipSuccess &&
       overflow_read(&d->ovf, NULL) && gpu_stream_wait(d->ev, NULL, true);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (a draft)");
  if (*d->pin_overflow) /* past f16's range: no drafts this pass (a plain round: the answers the same), never the lanes' failure */
  {
    for (uint32_t i = 0; i < lanes; i++)
      counts[i] = 0;
    return overflow_reset(&d->ovf, err);
  }
  for (uint32_t i = 0; i < lanes; i++) /* each lane's drafts while they hold (draft_accept) */
  {
    float cum = 1.0f;
    int k = 0;
    for (; k < (int)steps && draft_accept(d->pin_probs[i * B + k], conf_min, cum_min, &cum); k++)
      drafts[(uint64_t)i * stride + k] = d->pin_ids[i * B + k], conf[(uint64_t)i * stride + k] = d->pin_probs[i * B + k];
    counts[i] = k;
  }
  return true;
}

int ink2_seq_draft(Ink2Forward *f, Ink2Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                   float *conf, char err[OSMOS_ERR])
{
  if (f && f->df)
    return ink2_df_draft(f, s, y, max, conf_min, cum_min, drafts, conf, err);
  int n = 0;
  return ink2_seq_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &n, err) ? n : -1;
}
