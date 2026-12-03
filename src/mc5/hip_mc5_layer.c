/* a MiniCPM5 layer's blocks (transformers' MiniCPM5MoeDecoderLayer): gated attention - q and its gate from their
   matrices, the whole head roped (no q/k norm), the paged Q8_0 cache, sigmoid(gate) a value times the output - then the
   MLP (the dense SwiGLU, or the MoE: mc5_moe), each added into the residual, the next norm after. every op a token's
   own sums: its bits whatever the step */
#include <math.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "mc5_impl.h"

bool mc5_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool mc5_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

bool mc5_mat(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read)
{
  const void *w = mc5_dev(f, t);
  if (read && mm_known(t->type) && mm_fits(t->type, rows, cols))
    return mm_tokens(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false, f->st);
  return mv_strided(t->type, w, rows, cols, x, cols, n, y, rows, f->st);
}

bool mc5_seen(Mc5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (hipStreamSynchronize((hipStream_t)f->st) != hipSuccess)
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

/* every run's q and k roped (no norms) and its K and V rows into its pages, then the attention over each run's
   positions, the gate a value, into att; the output projection into y */
static bool attention(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = H * hd, kv = KV * hd;
  bool ok = mc5_seen(f, "attn_x", l, f->xn, (uint64_t)n * D, false) && mc5_mat(f, L->q, q, D, f->xn, n, f->q, read) &&
            mc5_mat(f, L->gate, q, D, f->xn, n, f->gate, read) && mc5_mat(f, L->k, kv, D, f->xn, n, f->k, read) &&
            mc5_mat(f, L->v, kv, D, f->xn, n, f->v, read);
  Q4xQkRun qr[MC5_MAX_RUNS];
  Q4xKvPutRun pr[MC5_MAX_RUNS];
  AttnStep st[MC5_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    Mc5Seq *s = run[r].s;
    qr[r] = (Q4xQkRun){f->q + o * q, f->k + o * kv, f->qr + o * q, NULL, f->kr + o * kv, run[r].len, s->pos};
    pr[r] = (Q4xKvPutRun){.k = f->kr + o * kv, .v = f->v + o * kv, .kc = f->kc[l], .vc = f->vc[l],
                          .n_tok = run[r].len, .pos0 = s->pos, .block_table = s->kv.d_pages,
                          .page_size = KV_PAGE_TOKENS};
    st[r] = (AttnStep){.q = f->qr + o * q, .n_tok = run[r].len, .pos0 = (uint32_t)s->pos,
                       .keys = {.k = f->kc[l], .v = f->vc[l], .n_keys = f->max_ctx, .block_table = s->kv.d_pages},
                       .gate = f->gate + o * q, .out = f->att + o * q, .read = read};
  }
  return ok && q4x_qk_runs(qr, runs, H, KV, hd, &f->rope, NULL, NULL, 0.0f, f->st) &&
         q4x_kv_put_runs(pr, runs, kv, f->st) && attn_core_run_many(f->attn, st, runs, f->st) &&
         mc5_seen(f, "attn_out_x", l, f->att, (uint64_t)n * q, false) && mc5_mat(f, L->out, D, q, f->att, n, f->y, read);
}

/* the dense layer's SwiGLU on xn into y */
static bool dense(Mc5Forward *f, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  return mc5_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) && mc5_mat(f, L->ffn_gate, ff, D, f->xn, n, f->ga, read) &&
         mc5_mat(f, L->ffn_up, ff, D, f->xn, n, f->up, read) && ops_swiglu(f->ga, f->up, ff, INFINITY, NULL, n, f->act, f->st) &&
         mc5_seen(f, "ffn_down_x", l, f->act, (uint64_t)n * ff, false) &&
         mc5_mat(f, L->ffn_down, D, ff, f->act, n, f->y, read);
}

/* y into the residual, then h normed (w) into xn - none past the last layer */
static bool residual(Mc5Forward *f, uint32_t n, const GgufTensor *w)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd;
  return ops_add(f->h, f->y, (uint64_t)n * D, f->st) &&
         (!w || ops_rms(f->h, D, D, mc5_fv(f, w), g->rms_eps, n, f->xn, D, f->st));
}

bool mc5_layer(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const GgufTensor *next = l + 1 < g->n_layers ? f->w->layer[l + 1].attn_norm : NULL;
  return attention(f, run, runs, n, l, read) && residual(f, n, L->ffn_norm) &&
         (l < g->n_dense ? dense(f, n, l, read) : mc5_moe(f, n, l, read)) && residual(f, n, next);
}
