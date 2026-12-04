/* DSpark, MiniCPM5's drafter, through the shared drafter's loader (osmos/q4x/dflash.h, q4x_dflash_create_for):
   OpenBMB's GGUF (openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF @fbb7871, llama.cpp's architecture dflash) read as its
   config.json states - 5 layers of 2048, 32 / 2 heads of 128, a block of 7 drafted from the anchor, the target's
   layers 1, 7, 13, 19, 25 (the file's inputs of 2, 8, 14, 20, 26), mask token 5, a rank-256 markov head as the
   selector's rows, a confidence head, no convolutions - then the file edited in memory, each refusal's cause named.
   OSMOS_TEST_MC5_DSPARK: the GGUF, else ~/Models/minicpm5/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf. skipped without */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"

#define DRAFT "%s/Models/minicpm5/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf"
#define T_F32 0

static Gguf *draft;
static const Q4xDflashTarget mc5 = {2048, 130560, 28, 0, false};

static GgufKv *kv(const char *key)
{
  GgufKv *k = (GgufKv *)gguf_kv(draft, key);
  assert(k);
  return k;
}

static GgufTensor *tensor(const char *name)
{
  GgufTensor *t = (GgufTensor *)gguf_tensor(draft, name);
  assert(t);
  return t;
}

static void refused_for(const Q4xDflashTarget *t, const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create_for(draft, t, err);
  if (d || !strstr(err, needle))
  {
    printf("  %s: %s (err \"%s\", wanted \"%s\")\n", what, d ? "ACCEPTED" : "wrong reason", err, needle);
    exit(1);
  }
  printf("    %-48s -> %s\n", what, err);
}

static void refused(const char *what, const char *needle) { refused_for(&mc5, what, needle); }

static void test_real(void)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create_for(draft, &mc5, err);
  if (!d)
    printf("  refused: %s\n", err);
  assert(d);
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2048 && g->n_heads == 32 && g->n_kv_heads == 2 && g->head_dim == 128);
  assert(g->ff == 8192 && g->n_vocab == 130560 && g->valid_vocab == 130560);
  assert(g->block == 7 && g->mask_token == 5 && g->from_anchor && g->confidence);
  assert(g->n_taps == 5 && g->taps[0] == 1 && g->taps[1] == 7 && g->taps[2] == 13 && g->taps[3] == 19 &&
         g->taps[4] == 25);
  assert(g->conv_group == 0 && !g->sel_hidden && g->sel_rank == 256 && g->sel_top_k == Q4X_DFLASH_TOPK_MAX);
  assert(g->window == Q4X_DFLASH_WINDOW_MAX && g->softcap == 0.0f && !g->final_tap);
  assert(g->eps > 0.99e-6f && g->eps < 1.01e-6f && g->rope_base == 5e6f);
  /* the markov head the selector's rows: W1 the previous token's (pred), W2 the candidate's (succ); no projection */
  assert(d->sel_pred == gguf_tensor(draft, "markov_w1.weight") && d->sel_succ == gguf_tensor(draft, "markov_w2.weight"));
  assert(!d->sel_proj && d->conf_proj && d->conf_bias && d->conf_proj->dims[0] == 2048u + 256u);
  assert(d->fc && d->hidden_norm == gguf_tensor(draft, "enc.output_norm.weight") && d->output_norm);
  for (int l = 0; l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &d->layer[l];
    assert(L->q && L->k && L->v && L->out && L->q_norm && L->k_norm && L->gate && L->up && L->down);
    assert(!L->attn_conv && !L->attn_conv_proj && !L->ffn_conv && !L->ffn_conv_proj);
  }
  printf("  DSpark: %d layers, block %d from the anchor, taps 1 7 13 19 25, markov rank %d, confidence head\n",
         g->n_layers, g->block, g->sel_rank);
  q4x_dflash_destroy(d);
}

static void test_refusals(void)
{
  printf("  refused:\n");
  Q4xDflashTarget t = mc5;
  t.n_vocab = 151936;
  refused_for(&t, "another target's vocabulary", "vocab");
  t = mc5, t.n_layers = 24;
  refused_for(&t, "a target with fewer layers than its taps", "dflash.target_layers");

  GgufKv *k = kv("dflash.block_size");
  k->v.u = Q4X_DFLASH_BLOCK_MAX + 1;
  refused("a block past Q4X_DFLASH_BLOCK_MAX", "dflash.block_size");
  k->v.u = 7;

  k = kv("dflash.sample_from_anchor");
  k->v.u = 0;
  refused("not drafted from the anchor", "dflash.sample_from_anchor");
  k->v.u = 1;

  k = kv("dflash.has_confidence_head");
  k->v.u = 0;
  refused("no confidence head", "dflash.has_confidence_head");
  k->v.u = 1;

  k = kv("dflash.target_layers");
  int32_t *taps = (int32_t *)k->v.items, was = taps[0];
  taps[0] = 0; /* the embedding's output: no layer before it */
  refused("a tap at the embedding", "dflash.target_layers");
  taps[0] = taps[1];
  refused("taps out of order", "dflash.target_layers");
  taps[0] = was;

  k = kv("dflash.attention.key_length");
  k->v.u = 64;
  refused("a head not the kernel's 128", "dflash.attention.key_length");
  k->v.u = 128;

  k = kv("tokenizer.ggml.mask_token_id");
  k->v.u = 130560;
  refused("a mask token past the vocabulary", "mask_token_id");
  k->v.u = 5;

  GgufTensor *x = tensor("markov_w2.weight");
  x->name[0] = 'X';
  refused("the markov head's W2 missing", "markov_w2.weight: missing");
  x->name[0] = 'm';

  x = tensor("conf_proj.weight");
  x->dims[0] = 2048;
  refused("a confidence head without the markov row", "conf_proj.weight: of another shape");
  x->dims[0] = 2048 + 256;

  x = tensor("conf_proj.bias");
  uint32_t ty = x->type;
  x->type = 30;
  refused("the confidence bias not F32", "conf_proj.bias");
  x->type = ty;

  x = tensor("blk.2.attn_q_norm.weight");
  x->name[0] = 'X';
  refused("a layer's q norm missing", "blk.2.attn_q_norm.weight: missing");
  x->name[0] = 'b';

  x = tensor("enc.output_norm.weight");
  char *was_name = x->name;
  x->name = (char *)"hidden_norm.weight";
  refused("DFlash2's hidden norm name in a DSpark file", "enc.output_norm.weight: missing");
  x->name = was_name;
  (void)T_F32;
}

int main(void)
{
  printf("[test_mc5_dspark] start\n");
  char path[512], gerr[OSMOS_ERR] = "";
  if (getenv("OSMOS_TEST_MC5_DSPARK"))
    snprintf(path, sizeof path, "%s", getenv("OSMOS_TEST_MC5_DSPARK"));
  else
    snprintf(path, sizeof path, DRAFT, getenv("HOME") ? getenv("HOME") : "");
  if (!(draft = gguf_create(path, gerr)))
  {
    printf("  DSpark's GGUF: not on this machine, skipped (%s)\n", gerr);
    printf("[test_mc5_dspark] ok\n");
    return 0;
  }
  test_real();
  test_refusals();
  test_real(); /* every edit put back: the file as it was */
  gguf_destroy(draft);
  printf("[test_mc5_dspark] ok\n");
  return 0;
}
