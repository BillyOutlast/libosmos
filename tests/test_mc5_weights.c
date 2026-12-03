/* MiniCPM5's weights (osmos/mc5/weights.h) on OpenBMB's GGUF (llama.cpp b12847's layout): the geometry the release's
   config.json states (openbmb/MiniCPM5-15B-A2.5B @7fb38b9: 28 layers, 32 / 2 heads of 128, rope base 5e6, layer 0
   dense, 160 experts of 512, 16 a token, one shared, scale 3.66), each layer's kind its tensors, then the file edited
   in memory - a key out of range or another router, a tensor missing, of another shape or type, a tensor no role
   takes - each refused, its cause named. OSMOS_TEST_MC5: the GGUF, else
   ~/Models/minicpm5/q4km/MiniCPM5-15B-A2.5B-Q4_K_M.gguf. the tensors' data is never read: a sparse file of the header
   alone is enough (`head -c 8000000 FILE > H; truncate -s SIZE H`). skipped without */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/mc5/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

#define T_Q8_0 8
#define T_BF16 30
#define MODEL "%s/Models/minicpm5/q4km/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
#define ARCH "minicpm5_moe."

static Gguf *model;

static GgufTensor *tensor(const char *name)
{
  GgufTensor *t = (GgufTensor *)gguf_tensor(model, name);
  assert(t);
  return t;
}

static GgufKv *kv(const char *key)
{
  GgufKv *k = (GgufKv *)gguf_kv(model, key);
  assert(k);
  return k;
}

static bool accepted(void)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Mc5Weights *w = mc5_weights_create(model, err);
  if (!w)
    printf("    refused: %s\n", err);
  mc5_weights_destroy(w);
  return w != NULL;
}

static void refused(const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Mc5Weights *w = mc5_weights_create(model, err);
  if (w || !strstr(err, needle))
  {
    printf("  %s: %s (err \"%s\", wanted \"%s\")\n", what, w ? "ACCEPTED" : "wrong reason", err, needle);
    exit(1);
  }
  printf("    %-56s -> %s\n", what, err);
}

static void test_real(const Mc5Weights *w)
{
  const Mc5Geometry *g = &w->geo;
  assert(g->n_layers == 28 && g->n_embd == 2048 && g->n_vocab == 130560 && g->n_ff == 8192);
  assert(g->native_ctx == 524288 && g->rms_eps > 0.99e-6f && g->rms_eps < 1.01e-6f);
  assert(g->n_heads == 32 && g->n_kv_heads == 2 && g->head_dim == 128 && g->rope_dim == 128);
  assert(g->rope_base == 5e6f);
  assert(g->n_dense == 1 && g->n_experts == 160 && g->n_used == 16 && g->ff_exp == 512 && g->n_shexp == 1);
  assert(g->expert_scale > 3.6599f && g->expert_scale < 3.6601f);
  for (int l = 0; l < g->n_layers; l++)
  {
    const Mc5Layer *L = &w->layer[l];
    /* every layer: gated attention, the gate its own matrix as wide as q */
    assert(L->attn_norm && L->q && L->gate && L->k && L->v && L->out && L->ffn_norm);
    assert(L->q->dims[1] == 4096u && L->gate->dims[1] == 4096u && L->k->dims[1] == 256u && L->out->dims[0] == 4096u);
    /* layer 0 dense, the rest the MoE with its shared expert */
    if (l < g->n_dense)
      assert(L->ffn_gate && L->ffn_up && L->ffn_down && !L->router && !L->exp_gate && !L->sh_gate);
    else
      assert(!L->ffn_gate && L->router && L->router_bias && L->exp_gate && L->exp_up && L->exp_down && L->sh_gate &&
             L->sh_up && L->sh_down && L->exp_gate->dims[2] == 160u && L->router->type == QTYPE_F32 &&
             L->router_bias->type == QTYPE_F32);
  }
  assert(w->embed && w->output && w->output_norm && w->output->dims[1] == 130560u);
  printf("  %d layers (%d dense), %d wide, heads %d / %d of %d, rope %d base %.0f; %d experts of %d, %d a token, "
         "%d shared, x%.2f\n",
         g->n_layers, g->n_dense, g->n_embd, g->n_heads, g->n_kv_heads, g->head_dim, g->rope_dim, g->rope_base,
         g->n_experts, g->ff_exp, g->n_used, g->n_shexp, g->expert_scale);
}

static void edit_u(const char *key, uint64_t bad, const char *what)
{
  GgufKv *k = kv(key);
  const uint64_t was = k->v.u;
  k->v.u = bad;
  refused(what, key + strlen(ARCH));
  k->v.u = was;
}

static void test_kv(void)
{
  printf("  metadata refused:\n");
  GgufKv *k = kv("general.architecture");
  k->v.s[0] = 'X';
  refused("another architecture", "general.architecture");
  k->v.s[0] = 'm';
  edit_u(ARCH "block_count", MC5_MAX_LAYERS + 1, "more blocks than this build keeps");
  edit_u(ARCH "expert_gating_func", 1, "a softmax router");
  edit_u(ARCH "expert_weights_norm", 0, "the picked experts' weights not normalized");
  edit_u(ARCH "expert_used_count", 17, "17 experts a token (past the router's top-k)");
  edit_u(ARCH "expert_used_count", 161, "more picked than experts");
  edit_u(ARCH "attention.key_length", 256, "a head 256 wide (the narrow head's 128)");
  edit_u(ARCH "attention.value_length", 64, "values not the keys' width");
  edit_u(ARCH "attention.head_count_kv", 3, "key heads not dividing the query heads");
  edit_u(ARCH "attention.head_count_kv", 1, "32 query heads a key head (past the tile's 16)");
  edit_u(ARCH "rope.dimension_count", 64, "a partial rope (the architecture's whole head)");
  edit_u(ARCH "leading_dense_block_count", 28, "no MoE layer");
  k = kv(ARCH "leading_dense_block_count");
  k->v.u = 2;
  refused("two dense layers (layer 1's tensors a MoE's)", "blk.1.ffn_gate.weight: missing");
  k->v.u = 1;
  assert(accepted());
}

static void test_tensors(void)
{
  printf("  tensors refused:\n");
  GgufTensor *t = tensor("blk.0.attn_gate.weight");
  t->name[0] = 'X';
  refused("a layer's attention gate missing", "blk.0.attn_gate.weight: missing");
  t->name[0] = 'b';

  t = tensor("blk.4.attn_gate.weight");
  t->dims[1] /= 2;
  refused("a gate one value a head pair (not one a value)", "blk.4.attn_gate.weight: of another shape");
  t->dims[1] *= 2;

  t = tensor("blk.4.attn_q.weight");
  t->dims[1] *= 2;
  refused("q and its gate interleaved in one matrix (q35's)", "blk.4.attn_q.weight: of another shape");
  t->dims[1] /= 2;

  t = tensor("blk.0.attn_norm.weight");
  uint32_t ty = t->type;
  t->type = T_Q8_0;
  refused("a norm in Q8_0", "blk.0.attn_norm.weight: a type its reader");
  t->type = ty;

  t = tensor("blk.3.ffn_gate_exps.weight");
  ty = t->type;
  t->type = T_BF16;
  refused("the routed experts in BF16 (no expert path reads it)", "blk.3.ffn_gate_exps.weight: a type");
  t->type = ty;

  t = tensor("blk.3.ffn_down_exps.weight");
  t->dims[2]--;
  refused("a layer's experts one short", "blk.3.ffn_down_exps.weight: of another shape");
  t->dims[2]++;

  t = tensor("blk.5.exp_probs_b.bias");
  t->name[0] = 'X';
  refused("a router's bias missing", "blk.5.exp_probs_b.bias: missing");
  t->name[0] = 'b';

  t = tensor("blk.5.ffn_gate_inp.weight");
  ty = t->type;
  t->type = T_Q8_0;
  refused("the router quantized (F32 in every reference)", "blk.5.ffn_gate_inp.weight: a type its reader");
  t->type = ty;

  t = tensor("blk.7.ffn_up_shexp.weight");
  t->name[0] = 'X';
  refused("the shared expert's up missing", "blk.7.ffn_up_shexp.weight: missing");
  t->name[0] = 'b';

  /* tensors no role takes: block_count a layer short leaves the last layer's */
  GgufKv *k = kv(ARCH "block_count");
  k->v.u = 27;
  refused("a layer past block_count", "blk.27.");
  refused("  (named as no role's)", "a tensor no role");
  k->v.u = 28;

  t = tensor("output.weight");
  t->dims[1]--;
  refused("the head a token short of the vocabulary", "output.weight: of another shape");
  t->dims[1]++;
  assert(accepted());
}

int main(void)
{
  printf("[test_mc5_weights] start\n");
  char err[OSMOS_ERR] = "", path[512], gerr[OSMOS_ERR] = "";
  osmos_clear(err);
  assert(!mc5_weights_create(NULL, err) && err[0]);
  mc5_weights_destroy(NULL);
  if (getenv("OSMOS_TEST_MC5"))
    snprintf(path, sizeof path, "%s", getenv("OSMOS_TEST_MC5"));
  else
    snprintf(path, sizeof path, MODEL, getenv("HOME") ? getenv("HOME") : "");
  if (!(model = gguf_create(path, gerr)))
  {
    printf("  MiniCPM5's GGUF: not on this machine, skipped (%s)\n", gerr);
    printf("[test_mc5_weights] ok\n");
    return 0;
  }
  osmos_clear(err);
  Mc5Weights *w = mc5_weights_create(model, err);
  if (!w)
    printf("  refused: %s\n", err);
  assert(w);
  test_real(w);
  mc5_weights_destroy(w);
  test_kv();
  test_tensors();
  gguf_destroy(model);
  printf("[test_mc5_weights] ok\n");
  return 0;
}
