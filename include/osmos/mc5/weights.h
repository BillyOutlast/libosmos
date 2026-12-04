#ifndef OSMOS_MC5_WEIGHTS_H
#define OSMOS_MC5_WEIGHTS_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/model/gguf.h"

#define MC5_MAX_LAYERS 64

/* OpenBMB's MiniCPM5 MoE (general.architecture minicpm5_moe, llama.cpp b12847's keys), from its metadata */
typedef struct Mc5Geometry
{
  int n_layers, n_embd, n_vocab, n_ff;
  uint32_t native_ctx;
  float rms_eps;
  /* gated attention: query heads, key/value heads, a head's dims (key and value alike), the rope's dims and base */
  int n_heads, n_kv_heads, head_dim, rope_dim;
  float rope_base;
  /* the MLP: the first n_dense layers dense SwiGLU (n_ff), the rest the MoE - experts, picked a token, an expert's
     width, the shared experts' count (their SwiGLU n_shexp x ff_exp wide), the picked weights' scale */
  int n_dense, n_experts, n_used, ff_exp, n_shexp;
  float expert_scale;
} Mc5Geometry;

/* a layer's tensors; NULL where its kind has none */
typedef struct Mc5Layer
{
  /* gated attention: q and its gate (each n_heads x head_dim), k, v, the output */
  const GgufTensor *attn_norm, *q, *gate, *k, *v, *out;
  /* the MLP: a dense layer's SwiGLU; a MoE's router and its bias, the routed experts, the shared expert */
  const GgufTensor *ffn_norm;
  const GgufTensor *ffn_gate, *ffn_up, *ffn_down;
  const GgufTensor *router, *router_bias, *exp_gate, *exp_up, *exp_down;
  const GgufTensor *sh_gate, *sh_up, *sh_down;
} Mc5Layer;

typedef struct Mc5Weights
{
  Mc5Geometry geo;
  const Gguf *model;
  const GgufTensor *embed, *output_norm, *output;
  Mc5Layer layer[MC5_MAX_LAYERS];
} Mc5Weights;

bool mc5_geometry(const Gguf *model, Mc5Geometry *g, char err[OSMOS_ERR]);
Mc5Weights *mc5_weights_create(const Gguf *model, char err[OSMOS_ERR]);
void mc5_weights_destroy(Mc5Weights *w);

#endif

/*
mc5_geometry
  the model's shape from its metadata, each key checked (its range, and what this build implements): a head
  Q4X_QK_HEAD_NARROW wide (key_length and value_length both), the query heads a multiple of the key heads and at
  most Q4X_GQA_MAX of them a key head; the rope over the whole head (dimension_count head_dim, NeoX's pairs - the
  architecture's); the router sigmoid (expert_gating_func 2) with the picked weights normalized (expert_weights_norm)
  and the bias for the pick alone; at most OPS_MAX_TOPK picked of at most OPS_MAX_EXPERTS; the dense layers before
  every MoE one, at least one MoE layer. false with the key and why in err.

mc5_weights_create
  the geometry, then every tensor given its role and checked: its name, its dims (the geometry's), its type (one the
  role's reader takes: a matrix any type the table's matvec reads, the routed experts any its experts' path reads,
  the embedding a row gather's, a norm, the router and its bias F32). NULL with why - the key or the tensor named -
  for another architecture, a key missing or out of range, a tensor missing, of another shape or a type its role does
  not read, or a tensor no role takes. the weights point into the model's tensors: the model outlives them.

mc5_weights_destroy
  frees it. NULL is nothing to do.
*/
