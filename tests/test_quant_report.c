#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/model/quant_report.h"

#include "gguf_writer.h"

/* a tensor of `type` holding `blocks` x `rows` blocks of the type's values */
static Spec tensor(const char *name, uint32_t type, uint64_t blocks, uint64_t rows)
{
  const QTypeInfo *q = qtype_info(type);
  assert(q);
  const uint64_t cols = blocks * q->values;
  return (Spec){name, type, 2, {cols, rows}, gguf_bytes(type, cols * rows)};
}

static Gguf *open_model(const char *name, const Spec *t, int n, const Buf *kv, uint64_t n_kv)
{
  Buf w = model(t, n, 0, 0, 0, kv, n_kv);
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(write_file(name, &w), err);
  if (!g)
    fprintf(stderr, "%s: %s\n", name, err);
  assert(g);
  free(w.b);
  return g;
}

static QuantReport report(const Gguf *m, const Gguf *o)
{
  QuantReport r;
  char err[OSMOS_ERR] = "";
  if (!quant_report(m, o, &r, err))
    fprintf(stderr, "quant_report: %s\n", err);
  assert(err[0] == 0);
  return r;
}

static bool same_part(const QuantPart *a, const QuantPart *b)
{
  return !strcmp(a->types, b->types) && a->values == b->values && a->bytes == b->bytes;
}

static bool same(const QuantReport *a, const QuantReport *b)
{
  return same_part(&a->weights, &b->weights) && same_part(&a->engram, &b->engram) &&
         a->has_file_type == b->has_file_type && (!a->has_file_type || a->file_type == b->file_type);
}

static void refused(const Gguf *m, const Gguf *o, const char *says)
{
  QuantReport r;
  memset(&r, 0xA5, sizeof r);
  const QuantReport before = r;
  char err[OSMOS_ERR] = "";
  assert(!quant_report(m, o, &r, err));
  assert(strstr(err, says));
  assert(!memcmp(&r, &before, sizeof r)); /* untouched */
}

/* types, values and bytes summed; the types ordered by values held, most first, ties by name */
static void test_weights(void)
{
  const Spec t[] = {
      tensor("blk.0.ffn_up.weight", QTYPE_Q4_0, 4, 8),  /* 1024 values, 576 B */
      tensor("blk.0.attn_q.weight", QTYPE_Q8_0, 2, 4),  /* 256 values, 272 B */
      tensor("blk.1.ffn_up.weight", QTYPE_Q4_0, 2, 8),  /* 512 values, 288 B */
      tensor("blk.0.norm.weight", QTYPE_F32, 8, 2),     /* 16 values, 64 B */
      tensor("token_embd.weight", QTYPE_BF16, 16, 16),  /* 256 values, 512 B: Q8_0's count, BF16 named first */
  };
  Gguf *m = open_model("w.gguf", t, 5, NULL, 0);
  const QuantReport r = report(m, NULL);
  assert(!strcmp(r.weights.types, "Q4_0+BF16+Q8_0+F32"));
  assert(r.weights.values == 1024 + 256 + 512 + 16 + 256);
  assert(r.weights.bytes == 576 + 272 + 288 + 64 + 512);
  assert(fabs(quant_bpw(&r.weights) - 8.0 * 1712 / 2064) < 1e-12);
  assert(!r.engram.values && !r.engram.bytes && !r.engram.types[0] && quant_bpw(&r.engram) == 0);
  assert(!r.has_file_type);
  gguf_destroy(m);
  printf("  weights: Q4_0+BF16+Q8_0+F32, values and bytes summed, a tie by name\n");
}

/* the Engram's table its own part, the weights without it (DeepSeek's MXFP8 table, Qwen's IQ4_NL one) */
static void test_engram(void)
{
  const Spec t[] = {
      tensor(GGUF_ENGRAM_TABLE, QTYPE_Q6_K, 8, 64),    /* 131072 values: past every weight */
      tensor("blk.0.ffn_down_exps.weight", QTYPE_IQ2_XXS, 2, 16),
      tensor("blk.0.engram_wkv.weight", QTYPE_Q8_0, 4, 4), /* the Engram's projection: a weight */
  };
  Gguf *m = open_model("e.gguf", t, 3, NULL, 0);
  const QuantReport r = report(m, NULL);
  assert(!strcmp(r.weights.types, "IQ2_XXS+Q8_0"));
  assert(r.weights.values == 2 * 256 * 16 + 4 * 32 * 4);
  assert(!strcmp(r.engram.types, "Q6_K"));
  assert(r.engram.values == 8 * 256 * 64 && r.engram.bytes == 8 * 210 * 64);
  assert(fabs(quant_bpw(&r.engram) - 6.5625) < 1e-12);
  gguf_destroy(m);

  /* external Engram table: replaces the model's table or adds one when absent; non-table GGUF refused */
  const Spec ext_tab[] = {tensor(GGUF_ENGRAM_TABLE, QTYPE_BF16, 128, 64)};
  const Spec base_no_tab[] = {tensor("blk.0.ffn_down_exps.weight", QTYPE_Q4_K, 2, 16)};
  const Spec bad_tab[] = {tensor("blk.0.w.weight", QTYPE_BF16, 128, 64)};
  Gguf *m_full = open_model("e-full.gguf", t, 3, NULL, 0);
  Gguf *m_no = open_model("e-no.gguf", base_no_tab, 1, NULL, 0);
  Gguf *ef = open_model("e-ext.gguf", ext_tab, 1, NULL, 0);
  Gguf *ebad = open_model("e-bad.gguf", bad_tab, 1, NULL, 0);
  QuantReport re = {0};
  char err[OSMOS_ERR] = "";
  assert(quant_report_with(m_full, ef, NULL, &re, err));
  assert(!strcmp(re.weights.types, "IQ2_XXS+Q8_0") && !strcmp(re.engram.types, "BF16"));
  assert(re.engram.values == 128 * 64 && fabs(quant_bpw(&re.engram) - 16.0) < 1e-12);
  assert(quant_report_with(m_no, ef, NULL, &re, err));
  assert(!strcmp(re.weights.types, "Q4_K") && !strcmp(re.engram.types, "BF16") && re.engram.values == 128 * 64);
  err[0] = 0;
  assert(!quant_report_with(m_no, ebad, NULL, &re, err) && strstr(err, GGUF_ENGRAM_TABLE));
  gguf_destroy(ebad), gguf_destroy(ef), gguf_destroy(m_no), gguf_destroy(m_full);
  printf("  engram: the table apart (Q6_K), external BF16 shadows or supplies it, invalid table refused\n");
}

/* an overlay's tensors in place of the model's of their names, in either part; one that does not fit refused */
static void test_overlay(void)
{
  const Spec t[] = {
      tensor("blk.0.attn_output.weight", QTYPE_Q8_0, 4, 8),  /* 1024 values */
      tensor("blk.0.ffn_down.weight", QTYPE_Q4_0, 2, 8),     /* 512 */
      tensor(GGUF_ENGRAM_TABLE, QTYPE_Q8_0, 4, 64),
  };
  Gguf *m = open_model("o.gguf", t, 3, NULL, 0);
  const Spec patch[] = {
      tensor("blk.0.attn_output.weight", QTYPE_Q4_0, 4, 8), /* Q8_0 -> Q4_0: one type left */
      tensor(GGUF_ENGRAM_TABLE, QTYPE_Q4_0, 4, 64),
  };
  Gguf *o = open_model("o-patch.gguf", patch, 2, NULL, 0);
  const QuantReport plain = report(m, NULL), r = report(m, o);
  assert(!strcmp(plain.weights.types, "Q8_0+Q4_0") && !strcmp(plain.engram.types, "Q8_0"));
  assert(!strcmp(r.weights.types, "Q4_0") && !strcmp(r.engram.types, "Q4_0"));
  assert(r.weights.values == plain.weights.values && r.weights.bytes == (1024 + 512) / 32 * 18);
  assert(r.engram.values == plain.engram.values && r.engram.bytes < plain.engram.bytes);
  gguf_destroy(o);

  const Spec stranger[] = {tensor("blk.9.attn_output.weight", QTYPE_Q4_0, 4, 8)};
  o = open_model("o-stranger.gguf", stranger, 1, NULL, 0);
  refused(m, o, "blk.9.attn_output.weight");
  gguf_destroy(o);
  const Spec reshaped[] = {tensor("blk.0.ffn_down.weight", QTYPE_Q4_0, 2, 4)};
  o = open_model("o-reshaped.gguf", reshaped, 1, NULL, 0);
  refused(m, o, "blk.0.ffn_down.weight");
  gguf_destroy(o);
  gguf_destroy(m);
  printf("  overlay: its types in place of the model's (weights and the table); a stranger and a reshape refused\n");
}

static Buf kv_u32(const char *key, uint32_t v)
{
  Buf b = {0};
  str(&b, key);
  u32(&b, GGUF_UINT32);
  u32(&b, v);
  return b;
}

/* general.file_type passed as the file states it, even when the tensors say otherwise (unsloth's 7 on IQ1 packs) */
static void test_file_type(void)
{
  const Spec t[] = {tensor("blk.0.ffn_up.weight", QTYPE_IQ1_S, 1, 4)};
  Buf kv = kv_u32("general.file_type", 7);
  Gguf *m = open_model("f.gguf", t, 1, &kv, 1);
  QuantReport r = report(m, NULL);
  assert(r.has_file_type && r.file_type == 7 && !strcmp(r.weights.types, "IQ1_S"));
  gguf_destroy(m), free(kv.b);

  Buf s = {0}; /* a string: refused */
  str(&s, "general.file_type");
  u32(&s, GGUF_STRING);
  str(&s, "Q4_K_M");
  m = open_model("f-str.gguf", t, 1, &s, 1);
  refused(m, NULL, "general.file_type");
  gguf_destroy(m), free(s.b);

  Buf neg = {0}; /* a negative one: refused */
  str(&neg, "general.file_type");
  u32(&neg, GGUF_INT32);
  int32_t v = -1;
  put(&neg, &v, 4);
  m = open_model("f-neg.gguf", t, 1, &neg, 1);
  refused(m, NULL, "general.file_type");
  gguf_destroy(m), free(neg.b);
  printf("  file_type: 7 passed as stated beside IQ1_S; a string and a negative refused\n");
}

/* every file type this build reads, once; 43 left out (MXFP8 or F8_E4M3 by its bytes: test_gguf's) */
static uint32_t file_types[64];
static int n_file_types;

static uint64_t rnd_state = 88;
static uint64_t rnd(uint64_t n)
{
  rnd_state = rnd_state * 6364136223846793005ull + 1442695040888963407ull;
  return (rnd_state >> 33) % n;
}

/* random models: the parts partition the tensors' values and bytes; the types each named once, in order of the
   values the test counts itself; the overlay's model the same report as a model built with the overlay's tensors */
static void test_property(void)
{
  for (uint32_t id = 0; id < 0x200; id++)
    if (qtype_info(id) && (qtype_paths(id) & QTYPE_FILE) && id != QTYPE_MXFP8 && id != QTYPE_F8_E4M3)
      file_types[n_file_types++] = id;
  assert(n_file_types >= 20);
  enum { RUNS = 300, MAX_T = 12 };
  char names[MAX_T][32];
  for (int run = 0; run < RUNS; run++)
  {
    const int n = 1 + (int)rnd(MAX_T);
    Spec t[MAX_T], merged[MAX_T], patch[MAX_T];
    int n_patch = 0;
    for (int i = 0; i < n; i++)
    {
      snprintf(names[i], sizeof names[i], i == 0 && rnd(3) == 0 ? GGUF_ENGRAM_TABLE : "blk.%d.w.weight", i);
      t[i] = tensor(names[i], file_types[rnd((uint64_t)n_file_types)], 1 + rnd(3), 1 + rnd(4));
      merged[i] = t[i];
      if (rnd(3) == 0)
      {
        const QTypeInfo *q = qtype_info(file_types[rnd((uint64_t)n_file_types)]);
        if (t[i].dims[0] % q->values == 0)
          patch[n_patch] = tensor(names[i], q->id, t[i].dims[0] / q->values, t[i].dims[1]),
          merged[i] = patch[n_patch++];
      }
    }
    Gguf *m = open_model("p.gguf", t, n, NULL, 0), *mm = open_model("p-merged.gguf", merged, n, NULL, 0);
    Gguf *o = n_patch ? open_model("p-patch.gguf", patch, n_patch, NULL, 0) : NULL;
    const QuantReport r = report(m, o), want = report(mm, NULL);
    assert(same(&r, &want));

    uint64_t values[2] = {0}, bytes[2] = {0}, by_type[2][0x200] = {{0}};
    for (int i = 0; i < n; i++)
    {
      const int part = !strcmp(merged[i].name, GGUF_ENGRAM_TABLE);
      const uint64_t v = merged[i].dims[0] * merged[i].dims[1];
      values[part] += v, bytes[part] += merged[i].bytes, by_type[part][merged[i].type] += v;
    }
    const QuantPart *parts[2] = {&r.weights, &r.engram};
    for (int part = 0; part < 2; part++)
    {
      const QuantPart *p = parts[part];
      assert(p->values == values[part] && p->bytes == bytes[part]);
      char copy[QUANT_TYPES_ROOM];
      memcpy(copy, p->types, sizeof copy);
      uint64_t last = UINT64_MAX, named = 0;
      const char *last_name = "";
      for (char *s = strtok(copy, "+"); s; s = strtok(NULL, "+"))
      {
        const QTypeInfo *q = qtype_named(s);
        assert(q && by_type[part][q->id]);
        const uint64_t v = by_type[part][q->id];
        assert(v < last || (v == last && strcmp(last_name, s) < 0));
        last = v, last_name = q->name, named += v;
        by_type[part][q->id] = 0; /* named once */
      }
      assert(named == values[part]);
    }
    gguf_destroy(m), gguf_destroy(mm), gguf_destroy(o);
  }
  printf("  property: %d random models (%d types), with and without overlays - parts partition, order, once each\n",
         RUNS, n_file_types);
}

/* every type named at once: the string's room (QUANT_TYPES_ROOM) holds the longest report */
static void test_room(void)
{
  Spec t[64];
  char names[64][32];
  for (int i = 0; i < n_file_types; i++)
    snprintf(names[i], sizeof names[i], "blk.%d.w.weight", i), t[i] = tensor(names[i], file_types[i], 1, 1);
  Gguf *m = open_model("r.gguf", t, n_file_types, NULL, 0);
  const QuantReport r = report(m, NULL);
  int plus = 0;
  for (const char *s = r.weights.types; *s; s++)
    plus += *s == '+';
  assert(plus == n_file_types - 1 && strlen(r.weights.types) < QUANT_TYPES_ROOM);
  gguf_destroy(m);
  printf("  room: all %d types in one report (%zu of %d bytes)\n", n_file_types, strlen(r.weights.types) + 1,
         (int)QUANT_TYPES_ROOM);
}

int main(void)
{
  printf("[test_quant_report] start\n");
  assert(mkdtemp(dir));
  test_weights();
  test_engram();
  test_overlay();
  test_file_type();
  test_property();
  test_room();
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
  assert(system(cmd) == 0);
  printf("[test_quant_report] ok\n");
  return 0;
}
