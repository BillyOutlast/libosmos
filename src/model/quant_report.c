#include <stdio.h>
#include <string.h>

#include "osmos/model/quant_report.h"

#define QUANT_ID(name, id, values, bytes, paths) id,
static const uint32_t known[] = {QTYPES(QUANT_ID)};
#undef QUANT_ID
#define N_KNOWN (sizeof known / sizeof *known)

typedef struct Tally
{
  uint64_t values[N_KNOWN]; /* by known[]'s order */
  uint64_t bytes;
} Tally;

static bool tally(Tally *t, const GgufTensor *x, char err[OSMOS_ERR])
{
  for (size_t k = 0; k < N_KNOWN; k++)
    if (known[k] == x->type)
      return t->values[k] += gguf_values(x), t->bytes += x->bytes, true;
  return osmos_fail(err, "%s: type %u, not one this build reads", x->name, x->type);
}

/* the types by values held, most first, ties by name, joined by '+' */
static void part_of(const Tally *t, QuantPart *p)
{
  bool named[N_KNOWN] = {false};
  size_t n = 0;
  p->types[0] = 0, p->values = 0, p->bytes = t->bytes;
  for (;;)
  {
    const QTypeInfo *best = NULL;
    size_t at = 0;
    for (size_t k = 0; k < N_KNOWN; k++)
    {
      const QTypeInfo *q = qtype_info(known[k]);
      if (named[k] || !t->values[k])
        continue;
      if (!best || t->values[k] > t->values[at] || (t->values[k] == t->values[at] && strcmp(q->name, best->name) < 0))
        best = q, at = k;
    }
    if (!best)
      return;
    named[at] = true, p->values += t->values[at];
    n += (size_t)snprintf(p->types + n, sizeof p->types - n, "%s%s", n ? "+" : "", best->name);
  }
}

bool quant_report_with(const Gguf *model, const Gguf *engram_file, const Gguf *overlay, QuantReport *out,
                       char err[OSMOS_ERR])
{
  if (!gguf_overlay_fits(model, overlay, err))
    return false;
  const GgufTensor *et = NULL;
  if (engram_file)
  {
    et = gguf_tensor(engram_file, GGUF_ENGRAM_TABLE);
    if (engram_file->n_tensors != 1 || !et)
      return osmos_fail(err, "%s: an Engram table holds %s alone",
                        engram_file->n_files && engram_file->paths[0] ? engram_file->paths[0] : "engram",
                        GGUF_ENGRAM_TABLE);
  }
  QuantReport r = {0};
  const GgufKv *ft = gguf_kv(model, "general.file_type");
  int64_t v = 0;
  if (ft && (ft->type == GGUF_ARRAY || !gguf_int(ft, 0, &v) || v < 0 || v > UINT32_MAX))
    return osmos_fail(err, "general.file_type: not an unsigned 32-bit integer");
  r.has_file_type = ft != NULL, r.file_type = (uint32_t)v;
  Tally weights = {0}, engram = {0};
  for (size_t i = 0; i < model->n_tensors; i++)
  {
    const GgufTensor *x = &model->tensors[i];
    if (et && !strcmp(x->name, GGUF_ENGRAM_TABLE))
      continue; /* shadowed by the external Engram table */
    const GgufTensor *ox = gguf_tensor(overlay, x->name);
    if (!tally(strcmp(x->name, GGUF_ENGRAM_TABLE) ? &weights : &engram, ox ? ox : x, err))
      return false;
  }
  if (et && !tally(&engram, et, err))
    return false;
  part_of(&weights, &r.weights), part_of(&engram, &r.engram);
  *out = r;
  return true;
}

bool quant_report(const Gguf *model, const Gguf *overlay, QuantReport *out, char err[OSMOS_ERR])
{
  return quant_report_with(model, NULL, overlay, out, err);
}

double quant_bpw(const QuantPart *p) { return p->values ? 8.0 * (double)p->bytes / (double)p->values : 0; }
