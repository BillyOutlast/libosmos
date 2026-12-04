#ifndef OSMOS_QUANT_REPORT_H
#define OSMOS_QUANT_REPORT_H

#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include <stdbool.h>
#include <stdint.h>

#define QUANT_NAME_ROOM(name, id, values, bytes, paths) +sizeof #name
#define QUANT_TYPES_ROOM (0 QTYPES(QUANT_NAME_ROOM)) /* every type's name, each with its '+' or the NUL */

typedef struct QuantPart
{
  char types[QUANT_TYPES_ROOM]; /* "IQ2_XXS+IQ1_S+Q5_K+F32": by values held, most first, ties by name; "" none */
  uint64_t values, bytes;
} QuantPart;

typedef struct QuantReport
{
  QuantPart weights;  /* every tensor served but the Engram's table */
  QuantPart engram;   /* GGUF_ENGRAM_TABLE's (values 0: the model has none) */
  bool has_file_type; /* general.file_type in the model's header */
  uint32_t file_type; /* as the file states it (llama.cpp's ftype), unchecked against the tensors */
} QuantReport;

bool quant_report(const Gguf *model, const Gguf *overlay, QuantReport *out, char err[OSMOS_ERR]);
bool quant_report_with(const Gguf *model, const Gguf *engram, const Gguf *overlay, QuantReport *out,
                       char err[OSMOS_ERR]);
double quant_bpw(const QuantPart *p);

#endif

/*
quant_report
  what a model serves, as stored: its tensors' types by the values each holds, the overlay's (when not NULL) in place
  of the model's of their names. the Engram's table apart from the weights - a lookup table, as large as the experts
  on DeepSeek and Hy4 (MXFP8) and Qwen (IQ4_NL), it would name a pack by its table. the drafter is another model:
  not counted. an overlay that does not fit the model (gguf_overlay_fits) refused, as weights_create refuses it; a
  general.file_type that is not an unsigned 32-bit integer refused. false: the reason in `err`, `out` untouched.

quant_bpw
  the part's bits a value as stored (scales included): bytes * 8 / values; 0 for a part of no values.
*/
