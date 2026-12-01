/* shared pre-tokenizer helpers (pretok_qwen.c, pretok_llama3.c, pretok_o200k.c): Unicode class tests over a code point
   array, ASCII case-folded English contractions, trailing whitespace runs, and the common CL100K/Qwen/Llama-3 matcher */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pretok.h"
#include "unicode_data.h"

typedef struct PretokText
{
  const uint32_t *cp;
  size_t n;
} PretokText;

static inline bool pt_in(PretokText t, size_t i) { return i < t.n; }
static inline bool pt_is(PretokText t, size_t i, uint16_t c) { return pt_in(t, i) && (pretok_flags(t.cp[i]) & c); }
static inline bool pt_letter(PretokText t, size_t i) { return pt_is(t, i, UC_LETTER); }
static inline bool pt_mark(PretokText t, size_t i) { return pt_is(t, i, UC_MARK); }
static inline bool pt_number(PretokText t, size_t i) { return pt_is(t, i, UC_NUMBER); }
static inline bool pt_space(PretokText t, size_t i) { return pt_in(t, i) && pretok_space(t.cp[i]); }
static inline bool pt_nl(PretokText t, size_t i) { return pt_in(t, i) && (t.cp[i] == '\r' || t.cp[i] == '\n'); }

/* a code point lowered as the contractions' (?i:) compares it: only ASCII lowers to their letters */
static inline uint32_t pt_ascii_lower(uint32_t c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; }

/* (?i:'s|'t|'re|'ve|'m|'ll|'d) at i: its end (i for none) */
static inline size_t pt_contraction(PretokText t, size_t i)
{
  if (!pt_in(t, i + 1) || t.cp[i] != '\'')
    return i;
  const uint32_t a = pt_ascii_lower(t.cp[i + 1]);
  if (a == 's' || a == 't' || a == 'm' || a == 'd')
    return i + 2;
  if (!pt_in(t, i + 2))
    return i;
  const uint32_t b = pt_ascii_lower(t.cp[i + 2]);
  return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') ? i + 3 : i;
}

/* \s*[\r\n]+ | \s+(?!\S) | \s+ (or one code point if none matches) */
static inline size_t pt_whitespace(PretokText t, size_t i)
{
  size_t run = 0, last_nl = 0;
  for (; pt_space(t, i + run); run++)
    if (pt_nl(t, i + run))
      last_nl = i + run + 1;
  if (last_nl)
    return last_nl;
  if (run > 1 && pt_in(t, i + run))
    return i + run - 1;
  return i + (run ? run : 1);
}

/* shared Qwen3.5 (with_marks=true, max_digits=1) / Llama-3 (with_marks=false, max_digits=3) matcher */
static inline size_t pt_match_cl100k(PretokText t, size_t i, bool with_marks, size_t max_digits)
{
  size_t j = pt_contraction(t, i);
  if (j > i)
    return j;
  const uint16_t lm = with_marks ? (UC_LETTER | UC_MARK) : UC_LETTER;
  if (pt_is(t, i, lm) || (!pt_nl(t, i) && !pt_number(t, i) && pt_is(t, i + 1, lm)))
  {
    for (j = i + 1; pt_is(t, j, lm);)
      j++;
    return j;
  }
  if (pt_number(t, i))
  {
    for (j = i + 1; j < i + max_digits && pt_number(t, j);)
      j++;
    return j;
  }
  j = t.cp[i] == ' ' ? i + 1 : i;
  if (pt_in(t, j) && !pt_space(t, j) && !pt_is(t, j, lm) && !pt_number(t, j))
  {
    while (pt_in(t, j) && !pt_space(t, j) && !pt_is(t, j, lm) && !pt_number(t, j))
      j++;
    while (pt_nl(t, j))
      j++;
    return j;
  }
  return pt_whitespace(t, i);
}

static inline size_t pt_split(const uint32_t *cp, size_t n, size_t *cuts, size_t (*fn)(PretokText, size_t))
{
  const PretokText t = {cp, n};
  size_t k = 0;
  cuts[0] = 0;
  for (size_t i = 0; i < n; i = cuts[k])
    cuts[++k] = fn(t, i);
  return k;
}
