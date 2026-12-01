#include "pretok_impl.h"
#include "unicode_case.h"

/* o200k's pre-tokens (pretok.h: Inkling-2's tokenizer.json Split, the GPT-4o expression), its alternatives in the
   expression's order, each with the regex's own backtracking:
     [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
     [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
     \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
   a code point none of them takes a piece of its own (the Split's Isolated text between matches) */

static uint8_t case_of(uint32_t c)
{
  size_t lo = 0, hi = UC_CASE_RANGES;
  while (hi - lo > 1)
  {
    const size_t mid = (lo + hi) / 2;
    if (uc_case_start[mid] <= c)
      lo = mid;
    else
      hi = mid;
  }
  return uc_case_class[lo];
}

static bool upper(PretokText t, size_t i) { return pt_in(t, i) && (case_of(t.cp[i]) & UC_CASE_UPPER); }
static bool lower(PretokText t, size_t i) { return pt_in(t, i) && (case_of(t.cp[i]) & UC_CASE_LOWER); }
/* [^\r\n\p{L}\p{N}]: the letter branches' one leading code point */
static bool lead(PretokText t, size_t i) { return pt_in(t, i) && !pt_nl(t, i) && !pt_letter(t, i) && !pt_number(t, i); }
/* [^\s\p{L}\p{N}] */
static bool other(PretokText t, size_t i) { return pt_in(t, i) && !pt_space(t, i) && !pt_letter(t, i) && !pt_number(t, i); }

/* the first branch's letters from j: the uppers greedy, given back one at a time until a lower follows (the lowers
   then greedy) - its end, or 0 for none */
static size_t lower_word(PretokText t, size_t j)
{
  size_t u = j;
  while (upper(t, u))
    u++;
  for (size_t k = u;; k--)
  {
    if (lower(t, k))
    {
      size_t e = k + 1;
      while (lower(t, e))
        e++;
      return pt_contraction(t, e);
    }
    if (k == j)
      return 0;
  }
}

/* the second's: one upper at least, then the lowers - its end, or 0 */
static size_t upper_word(PretokText t, size_t j)
{
  if (!upper(t, j))
    return 0;
  size_t e = j + 1;
  while (upper(t, e))
    e++;
  while (lower(t, e))
    e++;
  return pt_contraction(t, e);
}

/* the piece from i: its end, past i */
static size_t match_o200k(PretokText t, size_t i)
{
  size_t (*const words[2])(PretokText, size_t) = {lower_word, upper_word};
  for (int w = 0; w < 2; w++) /* each branch with its leading code point, then without */
  {
    size_t e = lead(t, i) ? words[w](t, i + 1) : 0;
    if (e || (e = words[w](t, i)))
      return e;
  }
  if (pt_number(t, i))
  {
    size_t e = i + 1;
    while (e < i + 3 && pt_number(t, e))
      e++;
    return e;
  }
  size_t j = t.cp[i] == ' ' ? i + 1 : i; /*  ?[^\s\p{L}\p{N}]+[\r\n/]* */
  if (other(t, j))
  {
    while (other(t, j))
      j++;
    while (pt_nl(t, j) || (pt_in(t, j) && t.cp[j] == '/'))
      j++;
    return j;
  }
  return pt_whitespace(t, i);
}

size_t pretok_split_o200k(const uint32_t *cp, size_t n, size_t *cuts) { return pt_split(cp, n, cuts, match_o200k); }
