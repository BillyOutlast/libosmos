#include "pretok_impl.h"

/* MiniCPM5's pre-tokens (pretok.h): its tokenizer.json's two splits in turn - \p{N}{1,3} isolated, then the cl100k
   expression (letters \p{L} alone) over each piece on its own: a piece's lookahead ends at its end, so the spaces
   before a number keep together (" \n\n  12": " \n\n", "  ", "12"; Llama-3's one expression: "  " splits) */
size_t pretok_split_minicpm5(const uint32_t *cp, size_t n, size_t *cuts)
{
  const PretokText all = {cp, n};
  size_t k = 0;
  cuts[0] = 0;
  for (size_t i = 0; i < n;)
  {
    size_t e = i;
    if (pt_number(all, i))
    {
      while (e < i + 3 && pt_number(all, e))
        e++;
      cuts[++k] = i = e;
      continue;
    }
    while (e < n && !pt_number(all, e))
      e++;
    const PretokText piece = {cp + i, e - i};
    for (size_t j = 0; j < piece.n;)
      cuts[++k] = i + (j = pt_match_cl100k(piece, j, false, 3));
    i = e;
  }
  return k;
}
