#include "pretok_impl.h"

/* Llama-3's pre-tokens (pretok.h: LFM3's): letters \p{L} alone, digits in runs of three */
static size_t match_llama3(PretokText t, size_t i) { return pt_match_cl100k(t, i, false, 3); }

size_t pretok_split_llama3(const uint32_t *cp, size_t n, size_t *cuts) { return pt_split(cp, n, cuts, match_llama3); }
