#include "pretok_impl.h"

/* Qwen3.5's pre-tokens (pretok.h): llama.cpp's unicode_regex_split_custom_qwen35, branch for branch */
static size_t match_qwen35(PretokText t, size_t i) { return pt_match_cl100k(t, i, true, 1); }

size_t pretok_split_qwen35(const uint32_t *cp, size_t n, size_t *cuts) { return pt_split(cp, n, cuts, match_qwen35); }
