/* a GGUF written by hand for the host tests (test_gguf, test_quant_report): its bytes, then a file in dir (each
   test mkdtemp()s it) */
#pragma once
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/gguf.h"

/* a GGUF written by hand, byte by byte, as the format has it (version 3, little-endian) */
typedef struct
{
  uint8_t *b;
  size_t len;
  size_t cap;
} Buf;

static void put(Buf *w, const void *p, size_t n)
{
  if (w->len + n > w->cap)
  {
    w->cap = (w->len + n) * 2;
    w->b = realloc(w->b, w->cap);
    assert(w->b);
  }
  memcpy(w->b + w->len, p, n);
  w->len += n;
}
static void u32(Buf *w, uint32_t v) { put(w, &v, 4); }
static void u64(Buf *w, uint64_t v) { put(w, &v, 8); }
static void str(Buf *w, const char *s)
{
  u64(w, strlen(s));
  put(w, s, strlen(s));
}
static void pad(Buf *w, size_t align)
{
  static const uint8_t z[64];
  while (w->len % align)
    put(w, z, 1);
}

typedef struct
{
  const char *name;
  uint32_t type;
  uint32_t n_dims;
  uint64_t dims[4];
  uint64_t bytes;
} Spec;

/* a file: `kv_extra` (already encoded kv entries) after the split / alignment ones, then the tensors, then their data
   (byte i of the data section is (i * 7 + 3) & 255) */
static Buf model(const Spec *t, int n, uint32_t align, int split_no, int split_count, const Buf *kv_extra,
                 uint64_t n_kv_extra)
{
  Buf w = {0};
  u32(&w, 0x46554747u);
  u32(&w, 3);
  u64(&w, (uint64_t)n);
  uint64_t n_kv = n_kv_extra + (align ? 1 : 0) + (split_count ? 2 : 0);
  u64(&w, n_kv);
  if (align)
  {
    str(&w, "general.alignment");
    u32(&w, GGUF_UINT32);
    u32(&w, align);
  }
  if (split_count)
  {
    str(&w, "split.no");
    u32(&w, GGUF_UINT16);
    uint16_t no = (uint16_t)split_no;
    put(&w, &no, 2);
    str(&w, "split.count");
    u32(&w, GGUF_UINT16);
    uint16_t c = (uint16_t)split_count;
    put(&w, &c, 2);
  }
  if (kv_extra)
    put(&w, kv_extra->b, kv_extra->len);
  const uint32_t a = align ? align : 32;
  uint64_t off = 0;
  for (int i = 0; i < n; i++)
  {
    str(&w, t[i].name);
    u32(&w, t[i].n_dims);
    for (uint32_t d = 0; d < t[i].n_dims; d++)
      u64(&w, t[i].dims[d]);
    u32(&w, t[i].type);
    u64(&w, off);
    off += (t[i].bytes + a - 1) / a * a;
  }
  pad(&w, a);
  for (uint64_t i = 0; i < off; i++)
  {
    uint8_t v = (uint8_t)((i * 7 + 3) & 255);
    put(&w, &v, 1);
  }
  return w;
}

static char dir[] = "/tmp/osmos_gguf_XXXXXX";

static const char *write_file(const char *name, const Buf *w)
{
  static char path[512];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f);
  assert(fwrite(w->b, 1, w->len, f) == w->len);
  fclose(f);
  return path;
}
