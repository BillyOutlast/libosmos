// the fused kernels against the kernels they stand for, bit for bit: ops_kv_finish (ops_rms, ops_rope, ops_fp8_round,
// ops_put_rows, and ops_rope of the queries) - the keys, the window's rows and the queries, at positions far apart so
// the angles are large; ops_rms_x16,
// ops_hc_pre_rms_x16 and ops_swiglu_x16 (each op, then mm_x16) - the F32, every x16 half (the pad rows too: both
// buffers filled with garbage first) and the overflow flag (a value past f16's); ops_gather_sum_add (+ ops_add);
// ops_hc_post_dot (ops_hc_post, ops_hc_dot) and ops_hc_mix_pre_rms (ops_hc_mix, ops_hc_pre_rms(_x16))
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static uint32_t rng = 1017;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) (rng >> 8) / (float) (1u << 23) - 1.0f;
}

template <class T> static T* dev(const std::vector<T>& h) {
  T* d = nullptr;
  CHECK(hipMalloc(&d, h.size() * sizeof(T) + 4) == hipSuccess);
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
template <class T> static std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

static void kv_finish() {
  constexpr uint32_t kHd = 512, kRd = 64, kTok = 5, kSlots = 128, kHeads = 8;
  std::vector<float> kv((size_t) kTok * kHd), w(kHd), freqs(kRd / 2), ring((size_t) kSlots * kHd, 0.0f);
  std::vector<float> q((size_t) kTok * kHeads * kHd);
  for (float& v : kv) v = uniform() * std::ldexp(1.0f, (int) ((uniform() + 1) * 6) - 6);
  for (float& v : q) v = uniform() * 4.0f;
  for (float& v : w) v = 1.0f + uniform() * 0.5f;
  for (uint32_t i = 0; i < kRd / 2; i++) freqs[i] = (float) std::pow(10000.0, -2.0 * i / kRd);
  const std::vector<int32_t> pos = {7, 300, 4094, 8191, 129};  // rows 7, 44, 126, 127, 1: each its own
  float *a = dev(kv), *b = dev(kv), *dw = dev(w), *df = dev(freqs), *ra = dev(ring), *rb = dev(ring);
  float *qa = dev(q), *qb = dev(q);
  int32_t* dp = dev(pos);
  const float eps = 1e-6f;
  const uint64_t rowb = kv_row_bytes(KV_FP8, kHd);  // the window's rows as a sequence keeps them (kvfmt.h)
  uint8_t* pa = nullptr;
  CHECK(hipMalloc(&pa, kTok * rowb) == hipSuccess);
  CHECK(ops_rms(a, kHd, kHd, dw, eps, kTok, a, kHd, nullptr) &&
        ops_rope(a, 1, kHd, kRd, kHd, df, dp, false, kTok, nullptr) &&
        ops_fp8_round(a, (uint64_t) kTok * kHd, pa, kHd, nullptr) &&
        ops_put_rows(ra, kSlots, pa, dp, 1, KV_FP8, kHd, kTok, nullptr) &&
        ops_rope(qa, kHeads, kHd, kRd, kHeads * kHd, df, dp, false, kTok, nullptr));
  CHECK(ops_kv_finish(b, kHd, dw, eps, kRd, df, dp, rb, kSlots, qb, kHeads, kTok, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  const std::vector<float> ka = host(a, kv.size()), kb = host(b, kv.size());
  const std::vector<float> wa = host(ra, ring.size()), wb = host(rb, ring.size());  // the rings' KV_FP8 rows
  CHECK(std::memcmp(ka.data(), kb.data(), ka.size() * 4) == 0 && std::memcmp(wa.data(), wb.data(), kSlots * rowb) == 0);
  CHECK(host(qa, q.size()) == host(qb, q.size()) && host(qa, q.size()) != q);  // the queries roped, as ops_rope
  CHECK(!ops_kv_finish(b, OPS_MAX_KV_DIM + 32, dw, eps, kRd, df, dp, rb, kSlots, nullptr, 0, kTok, nullptr) &&
        !ops_kv_finish(b, kHd + 16, dw, eps, kRd, df, dp, rb, kSlots, nullptr, 0, kTok, nullptr) &&
        !ops_kv_finish(b, kHd, dw, eps, kRd, df, dp, rb, kSlots, qb, 0, kTok, nullptr));
  for (void* p : {(void*) a, (void*) b, (void*) pa, (void*) dw, (void*) df, (void*) ra, (void*) rb, (void*) dp,
                  (void*) qa, (void*) qb})
    CHECK(hipFree(p) == hipSuccess);
  std::printf("  kv_finish: %u keys at positions to 8,191 - the keys, the window's packed rows and %u heads' queries"
              " the five kernels' bits\n",
              kTok, kHeads);
}

// an op's F32 and x16 (and the overflow flag) against the op alone, then mm_x16: `fused(y, x16, over)` and
// `plain(y)` each fill y; the x16 of `rows` rows of `cols`
template <class Fused, class Plain>
static void x16_pair(const char* name, uint32_t rows, uint32_t cols, size_t ylen, Fused fused, Plain plain) {
  const size_t xl = (size_t) (rows + MM_TILE - 1) / MM_TILE * MM_TILE * cols;
  float *ya, *yb;
  uint16_t *xa, *xb;
  int32_t *oa, *ob;
  CHECK(hipMalloc(&ya, ylen * 4) == hipSuccess && hipMalloc(&yb, ylen * 4) == hipSuccess &&
        hipMalloc(&xa, xl * 2) == hipSuccess && hipMalloc(&xb, xl * 2) == hipSuccess &&
        hipMalloc(&oa, 4) == hipSuccess && hipMalloc(&ob, 4) == hipSuccess);
  CHECK(hipMemset(xa, 0xA5, xl * 2) == hipSuccess && hipMemset(xb, 0x5A, xl * 2) == hipSuccess &&
        hipMemset(oa, 0, 4) == hipSuccess && hipMemset(ob, 0, 4) == hipSuccess &&
        hipMemset(ya, 0, ylen * 4) == hipSuccess && hipMemset(yb, 0, ylen * 4) == hipSuccess);
  CHECK(plain(ya) && mm_x16(ya, cols, rows, cols, xa, oa, nullptr));
  CHECK(fused(yb, xb, ob));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(std::memcmp(host(ya, ylen).data(), host(yb, ylen).data(), ylen * 4) == 0);
  CHECK(host(xa, xl) == host(xb, xl) && host(oa, 1) == host(ob, 1));
  const int32_t flag = host(ob, 1)[0];
  for (void* p : {(void*) ya, (void*) yb, (void*) xa, (void*) xb, (void*) oa, (void*) ob})
    CHECK(hipFree(p) == hipSuccess);
  std::printf("  %s: %u rows of %u - the F32, the x16 to a whole tile and the overflow flag (%d) the op's and "
              "mm_x16's\n", name, rows, cols, flag);
}

static void x16_ops(uint32_t n, bool overflow) {
  constexpr uint32_t kD = 1024, kHc = 4, kFf = 256;
  std::vector<float> x((size_t) n * kD), w(kD), h((size_t) n * kHc * kD), pre((size_t) n * kHc);
  std::vector<float> g((size_t) n * kFf), u((size_t) n * kFf), sc(n);
  for (float& v : x) v = uniform();
  for (float& v : w) v = 1.0f + uniform() * 0.5f;
  for (float& v : h) v = uniform();
  for (float& v : pre) v = 0.5f + uniform() * 0.25f;
  for (float& v : g) v = uniform() * 8.0f;
  for (float& v : u) v = uniform() * 8.0f;
  for (float& v : sc) v = 0.5f + uniform() * 0.25f;
  if (overflow) w[17] = 1e9f, u[3] = 70000.0f, sc[0] = 1e6f;  // a value past f16 in each op's output
  float *dx = dev(x), *dw = dev(w), *dh = dev(h), *dp = dev(pre), *dg = dev(g), *du = dev(u), *ds = dev(sc);
  const float eps = 1e-6f, lim = 7.0f;
  x16_pair("rms_x16", n, kD, (size_t) n * kD,
           [&](float* y, void* x16, int32_t* o) { return ops_rms_x16(dx, kD, kD, dw, eps, n, y, kD, x16, o, nullptr); },
           [&](float* y) { return ops_rms(dx, kD, kD, dw, eps, n, y, kD, nullptr); });
  x16_pair("hc_pre_rms_x16", n, kD, (size_t) n * kD,
           [&](float* y, void* x16, int32_t* o) {
             return ops_hc_pre_rms_x16(dh, dp, kHc, kD, dw, eps, n, y, x16, o, nullptr);
           },
           [&](float* y) { return ops_hc_pre_rms(dh, dp, kHc, kD, dw, eps, n, y, nullptr); });
  x16_pair("swiglu_x16", n, kFf, (size_t) n * kFf,
           [&](float* y, void* x16, int32_t* o) { return ops_swiglu_x16(dg, du, kFf, lim, ds, n, y, x16, o, nullptr); },
           [&](float* y) { return ops_swiglu(dg, du, kFf, lim, ds, n, y, nullptr); });
  for (void* p : {(void*) dx, (void*) dw, (void*) dh, (void*) dp, (void*) dg, (void*) du, (void*) ds})
    CHECK(hipFree(p) == hipSuccess);
}

// ops_rms_x16_many: several norms in one launch - three parts (weighted, unweighted, a concat's two halves side by
// side in one x16: Inkling's loop controls) each ops_rms_x16_at's F32, x16 (the pad rows too) and overflow flag
static void rms_many(uint32_t n) {
  constexpr uint32_t kD = 1024, kParts = 4;
  std::vector<float> x((size_t) kParts * n * kD), w(kD);
  for (float& v : x) v = uniform() * 3.0f;
  for (float& v : w) v = 1.0f + uniform() * 0.5f;
  const size_t xl = (size_t) (n + MM_TILE - 1) / MM_TILE * MM_TILE * 2 * kD;  // a concat's x16 (2 kD wide)
  float *dx = dev(x), *dw = dev(w), *ya, *yb;
  uint16_t *xa, *xb;
  int32_t *oa, *ob;
  CHECK(hipMalloc(&ya, x.size() * 4) == hipSuccess && hipMalloc(&yb, x.size() * 4) == hipSuccess &&
        hipMalloc(&xa, 3 * xl * 2) == hipSuccess && hipMalloc(&xb, 3 * xl * 2) == hipSuccess &&
        hipMalloc(&oa, 4) == hipSuccess && hipMalloc(&ob, 4) == hipSuccess);
  CHECK(hipMemset(xa, 0xA5, 3 * xl * 2) == hipSuccess && hipMemset(xb, 0xA5, 3 * xl * 2) == hipSuccess &&
        hipMemset(oa, 0, 4) == hipSuccess && hipMemset(ob, 0, 4) == hipSuccess);  // (the same fill: unwritten halves alike)
  // part p: x part p, into y part p and x16 region (p < 2: its own, 2 kD wide, cols 0; 2, 3: one, cols 0 and kD)
  const float* wp[kParts] = {dw, nullptr, dw, nullptr};
  const uint32_t region[kParts] = {0, 1, 2, 2}, c0[kParts] = {0, 0, 0, kD};
  OpsRmsPart parts[kParts];
  for (uint32_t p = 0; p < kParts; p++) {
    const size_t o = (size_t) p * n * kD;
    CHECK(ops_rms_x16_at(dx + o, kD, kD, wp[p], 1e-6f, n, ya + o, kD, xa + region[p] * xl, 2 * kD, c0[p], oa, nullptr));
    parts[p] = {dx + o, wp[p], yb + o, xb + region[p] * xl, kD, kD, 2 * kD, c0[p]};
  }
  CHECK(ops_rms_x16_many(parts, kParts, kD, 1e-6f, n, ob, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(std::memcmp(host(ya, x.size()).data(), host(yb, x.size()).data(), x.size() * 4) == 0);
  CHECK(host(xa, 3 * xl) == host(xb, 3 * xl));  // every region's columns and pad rows
  CHECK(host(oa, 1) == host(ob, 1));
  OpsRmsPart bad = parts[0];
  bad.c0 = 8;  // not a tile's column
  OpsRmsPart many[OPS_RMS_MANY + 1];
  for (auto& m : many) m = parts[0];
  CHECK(!ops_rms_x16_many(&bad, 1, kD, 1e-6f, n, ob, nullptr) && !ops_rms_x16_many(parts, 0, kD, 1e-6f, n, ob, nullptr) &&
        !ops_rms_x16_many(many, OPS_RMS_MANY + 1, kD, 1e-6f, n, ob, nullptr));
  for (void* p : {(void*) dx, (void*) dw, (void*) ya, (void*) yb, (void*) xa, (void*) xb, (void*) oa, (void*) ob})
    CHECK(hipFree(p) == hipSuccess);
  std::printf("  rms_x16_many: %u rows, %u parts in one launch - each ops_rms_x16_at's F32, x16 and flag\n", n, kParts);
}

static void gather_sum_add() {
  constexpr uint32_t kD = 1024, kTok = 3, kK = 6, kRows = kTok * kK;
  std::vector<float> src((size_t) kRows * kD), add((size_t) kTok * kD);
  std::vector<int32_t> idx(kTok * kK);
  for (float& v : src) v = uniform();
  for (float& v : add) v = uniform();
  for (uint32_t i = 0; i < kTok * kK; i++) idx[i] = (int32_t) ((i * 7) % kRows);
  float *ds = dev(src), *da = dev(add), *ya, *yb;
  int32_t* di = dev(idx);
  CHECK(hipMalloc(&ya, add.size() * 4) == hipSuccess && hipMalloc(&yb, add.size() * 4) == hipSuccess);
  CHECK(ops_gather_sum(ya, ds, di, kK, kTok, kD, nullptr) && ops_add(ya, da, add.size(), nullptr));
  CHECK(ops_gather_sum_add(yb, ds, di, kK, kTok, kD, da, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const std::vector<float> a = host(ya, add.size()), b = host(yb, add.size());
  CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
  for (void* p : {(void*) ds, (void*) da, (void*) ya, (void*) yb, (void*) di}) CHECK(hipFree(p) == hipSuccess);
  std::printf("  gather_sum_add: %u tokens' %u rows each, then the add - ops_gather_sum and ops_add's bits\n", kTok,
              kK);
}

constexpr uint32_t kHc = 4, kHcDim = 4096;  // DeepSeek-V4.1-Flash's streams: 4 of n_embd
constexpr uint32_t kHcRows = (2 + kHc) * kHc + 1;     // the mixes' sums and the norm's

// ops_hc_post_dot against ops_hc_post then ops_hc_dot: the streams out and every part's sums
static void hc_post_dot(uint32_t n) {
  const size_t len = (size_t) kHc * kHcDim;
  std::vector<float> y((size_t) n * kHcDim), res(n * len), post(n * kHc), comb(n * kHc * kHc), fn(kHcRows * len);
  for (float& v : y) v = uniform();
  for (float& v : res) v = uniform() * 2.0f;
  for (float& v : post) v = uniform() + 1.0f;
  for (float& v : comb) v = (uniform() + 1.0f) * 0.25f;
  for (float& v : fn) v = uniform() * 0.1f;
  float *dy = dev(y), *dr = dev(res), *dp = dev(post), *dc = dev(comb), *df = dev(fn);
  const size_t parts = (size_t) n * kHcRows * OPS_HC_PARTS;
  float *oa, *ob, *pa, *pb;
  CHECK(hipMalloc(&oa, n * len * 4) == hipSuccess && hipMalloc(&ob, n * len * 4) == hipSuccess &&
        hipMalloc(&pa, parts * 4) == hipSuccess && hipMalloc(&pb, parts * 4) == hipSuccess);
  CHECK(ops_hc_post(dy, dr, dp, dc, kHc, kHcDim, n, oa, nullptr) && ops_hc_dot(df, oa, kHc, kHcDim, n, pa, nullptr));
  CHECK(ops_hc_post_dot(dy, dr, dp, dc, kHc, kHcDim, n, ob, df, pb, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(host(oa, n * len) == host(ob, n * len));
  const std::vector<float> ha = host(pa, parts), hb = host(pb, parts);
  CHECK(std::memcmp(ha.data(), hb.data(), parts * 4) == 0);
  for (void* q : {(void*) dy, (void*) dr, (void*) dp, (void*) dc, (void*) df, (void*) oa, (void*) ob, (void*) pa,
                  (void*) pb})
    CHECK(hipFree(q) == hipSuccess);
  std::printf("  hc_post_dot: %u token%s - ops_hc_post and ops_hc_dot's bits (the streams, every part's sums)\n", n,
              n == 1 ? "" : "s");
}

// ops_hc_mix_pre_rms against ops_hc_mix then ops_hc_pre_rms(_x16): the mixes, x, x16 and the flag - the norm's pre
// another's, or the mix's own
static void hc_mix_pre_rms(uint32_t n, bool x16, bool own) {
  const size_t len = (size_t) kHc * kHcDim;
  std::vector<float> h(n * len), fn(kHcRows * len), scale(3), base((2 + kHc) * kHc), pre(n * kHc), w(kHcDim);
  for (float& v : h) v = uniform() * 2.0f;
  for (float& v : fn) v = uniform() * 0.1f;
  for (float& v : scale) v = uniform() + 1.5f;
  for (float& v : base) v = uniform();
  for (float& v : pre) v = uniform() + 1.0f;
  for (float& v : w) v = 1.0f + uniform() * 0.5f;
  float *dh = dev(h), *df = dev(fn), *ds = dev(scale), *db = dev(base), *dpre = dev(pre), *dw = dev(w), *part;
  CHECK(hipMalloc(&part, (size_t) n * kHcRows * OPS_HC_PARTS * 4) == hipSuccess);
  CHECK(ops_hc_dot(df, dh, kHc, kHcDim, n, part, nullptr));
  const float eps = 1e-6f, hc_eps = 1e-6f;
  constexpr uint32_t kIters = 20;
  const uint32_t rows = x16 ? (n + MM_TILE - 1) / MM_TILE * MM_TILE : n;
  float *m[2][3], *xo[2];
  void* x16o[2] = {nullptr, nullptr};
  int32_t* ov[2] = {nullptr, nullptr};
  for (int k = 0; k < 2; k++) {
    for (int j = 0; j < 3; j++) CHECK(hipMalloc(&m[k][j], (size_t) n * kHc * kHc * 4) == hipSuccess);
    CHECK(hipMalloc(&xo[k], (size_t) n * kHcDim * 4) == hipSuccess);
    if (x16) {
      CHECK(hipMalloc(&x16o[k], (size_t) rows * kHcDim * 2) == hipSuccess && hipMalloc(&ov[k], 4) == hipSuccess);
      CHECK(hipMemset(x16o[k], 0x7F, (size_t) rows * kHcDim * 2) == hipSuccess && hipMemset(ov[k], 0, 4) == hipSuccess);
    }
  }
  const float* p0 = own ? m[0][0] : dpre;  // the norm's pre: another's, or the mix's own
  const float* p1 = own ? m[1][0] : dpre;
  CHECK(ops_hc_mix(part, ds, db, kHc, kHcDim, eps, hc_eps, kIters, n, m[0][0], m[0][1], m[0][2], nullptr) &&
        (x16 ? ops_hc_pre_rms_x16(dh, p0, kHc, kHcDim, dw, eps, n, xo[0], x16o[0], ov[0], nullptr)
             : ops_hc_pre_rms(dh, p0, kHc, kHcDim, dw, eps, n, xo[0], nullptr)));
  // its int8 too (the lane's q8_round of x, in the launch): against q8_round of the plain x, both filled with garbage
  int8_t* q8[2];
  float* q8d[2];
  const size_t nblk = (size_t) n * (kHcDim / 32);
  for (int k = 0; k < 2; k++)
    CHECK(hipMalloc(&q8[k], (size_t) n * kHcDim) == hipSuccess && hipMalloc(&q8d[k], nblk * 4) == hipSuccess &&
          hipMemset(q8[k], 0x55, (size_t) n * kHcDim) == hipSuccess && hipMemset(q8d[k], 0x55, nblk * 4) == hipSuccess);
  CHECK(q8_round(xo[0], n, kHcDim, kHcDim, q8[0], q8d[0], nullptr));
  CHECK(ops_hc_mix_pre_rms(part, ds, db, kHc, kHcDim, eps, hc_eps, kIters, n, m[1][0], m[1][1], m[1][2], dh, p1, dw,
                           xo[1], x16o[1], ov[1], q8[1], q8d[1], nullptr) &&
        hipDeviceSynchronize() == hipSuccess);
  CHECK(host((const uint8_t*) q8[0], (size_t) n * kHcDim) == host((const uint8_t*) q8[1], (size_t) n * kHcDim));
  {
    const std::vector<float> da = host(q8d[0], nblk), db2 = host(q8d[1], nblk);
    CHECK(std::memcmp(da.data(), db2.data(), nblk * 4) == 0);
  }
  CHECK(!ops_hc_mix_pre_rms(part, ds, db, kHc, kHcDim, eps, hc_eps, kIters, n, m[1][0], m[1][1], m[1][2], dh, p1, dw,
                            xo[1], x16o[1], ov[1], q8[1], nullptr, nullptr));  // one of the pair alone
  for (int k = 0; k < 2; k++) CHECK(hipFree(q8[k]) == hipSuccess && hipFree(q8d[k]) == hipSuccess);
  CHECK(host(m[0][0], n * kHc) == host(m[1][0], n * kHc) && host(m[0][1], n * kHc) == host(m[1][1], n * kHc) &&
        host(m[0][2], n * kHc * kHc) == host(m[1][2], n * kHc * kHc));
  const std::vector<float> xa = host(xo[0], (size_t) n * kHcDim), xb = host(xo[1], (size_t) n * kHcDim);
  CHECK(std::memcmp(xa.data(), xb.data(), xa.size() * 4) == 0);
  if (x16) {
    const std::vector<uint16_t> a = host((const uint16_t*) x16o[0], (size_t) rows * kHcDim),
                                b = host((const uint16_t*) x16o[1], (size_t) rows * kHcDim);
    CHECK(a == b && host(ov[0], 1) == host(ov[1], 1));
  }
  for (int k = 0; k < 2; k++) {
    for (int j = 0; j < 3; j++) CHECK(hipFree(m[k][j]) == hipSuccess);
    CHECK(hipFree(xo[k]) == hipSuccess && hipFree(x16o[k]) == hipSuccess && hipFree(ov[k]) == hipSuccess);
  }
  for (void* q : {(void*) dh, (void*) df, (void*) ds, (void*) db, (void*) dpre, (void*) dw, (void*) part})
    CHECK(hipFree(q) == hipSuccess);
  std::printf("  hc_mix_pre_rms: %u token%s%s, the norm's pre %s - ops_hc_mix and ops_hc_pre_rms%s's bits\n", n,
              n == 1 ? "" : "s", x16 ? ", x16" : "", own ? "the mix's own" : "another's", x16 ? "_x16" : "");
}

static void swiglu_x16_rows(bool with_scale, bool finite_lim, bool overflow) {
  constexpr uint32_t kRows = 29, kSlots = 48, kCols = 768;
  std::vector<float> g((size_t) kRows * kCols), u((size_t) kRows * kCols), sc(kRows);
  for (float& v : g) v = uniform() * 6.0f;
  for (float& v : u) v = uniform() * 6.0f;
  for (float& v : sc) v = 0.5f + uniform() * 0.25f;
  if (overflow) u[17] = 90000.0f, sc[0] = 1e6f;
  std::vector<int32_t> idx(kSlots, -1);
  for (uint32_t s = 0; s < kSlots; s++) idx[s] = (s % 5 == 4) ? -1 : (int32_t) ((s * 7) % kRows);
  float *dg = dev(g), *du = dev(u), *ds = dev(sc), *dh;
  int32_t *didx = dev(idx), *oa, *ob;
  uint16_t *xa, *xb;
  const size_t xl = (size_t) kSlots * kCols;
  CHECK(hipMalloc(&dh, (size_t) kRows * kCols * 4) == hipSuccess &&
        hipMalloc(&xa, xl * 2) == hipSuccess && hipMalloc(&xb, xl * 2) == hipSuccess &&
        hipMalloc(&oa, 4) == hipSuccess && hipMalloc(&ob, 4) == hipSuccess);
  CHECK(hipMemset(xa, 0xA5, xl * 2) == hipSuccess && hipMemset(xb, 0x5A, xl * 2) == hipSuccess &&
        hipMemset(oa, 0, 4) == hipSuccess && hipMemset(ob, 0, 4) == hipSuccess);
  const float lim = finite_lim ? 7.0f : INFINITY;
  CHECK(ops_swiglu(dg, du, kCols, lim, with_scale ? ds : nullptr, kRows, dh, nullptr) &&
        mm_x16_rows(dh, kCols, didx, kSlots, kCols, xa, oa, nullptr));
  CHECK(ops_swiglu_x16_rows(dg, du, kCols, lim, with_scale ? ds : nullptr, didx, kSlots, xb, ob, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(host(xa, xl) == host(xb, xl) && host(oa, 1) == host(ob, 1));
  CHECK(!ops_swiglu_x16_rows(dg, du, kCols + 8, lim, ds, didx, kSlots, xb, ob, nullptr) &&
        !ops_swiglu_x16_rows(dg, du, kCols, lim, ds, didx, 0, xb, ob, nullptr));
  for (void* p : {(void*) dg, (void*) du, (void*) ds, (void*) dh, (void*) didx, (void*) xa, (void*) xb, (void*) oa,
                  (void*) ob})
    CHECK(hipFree(p) == hipSuccess);
  std::printf("  swiglu_x16_rows (scale=%d lim=%d ovf=%d): %u slots x %u bit-exact with ops_swiglu + mm_x16_rows\n",
              with_scale, finite_lim, overflow, kSlots, kCols);
}

static void hy4_fused() {
  constexpr uint32_t kHc = 4, kD = 3072;
  const float eps = 1e-5f;
  for (uint32_t n : {1u, 37u}) {
    for (int with_add = 0; with_add < 2; with_add++) {
      std::vector<float> h((size_t) n * kHc * kD), x((size_t) n * kD), add((size_t) n * kD);
      std::vector<float> w(kD), post((size_t) n * kHc);
      for (float& v : h) v = uniform();
      for (float& v : x) v = uniform() * 2.0f;
      for (float& v : add) v = uniform() * 2.0f;
      for (float& v : w) v = 1.0f + uniform() * 0.5f;
      for (float& v : post) v = 0.5f + uniform() * 0.5f;
      float *ha = dev(h), *hb = dev(h), *xa = dev(x), *xb = dev(x), *da = dev(add), *dw = dev(w), *dp = dev(post), *dy;
      CHECK(hipMalloc(&dy, (size_t) n * kD * 4) == hipSuccess);
      if (with_add) CHECK(ops_add(xa, da, (uint64_t) n * kD, nullptr));
      CHECK(ops_rms(xa, kD, kD, dw, eps, n, dy, kD, nullptr) && hy4_hc_post(ha, dy, dp, kHc, kD, n, nullptr));
      CHECK(hy4_rms_hc_post(hb, xb, with_add ? da : nullptr, dw, eps, dp, kHc, kD, n, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      const std::vector<float> oa = host(ha, h.size()), ob = host(hb, h.size());
      CHECK(std::memcmp(oa.data(), ob.data(), h.size() * 4) == 0);
      for (void* p : {(void*) ha, (void*) hb, (void*) xa, (void*) xb, (void*) da, (void*) dw, (void*) dp, (void*) dy})
        CHECK(hipFree(p) == hipSuccess);
    }
  }
  // hy4_head_meta & hy4_scatter_f32
  int32_t* dcnt;
  uint32_t* dxo;
  CHECK(hipMalloc(&dcnt, 64 * 4) == hipSuccess && hipMalloc(&dxo, 64 * 4) == hipSuccess);
  CHECK(hy4_head_meta(dcnt, dxo, 64, 113, 128 * 192, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const auto hcnt = host(dcnt, 64);
  const auto hxo = host(dxo, 64);
  for (uint32_t i = 0; i < 64; i++) CHECK(hcnt[i] == 113 && hxo[i] == i * 128u * 192u);
  CHECK(hipFree(dcnt) == hipSuccess && hipFree(dxo) == hipSuccess);

  std::vector<float> ssrc(31);
  std::vector<int32_t> swh(31);
  for (uint32_t i = 0; i < 31; i++) ssrc[i] = (float) (i + 1) * 0.25f, swh[i] = (int32_t) ((i * 11) % 31);
  float *dsrc = dev(ssrc), *ddst;
  int32_t* dwh = dev(swh);
  CHECK(hipMalloc(&ddst, 31 * 4) == hipSuccess &&
        hy4_scatter_f32(ddst, dsrc, dwh, 31, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const auto sgot = host(ddst, 31);
  for (uint32_t i = 0; i < 31; i++) CHECK(sgot[swh[i]] == ssrc[i]);
  CHECK(hipFree(dsrc) == hipSuccess && hipFree(ddst) == hipSuccess && hipFree(dwh) == hipSuccess);

  // hy4_dfly_pick_fast: schedule-invariant (rows=1 == rows=6 bit-exact), exact argmax + ties, p within 1e-6 of ref
  constexpr uint32_t V = 120064, R = 6;
  std::vector<float> lg((size_t) R * V);
  for (float& v : lg) v = uniform() * 4.0f;
  lg[100] = lg[50000] = 12.5f;  // exact tie -> must pick 100
  lg[V] = lg[V + 7] = lg[V + 70000] = NAN;  // row 1: NaNs (one a block's first) never taken, as dfly_pick_kernel
  for (uint32_t i = 0; i < V; i++) lg[2 * V + i] = -INFINITY;  // row 2: every logit -inf -> 0, as dfly_pick_kernel
  float *dlg = dev(lg), *p_ref, *p_one, *p_many;
  int32_t *id_ref, *id_one, *id_many;
  void* scr;
  CHECK(hipMalloc(&p_ref, R * 4) == hipSuccess && hipMalloc(&p_one, R * 4) == hipSuccess &&
        hipMalloc(&p_many, R * 4) == hipSuccess && hipMalloc(&id_ref, R * 4) == hipSuccess &&
        hipMalloc(&id_one, R * 4) == hipSuccess && hipMalloc(&id_many, R * 4) == hipSuccess &&
        hipMalloc(&scr, hy4_dfly_pick_scratch(R)) == hipSuccess);
  CHECK(hy4_dfly_pick_many(dlg, V, R, id_ref, p_ref, nullptr));
  for (uint32_t r = 0; r < R; r++)
    CHECK(hy4_dfly_pick_fast(dlg + (size_t) r * V, V, 1, id_one + r, p_one + r, scr, nullptr));
  CHECK(hy4_dfly_pick_fast(dlg, V, R, id_many, p_many, scr, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const auto ir = host(id_ref, R), io = host(id_one, R), im = host(id_many, R);
  const auto pr = host(p_ref, R), po = host(p_one, R), pm = host(p_many, R);
  CHECK(io == im && std::memcmp(po.data(), pm.data(), R * 4) == 0);  // 1 row == 6 rows bit-exact
  CHECK(im[0] == 100 && im[1] != 0 && im[1] != 7 && im[1] != 70000 && im[2] == 0);
  for (uint32_t r = 0; r < R; r++)  // (rows 1 and 2's p NaN, as the reference's: their ids alone compared)
    CHECK(im[r] == ir[r] && (r == 1 || r == 2 || std::fabs(pm[r] - pr[r]) <= 1e-6f));
  for (void* p : {(void*) dlg, (void*) p_ref, (void*) p_one, (void*) p_many, (void*) id_ref, (void*) id_one,
                  (void*) id_many, scr})
    CHECK(hipFree(p) == hipSuccess);
  std::printf("  hy4_fused (rms_hc_post, head_meta, scatter_f32, dfly_pick_fast): bit-exact ok\n");
}

static void ink2_fused() {
  // q4x_df_rope_from vs q4x_df_rope
  for (uint32_t n : {1u, 37u, 160u}) {
    constexpr uint32_t kH = 4, kS = kH * Q4X_DF_HEAD;
    const int32_t pos0 = 137;
    std::vector<float> x((size_t) n * kS);
    for (float& v : x) v = uniform() * 3.0f;
    std::vector<int32_t> pos(n);
    for (uint32_t i = 0; i < n; i++) pos[i] = pos0 + (int32_t) i;
    float *xa = dev(x), *xb = dev(x);
    int32_t* dp = dev(pos);
    CHECK(q4x_df_rope(xa, n, kH, kS, dp, 10000.0f, nullptr) &&
          q4x_df_rope_from(xb, n, kH, kS, pos0, 10000.0f, nullptr) && hipDeviceSynchronize() == hipSuccess);
    CHECK(std::memcmp(host(xa, x.size()).data(), host(xb, x.size()).data(), x.size() * 4) == 0);
    CHECK(hipFree(xa) == hipSuccess && hipFree(xb) == hipSuccess && hipFree(dp) == hipSuccess);
  }
  // ops_rms_x16_ctrl_many (out == NULL and out != NULL) vs ink2_loop_ctrl_many + ops_rms_x16_many
  for (uint32_t n : {1u, 16u, 37u, 160u}) {
    constexpr uint32_t kC = 2304, kP = 3;
    const uint32_t n16 = (n + MM_TILE - 1) / MM_TILE * MM_TILE;
    std::vector<float> x((size_t) kP * n * kC), m((size_t) kP * n * kC), g((size_t) kP * n * kC),
        fg((size_t) kP * n * kC), w(kC);
    for (float& v : x) v = uniform() * 2.0f;
    for (float& v : m) v = uniform() * 2.0f;
    for (float& v : g) v = uniform();
    for (float& v : fg) v = uniform();
    for (float& v : w) v = 1.0f + uniform() * 0.5f;
    float *dx = dev(x), *dm = dev(m), *dg = dev(g), *df = dev(fg), *dw = dev(w), *ctl_r, *ya, *yb;
    uint16_t *xa, *xb;
    int32_t *oa, *ob;
    const size_t xl = (size_t) kP * n16 * kC;
    CHECK(hipMalloc(&ctl_r, x.size() * 4) == hipSuccess && hipMalloc(&ya, x.size() * 4) == hipSuccess &&
          hipMalloc(&yb, x.size() * 4) == hipSuccess && hipMalloc(&xa, xl * 2) == hipSuccess &&
          hipMalloc(&xb, xl * 2) == hipSuccess && hipMalloc(&oa, 4) == hipSuccess && hipMalloc(&ob, 4) == hipSuccess);
    CHECK(hipMemset(xa, 0xA5, xl * 2) == hipSuccess && hipMemset(xb, 0x5A, xl * 2) == hipSuccess &&
          hipMemset(oa, 0, 4) == hipSuccess && hipMemset(ob, 0, 4) == hipSuccess);
    Ink2LoopCtrlPart lc[kP];
    OpsCtrl oc[kP];
    OpsRmsPart pa[kP], pb[kP];
    for (uint32_t p = 0; p < kP; p++) {
      const size_t off = (size_t) p * n * kC, xoff = (size_t) p * n16 * kC;
      lc[p] = {dx + off, dm + off, dg + off, df + off, ctl_r + off};
      oc[p] = {dx + off, dm + off, dg + off, df + off, nullptr};
      pa[p] = {ctl_r + off, p == 1 ? nullptr : dw, ya + off, xa + xoff, kC, kC, kC, 0};
      pb[p] = {nullptr, p == 1 ? nullptr : dw, yb + off, xb + xoff, kC, kC, kC, 0};
    }
    CHECK(ink2_loop_ctrl_many(lc, kP, (uint64_t) n * kC, nullptr) &&
          ops_rms_x16_many(pa, kP, kC, 1e-6f, n, oa, nullptr));
    CHECK(ops_rms_x16_ctrl_many(oc, pb, kP, kC, 1e-6f, n, ob, nullptr) && hipDeviceSynchronize() == hipSuccess);
    CHECK(std::memcmp(host(ya, x.size()).data(), host(yb, x.size()).data(), x.size() * 4) == 0);
    CHECK(host(xa, xl) == host(xb, xl) && host(oa, 1) == host(ob, 1));
    for (void* p : {(void*) dx, (void*) dm, (void*) dg, (void*) df, (void*) dw, (void*) ctl_r, (void*) ya, (void*) yb,
                    (void*) xa, (void*) xb, (void*) oa, (void*) ob})
      CHECK(hipFree(p) == hipSuccess);
  }
  std::printf("  ink2_fused (q4x_df_rope_from, ops_rms_x16_ctrl_many, rows>128): bit-exact ok\n");
}

void lfm3_q4x_fused() {
  // 1) ops_rms_add_rms_x16 vs ops_rms_add_rms + mm_x16_whole (rows > 128, pad rows, xn non-NULL & NULL, overflow)
  for (bool null_xn : {false, true})
    for (bool over : {false, true}) {
      const uint32_t rows = 153, dim = 2048, n16 = (rows + MM_TILE - 1) / MM_TILE * MM_TILE;
      std::vector<float> h((size_t) rows * dim), y((size_t) rows * dim), wp(dim), wn(dim);
      for (float& v : h) v = uniform() * 2.0f;
      for (float& v : y) v = uniform() * 2.0f;
      for (float& v : wp) v = 1.0f + uniform() * 0.4f;
      for (float& v : wn) v = over ? 1e5f : (1.0f + uniform() * 0.4f);
      float *ha = dev(h), *hb = dev(h), *ya = dev(y), *yb = dev(y), *dwp = dev(wp), *dwn = dev(wn), *xna, *xnb = nullptr;
      uint16_t *xa, *xb;
      int32_t *oa, *ob;
      const size_t xl = (size_t) n16 * dim;
      CHECK(hipMalloc(&xna, h.size() * 4) == hipSuccess &&
            (null_xn || hipMalloc(&xnb, h.size() * 4) == hipSuccess) &&
            hipMalloc(&xa, xl * 2) == hipSuccess && hipMalloc(&xb, xl * 2) == hipSuccess &&
            hipMalloc(&oa, 4) == hipSuccess && hipMalloc(&ob, 4) == hipSuccess);
      CHECK(hipMemset(xa, 0xA5, xl * 2) == hipSuccess && hipMemset(xb, 0x5A, xl * 2) == hipSuccess &&
            hipMemset(oa, 0, 4) == hipSuccess && hipMemset(ob, 0, 4) == hipSuccess);
      CHECK(ops_rms_add_rms(ha, ya, dwp, dwn, 1e-6f, dim, rows, xna, nullptr) &&
            mm_x16_whole(xna, dim, rows, dim, xa, oa, nullptr));
      CHECK(ops_rms_add_rms_x16(hb, yb, dwp, dwn, 1e-6f, dim, rows, xnb, xb, ob, nullptr) &&
            hipDeviceSynchronize() == hipSuccess);
      CHECK(std::memcmp(host(ha, h.size()).data(), host(hb, h.size()).data(), h.size() * 4) == 0);
      CHECK(std::memcmp(host(ya, y.size()).data(), host(yb, y.size()).data(), y.size() * 4) == 0);
      if (!null_xn) CHECK(std::memcmp(host(xna, h.size()).data(), host(xnb, h.size()).data(), h.size() * 4) == 0);
      CHECK(host(xa, xl) == host(xb, xl) && host(oa, 1) == host(ob, 1) && host(ob, 1)[0] == (over ? 1 : 0));
      for (void* p : {(void*) ha, (void*) hb, (void*) ya, (void*) yb, (void*) dwp, (void*) dwn, (void*) xna,
                      (void*) xnb, (void*) xa, (void*) xb, (void*) oa, (void*) ob})
        if (p) CHECK(hipFree(p) == hipSuccess);
    }

  // 2) ops_swiglu_x16 with h == NULL and rows > 128 vs ops_swiglu + mm_x16_whole
  for (bool over : {false, true}) {
    const uint32_t rows = 165, ff = 2048, n16 = (rows + MM_TILE - 1) / MM_TILE * MM_TILE;
    std::vector<float> g((size_t) rows * ff), u((size_t) rows * ff);
    for (float& v : g) v = uniform() * 3.0f;
    for (float& v : u) v = over ? 4e4f : uniform() * 3.0f;
    float *dg = dev(g), *du = dev(u), *ha;
    uint16_t *xa, *xb;
    int32_t *oa, *ob;
    const size_t xl = (size_t) n16 * ff;
    CHECK(hipMalloc(&ha, g.size() * 4) == hipSuccess && hipMalloc(&xa, xl * 2) == hipSuccess &&
          hipMalloc(&xb, xl * 2) == hipSuccess && hipMalloc(&oa, 4) == hipSuccess && hipMalloc(&ob, 4) == hipSuccess);
    CHECK(hipMemset(xa, 0xA5, xl * 2) == hipSuccess && hipMemset(xb, 0x5A, xl * 2) == hipSuccess &&
          hipMemset(oa, 0, 4) == hipSuccess && hipMemset(ob, 0, 4) == hipSuccess);
    CHECK(ops_swiglu(dg, du, ff, INFINITY, nullptr, rows, ha, nullptr) &&
          mm_x16_whole(ha, ff, rows, ff, xa, oa, nullptr));
    CHECK(ops_swiglu_x16(dg, du, ff, INFINITY, nullptr, rows, nullptr, xb, ob, nullptr) &&
          hipDeviceSynchronize() == hipSuccess);
    CHECK(host(xa, xl) == host(xb, xl) && host(oa, 1) == host(ob, 1) && host(ob, 1)[0] == (over ? 1 : 0));
    for (void* p : {(void*) dg, (void*) du, (void*) ha, (void*) xa, (void*) xb, (void*) oa, (void*) ob})
      CHECK(hipFree(p) == hipSuccess);
  }

  // 3) q4x_top_fast bit-exact vs q4x_top (with & without p, ties, varied V and rows)
  for (uint32_t V : {1023u, 65536u, 128003u})
    for (uint32_t rows : {1u, 7u}) {
      const uint32_t stride = V + 17;
      std::vector<float> logits((size_t) rows * stride);
      for (float& v : logits) v = uniform() * 6.0f;
      for (uint32_t r = 0; r < rows; r++) {
        logits[(size_t) r * stride + 137] = 12.25f;
        logits[(size_t) r * stride + 991] = 12.25f;  // tie: lowest index (137) must win
      }
      float *dl = dev(logits), *pa, *pb;
      int32_t *ia, *ib;
      void* sc;
      CHECK(hipMalloc(&ia, rows * 4) == hipSuccess && hipMalloc(&ib, rows * 4) == hipSuccess &&
            hipMalloc(&pa, rows * 4) == hipSuccess && hipMalloc(&pb, rows * 4) == hipSuccess &&
            hipMalloc(&sc, q4x_top_scratch(rows)) == hipSuccess);
      CHECK(q4x_top(dl, V, rows, stride, ia, pa, nullptr) &&
            q4x_top_fast(dl, V, rows, stride, ib, pb, sc, nullptr) && hipDeviceSynchronize() == hipSuccess);
      auto hia = host(ia, rows), hib = host(ib, rows);
      auto hpa = host(pa, rows), hpb = host(pb, rows);
      CHECK(hia == hib && std::memcmp(hpa.data(), hpb.data(), rows * 4) == 0);
      for (uint32_t r = 0; r < rows; r++) CHECK(hib[r] == 137);
      // also p == nullptr
      CHECK(q4x_top_fast(dl, V, rows, stride, ib, nullptr, sc, nullptr) && hipDeviceSynchronize() == hipSuccess);
      CHECK(host(ib, rows) == hia);
      for (void* p : {(void*) dl, (void*) ia, (void*) ib, (void*) pa, (void*) pb, sc}) CHECK(hipFree(p) == hipSuccess);
    }

  // 4) q4x_df_topk bit-exact vs CPU reference (including ties and NaNs)
  {
    const uint32_t rows = 5, V = 65537, K = 16;
    std::vector<float> logits((size_t) rows * V);
    for (float& v : logits) v = uniform() * 8.0f;
    for (uint32_t r = 0; r < rows; r++) {
      logits[(size_t) r * V + 100] = 15.5f;
      logits[(size_t) r * V + 50000] = 15.5f;
      logits[(size_t) r * V + 200] = NAN;
    }
    float *dl = dev(logits), *dv;
    int32_t* di;
    CHECK(hipMalloc(&dv, (size_t) rows * K * 4) == hipSuccess && hipMalloc(&di, (size_t) rows * K * 4) == hipSuccess);
    CHECK(q4x_df_topk(dl, rows, V, K, dv, di, nullptr) && hipDeviceSynchronize() == hipSuccess);
    auto gv = host(dv, (size_t) rows * K);
    auto gi_f = host(di, (size_t) rows * K);
    for (uint32_t r = 0; r < rows; r++) {
      std::vector<float> rv(K, -INFINITY);
      std::vector<int32_t> ri(K, INT32_MAX);
      for (uint32_t i = 0; i < V; i++) {
        const float x = logits[(size_t) r * V + i];
        auto better = [](float a, int32_t ia, float b, int32_t ib) { return a > b || (a == b && ia < ib); };
        if (!better(x, (int32_t) i, rv[K - 1], ri[K - 1])) continue;
        uint32_t j = K - 1;
        for (; j > 0 && better(x, (int32_t) i, rv[j - 1], ri[j - 1]); j--) rv[j] = rv[j - 1], ri[j] = ri[j - 1];
        rv[j] = x, ri[j] = (int32_t) i;
      }
      for (uint32_t j = 0; j < K; j++) {
        CHECK(gi_f[r * K + j] == ri[j]);
        CHECK(std::memcmp(&gv[r * K + j], &rv[j], 4) == 0);
      }
    }
    CHECK(hipFree(dl) == hipSuccess && hipFree(dv) == hipSuccess && hipFree(di) == hipSuccess);
  }
  std::printf("  lfm3_q4x_fused (ops_rms_add_rms_x16, ops_swiglu_x16 null-h/rows>128, q4x_top_fast, q4x_df_topk): bit-exact ok\n");
}

int main() {
  std::printf("[test_fuse_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_fuse_gpu] skipped: no GPU\n");
    return 77;
  }
  kv_finish();
  x16_ops(3, false);   // a tile's 13 pad rows
  x16_ops(16, true);   // a whole tile, and the overflow flag
  rms_many(1), rms_many(16), rms_many(37);
  swiglu_x16_rows(true, true, false);
  swiglu_x16_rows(false, false, false);
  swiglu_x16_rows(true, false, true);
  hy4_fused();
  ink2_fused();
  lfm3_q4x_fused();
  gather_sum_add();
  for (uint32_t n : {1u, 3u, 9u, 70u}) hc_post_dot(n);  // 70: a tile's worth, the two launches
  hc_mix_pre_rms(1, false, false);
  hc_mix_pre_rms(1, true, false);
  hc_mix_pre_rms(5, true, true);
  hc_mix_pre_rms(9, false, true);
  std::printf("[test_fuse_gpu] ok\n");
  return 0;
}
