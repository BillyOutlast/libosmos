// hy4_calib - Hy4-flash's calibration sums through its probe (hy4_forward_probe): a prompt of ids in reads of S tokens
// (the engine's prompt math, every row kept), each step's inputs summed on the GPU, written at the end - runs add up
// (a file there is read and added to), so a calibration is many prompts run one after another.
//
//   hy4_calib <GGUF> <ids: int32 file> [S=2048]
//   HESS=dir        GPTQ's sums: X^T X of each dense matrix's input, float64 [dim][dim], dir/blk.<L>.<step>.f64 (steps:
//                   attn_x, q_x, attn_out_x, ffn_x, ffn_down_x, routed_up_x, sh_down_x, eg_x - the probe's,
//                   osmos/hy4/forward.h) and dir/head_x.f64; dir/tokens.<a>-<b> the rows summed into those layers'
//                   sums (runs of one range add up; a pass's own file, so passes are not counted twice)
//   HESS_LAYERS=a-b those layers' sums alone (default every layer: a 64-head layer's attn_out_x is 16384^2 - 2.1 GB on
//                   the GPU - so a calibration runs its layers in passes); HESS_HEAD=0 not the head's
//   IMATRIX=path    the routed experts' importance (llama.cpp's imatrix GGUF: <tensor>.in_sum2 F32 [cols][experts],
//                   <tensor>.counts F32 [experts]): each expert's inputs' squares summed over the tokens routed to it -
//                   gate and up the token's latent row (rin), down its weighted SwiGLU row (exp_h)
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <map>
#include <string>
#include <vector>

#include "bench_common.h"

extern "C" {
#include "osmos/gpu/ink2_ops.h"
#include "osmos/hy4/forward.h"
#include "osmos/model/gguf.h"
}

#define CHECK(x)                                                           \
  do {                                                                     \
    if (!(x)) {                                                            \
      std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

__global__ void add_kernel(double* acc, const float* x, uint64_t n) {
  for (uint64_t i = blockIdx.x * (uint64_t) blockDim.x + threadIdx.x; i < n; i += (uint64_t) gridDim.x * blockDim.x)
    acc[i] += (double) x[i];
}

// sum[e][c] += x[list[j]][c]^2 over expert e's list (off[e] .. off[e + 1]): a block an expert, no atomics - its order
// the list's, the same bits every run
__global__ void imat_kernel(double* sum, const float* x, uint32_t dim, const int32_t* list, const int32_t* off) {
  const uint32_t e = blockIdx.x;
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    double s = 0;
    for (int32_t j = off[e]; j < off[e + 1]; j++) {
      const double v = x[(uint64_t) list[j] * dim + c];
      s += v * v;
    }
    sum[(uint64_t) e * dim + c] += s;
  }
}

struct Hess {
  uint32_t dim;
  double* acc;
};

struct Imat {
  double *gu, *dn;               // [E][lat], [E][ffe] on the GPU
  std::vector<double> cnt;        // [E]
};

struct Calib {
  const Hy4Geometry* g;
  std::map<std::string, Hess> hess;  // "blk.L.step" or "head_x"
  float* scratch = nullptr;          // a gram's F32 [dim][dim]
  std::map<int, Imat> imat;          // a MoE layer's
  const float* rin = nullptr;        // the layer's latent rows (the probe's "rin", alive until its experts end)
  std::vector<int32_t> idx, rows;    // the layer's picks and their rows (host)
  int32_t *d_list = nullptr, *d_off = nullptr;
};

static std::string key(const char* step, int layer) {
  return layer < 0 ? std::string(step) : "blk." + std::to_string(layer) + "." + step;
}

static void probe(const char* step, int layer, int, void* dev, uint64_t n, bool ints, void* arg) {
  Calib* c = (Calib*) arg;
  const std::string name(step);
  if (auto it = c->hess.find(key(step, layer)); it != c->hess.end() && !ints) {
    const uint32_t dim = it->second.dim;
    CHECK(n % dim == 0);
    const uint64_t nn = (uint64_t) dim * dim;
    CHECK(hipMemset(c->scratch, 0, nn * 4) == hipSuccess);
    CHECK(ink2_gram((const float*) dev, (uint32_t) (n / dim), dim, c->scratch, nullptr));
    add_kernel<<<1024, 256>>>(it->second.acc, c->scratch, nn);
    CHECK(hipDeviceSynchronize() == hipSuccess);
  }
  auto im = c->imat.find(layer);
  if (im == c->imat.end()) return;
  const uint32_t K = (uint32_t) c->g->n_used, E = (uint32_t) c->g->n_experts;
  const uint32_t lat = (uint32_t) c->g->latent, ffe = (uint32_t) c->g->ff_exp;
  if (name == "rin") c->rin = (const float*) dev;
  if (name == "route_idx" || name == "route_rows") {
    std::vector<int32_t>& h = name == "route_idx" ? c->idx : c->rows;
    h.resize(n);
    CHECK(hipMemcpy(h.data(), dev, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  }
  if (name != "exp_h") return;
  const uint64_t nk = c->idx.size();
  CHECK(c->rin && nk && c->rows.size() == nk && n == nk * ffe);
  std::vector<int32_t> off(E + 1, 0), tok(nk), row(nk), at(E);
  for (uint64_t q = 0; q < nk; q++) {
    CHECK(c->idx[q] >= 0 && (uint32_t) c->idx[q] < E);
    off[c->idx[q] + 1]++;
  }
  for (uint32_t e = 0; e < E; e++) off[e + 1] += off[e], at[e] = off[e];
  for (uint64_t q = 0; q < nk; q++) {  // each expert's picks in pick order: its tokens and its rows
    const int32_t e = c->idx[q], j = at[e]++;
    tok[j] = (int32_t) (q / K), row[j] = c->rows[q];
    im->second.cnt[e] += 1;
  }
  CHECK(hipMemcpy(c->d_off, off.data(), (E + 1) * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(c->d_list, tok.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  imat_kernel<<<E, 256>>>(im->second.gu, c->rin, lat, c->d_list, c->d_off);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(c->d_list, row.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  imat_kernel<<<E, 256>>>(im->second.dn, (const float*) dev, ffe, c->d_list, c->d_off);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  c->rin = nullptr, c->idx.clear(), c->rows.clear();
}

// dir/<name>.f64: the sums added to what is there, written whole (.part, renamed)
static void flush_hess(const std::string& dir, const std::string& name, const Hess& h) {
  const uint64_t nn = (uint64_t) h.dim * h.dim;
  std::vector<double> sum(nn, 0.0), got(nn);
  const std::string path = dir + "/" + name + ".f64";
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    CHECK(std::fread(sum.data(), 8, nn, f) == nn);
    std::fclose(f);
  }
  CHECK(hipMemcpy(got.data(), h.acc, nn * 8, hipMemcpyDeviceToHost) == hipSuccess);
  for (uint64_t i = 0; i < nn; i++) sum[i] += got[i];
  FILE* f = std::fopen((path + ".part").c_str(), "wb");
  CHECK(f && std::fwrite(sum.data(), 8, nn, f) == nn && std::fclose(f) == 0);
  CHECK(std::rename((path + ".part").c_str(), path.c_str()) == 0);
}

// the imatrix GGUF: each MoE layer's gate, up (the same sums: one input) and down, added to the file's when there
static void flush_imat(const char* path, const Calib& c) {
  const uint32_t E = (uint32_t) c.g->n_experts, lat = (uint32_t) c.g->latent, ffe = (uint32_t) c.g->ff_exp;
  struct T {
    std::string name;
    uint32_t cols;
    std::vector<float> v;  // in_sum2 [E][cols], then counts [E]
  };
  std::vector<T> ts;
  for (const auto& [l, im] : c.imat) {
    std::vector<double> gu((uint64_t) E * lat), dn((uint64_t) E * ffe);
    CHECK(hipMemcpy(gu.data(), im.gu, gu.size() * 8, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(dn.data(), im.dn, dn.size() * 8, hipMemcpyDeviceToHost) == hipSuccess);
    const std::string b = "blk." + std::to_string(l) + ".ffn_";
    for (const char* kind : {"gate", "up", "down"}) {
      const bool down = kind[0] == 'd';
      T t{b + kind + "_exps.weight", down ? ffe : lat, {}};
      const std::vector<double>& s = down ? dn : gu;
      t.v.assign(s.begin(), s.end());
      t.v.insert(t.v.end(), im.cnt.begin(), im.cnt.end());
      ts.push_back(std::move(t));
    }
  }
  char err[OSMOS_ERR] = "";
  if (Gguf* old = access(path, F_OK) == 0 ? gguf_create(path, err) : nullptr) {  // runs add up
    for (T& t : ts) {
      const GgufTensor *a = gguf_tensor(old, (t.name + ".in_sum2").c_str()), *n = gguf_tensor(old, (t.name + ".counts").c_str());
      CHECK(a && n && a->bytes == (uint64_t) E * t.cols * 4 && n->bytes == (uint64_t) E * 4);
      std::vector<float> prev(E * (uint64_t) t.cols + E);
      const int fd = open(old->paths[a->file], O_RDONLY);
      CHECK(fd >= 0 && pread(fd, prev.data(), a->bytes, (off_t) a->offset) == (ssize_t) a->bytes &&
            pread(fd, prev.data() + (uint64_t) E * t.cols, n->bytes, (off_t) n->offset) == (ssize_t) n->bytes);
      close(fd);
      for (size_t i = 0; i < prev.size(); i++) t.v[i] += prev[i];
    }
    gguf_destroy(old);
  } else
    CHECK(access(path, F_OK) != 0);  // a file there that is not a GGUF: refused, not overwritten
  auto s = [](const std::string& x) {
    std::string o(8, '\0');
    const uint64_t n = x.size();
    std::memcpy(o.data(), &n, 8);
    return o + x;
  };
  std::string head = "GGUF", info, data;
  const uint32_t ver = 3, al = 32, f32 = 0, two = 2, one = 1, u32 = 4;
  const uint64_t nt = ts.size() * 2, nkv = 1;
  head.append((const char*) &ver, 4).append((const char*) &nt, 8).append((const char*) &nkv, 8);
  head += s("general.alignment"), head.append((const char*) &u32, 4).append((const char*) &al, 4);
  for (const T& t : ts) {
    const uint64_t cols = t.cols, e = E, o1 = data.size();
    data.append((const char*) t.v.data(), (size_t) E * t.cols * 4), data.append((-data.size()) % 32, '\0');
    const uint64_t o2 = data.size();
    data.append((const char*) (t.v.data() + (uint64_t) E * t.cols), (size_t) E * 4), data.append((-data.size()) % 32, '\0');
    info += s(t.name + ".in_sum2") + std::string((const char*) &two, 4) + std::string((const char*) &cols, 8) +
            std::string((const char*) &e, 8) + std::string((const char*) &f32, 4) + std::string((const char*) &o1, 8);
    info += s(t.name + ".counts") + std::string((const char*) &one, 4) + std::string((const char*) &e, 8) +
            std::string((const char*) &f32, 4) + std::string((const char*) &o2, 8);
  }
  std::string all = head + info;
  all.append((-all.size()) % 32, '\0');
  const std::string part = std::string(path) + ".part";
  FILE* f = std::fopen(part.c_str(), "wb");
  CHECK(f && std::fwrite(all.data(), 1, all.size(), f) == all.size() &&
        std::fwrite(data.data(), 1, data.size(), f) == data.size() && std::fclose(f) == 0);
  CHECK(std::rename(part.c_str(), path) == 0);
}

int main(int argc, char** argv) {
  if (argc < 3) return std::fprintf(stderr, "usage: hy4_calib <GGUF> <ids.i32> [step=2048]\n"), 2;
  const char *hdir = getenv("HESS"), *ipath = getenv("IMATRIX");
  if (!hdir && !ipath) return std::fprintf(stderr, "hy4_calib: HESS=dir and/or IMATRIX=path\n"), 2;
  const uint32_t S = argc > 3 ? (uint32_t) atoi(argv[3]) : 2048;
  struct stat st;
  CHECK(stat(argv[2], &st) == 0 && st.st_size > 0 && st.st_size % 4 == 0);
  std::vector<int32_t> ids(st.st_size / 4);
  FILE* fi = std::fopen(argv[2], "rb");
  CHECK(fi && std::fread(ids.data(), 4, ids.size(), fi) == ids.size());
  std::fclose(fi);
  const uint32_t P = (uint32_t) ids.size();
  char err[OSMOS_ERR] = "", gerr[OSMOS_ERR] = "";
  Gguf* g = gguf_create(argv[1], gerr);
  if (!g) std::fprintf(stderr, "%s\n", gerr);
  CHECK(g);
  Hy4Weights* w = hy4_weights_create(g, err);
  if (!w) std::fprintf(stderr, "%s\n", err);
  CHECK(w);
  const Hy4Geometry& G = w->geo;
  for (int32_t id : ids) CHECK(id >= 0 && id < G.n_vocab);
  Calib c;
  c.g = &G;
  int lo = 0, hi = G.n_layers - 1;
  if (const char* r = getenv("HESS_LAYERS")) CHECK(std::sscanf(r, "%d-%d", &lo, &hi) == 2 && 0 <= lo && lo <= hi && hi < G.n_layers);
  uint32_t most = 0;
  auto hess = [&](const char* step, int l, uint32_t dim) {  // the sums made before the forward: its room what is left
    Hess h{dim, nullptr};
    CHECK(hipMalloc(&h.acc, (uint64_t) dim * dim * 8) == hipSuccess && hipMemset(h.acc, 0, (uint64_t) dim * dim * 8) == hipSuccess);
    c.hess[key(step, l)] = h;
    most = std::max(most, dim);
  };
  const uint32_t D = (uint32_t) G.n_embd, lat = (uint32_t) G.latent, ffe = (uint32_t) G.ff_exp;
  const uint32_t E = (uint32_t) G.n_experts, K = (uint32_t) G.n_used;
  for (int l = lo; hdir && l <= hi; l++) {
    hess("attn_x", l, D), hess("q_x", l, (uint32_t) G.q_lora), hess("attn_out_x", l, (uint32_t) (G.n_heads[l] * G.v_dim));
    hess("ffn_x", l, D);
    if (G.engram[l]) hess("eg_x", l, (uint32_t) ((G.engram_ngram - 1) * G.engram_heads * G.engram_dim));
    if (l < G.n_dense)
      hess("ffn_down_x", l, (uint32_t) G.n_ff);
    else
      hess("routed_up_x", l, lat), hess("sh_down_x", l, ffe * (uint32_t) G.n_shexp);
  }
  const bool head = hdir && !(getenv("HESS_HEAD") && !strcmp(getenv("HESS_HEAD"), "0"));
  if (head) hess("head_x", -1, D);
  if (most) CHECK(hipMalloc(&c.scratch, (uint64_t) most * most * 4) == hipSuccess);
  for (int l = G.n_dense; ipath && l < G.n_layers; l++) {
    Imat im{nullptr, nullptr, std::vector<double>(E, 0.0)};
    CHECK(hipMalloc(&im.gu, (uint64_t) E * lat * 8) == hipSuccess && hipMemset(im.gu, 0, (uint64_t) E * lat * 8) == hipSuccess);
    CHECK(hipMalloc(&im.dn, (uint64_t) E * ffe * 8) == hipSuccess && hipMemset(im.dn, 0, (uint64_t) E * ffe * 8) == hipSuccess);
    c.imat[l] = std::move(im);
  }
  if (ipath) CHECK(hipMalloc(&c.d_list, (uint64_t) S * K * 4) == hipSuccess && hipMalloc(&c.d_off, (E + 1) * 4) == hipSuccess);
  std::vector<int> fds(g->n_files);
  for (int i = 0; i < g->n_files; i++) CHECK((fds[i] = open(g->paths[i], O_RDONLY)) >= 0);
  const Hy4Options o = {S, P + 64, head ? S : 1, false, false, FIT_BUDGET_NOW};
  Hy4Forward* f = hy4_forward_create(w, fds.data(), &o, err);
  if (!f) std::fprintf(stderr, "%s\n", err);
  CHECK(f);
  Hy4Seq* s = hy4_seq_create(f, err);
  CHECK(s);
  if (!head) CHECK(hy4_seq_prompt(s, P));  // the head's rows not needed: the last alone kept
  hy4_forward_probe(f, probe, &c);
  const auto t0 = std::chrono::steady_clock::now();
  Hy4Seq* const seqs[1] = {s};
  for (uint32_t at = 0; at < P; at += S) {
    const uint32_t lens[1] = {P - at < S ? P - at : S};
    if (!hy4_step_read(f, seqs, lens, 1, ids.data() + at, err)) std::fprintf(stderr, "%s\n", err), std::exit(1);
  }
  hy4_forward_probe(f, nullptr, nullptr);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  for (const auto& [name, h] : c.hess) flush_hess(hdir, name, h);
  if (hdir) {
    const std::string path = std::string(hdir) + "/tokens." + std::to_string(lo) + "-" + std::to_string(hi);
    long long had = 0;
    if (FILE* t = std::fopen(path.c_str(), "r")) {
      CHECK(std::fscanf(t, "%lld", &had) == 1);
      std::fclose(t);
    }
    FILE* t = std::fopen(path.c_str(), "w");
    CHECK(t && std::fprintf(t, "%lld\n", had + P) > 0 && std::fclose(t) == 0);
  }
  if (ipath) flush_imat(ipath, c);
  std::printf("hy4_calib: %u tokens in reads of %u, %.1f s; %zu sums (layers %d-%d%s)%s\n", P, S, secs, c.hess.size(), lo,
              hi, head ? ", the head" : "", ipath ? ", the experts' imatrix" : "");
  hy4_seq_destroy(s);
  hy4_forward_destroy(f);
  hy4_weights_destroy(w);
  for (int fd : fds) close(fd);
  gguf_destroy(g);
  return 0;
}
