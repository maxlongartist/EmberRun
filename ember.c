// Single-sequence SmolLM2-135M CPU decoder. Little endian, C11.
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { D = 576, F = 1536, H = 64, K = 192, L = 30, V = 49152, TILE = 256 };
static int q4;
static long model_size;
static int stride(int n) { return q4 ? n / 32 * 20 : n + 4; }
static FILE *file;
static unsigned char *pool, scratch[TILE * (F + 4)];
static long cap, offset;
static double streamed;
static int context;
typedef struct {
  float s;
  int8_t q[H];
} Block;
static Block *kv;
static void fail(const char *msg) {
  fprintf(stderr, "%s\n", msg);
  exit(1);
}

// Resident prefix never evicted by the sequential scan through cold layers.
static unsigned char *take(int n) {
  static long cursor = -1;
  long pos = offset;
  offset += n;
  if (offset <= cap)
    return pool + pos;
  if (n > (int)sizeof scratch ||
      (pos != cursor && fseek(file, pos, SEEK_SET)) ||
      fread(scratch, 1, n, file) != (size_t)n)
    fail("weight read failed");
  cursor = offset;
  streamed += n;
  return scratch;
}
static float scalar(const void *p) {
  float s;
  memcpy(&s, p, 4);
  return s;
}
static float quant(int8_t *q, const float *x, int n) {
  float a = 1e-20f;
  for (int i = 0; i < n; i++)
    a = fmaxf(a, fabsf(x[i]));
  float inv = 127 / a;
  for (int i = 0; i < n; i++)
    q[i] = (int8_t)roundf(x[i] * inv);
  return a / 127;
}
#include "kernels.h"
// One FP32 scale and 16 bytes per group. Independent halves allow SIMD.
static float dot4(const unsigned char *p, const int8_t *x, int n) {
  float sum = 0;
  for (int i = 0; i < n; i += 32, p += 20) {
    int acc = group4(p + 4, x + i);
    sum += scalar(p) * acc;
  }
  return sum;
}
#include "mapping.h"
#include "workers.h"
// Apply each weight tile to every token before advancing the file cursor.
enum { BATCH = 16, DRAFT = 4 };
static void linear(float *y, const float *x, int rows, int cols, int batch) {
  static int8_t q[BATCH * F];
  float scales[BATCH];
  for (int t = 0; t < batch; t++)
    scales[t] = quant(q + t * cols, x + t * cols, cols);
  int pitch = stride(cols);
  for (int i = 0; i < rows;) {
    int count = rows - i;
    if (offset + count * pitch > cap && count > TILE)
      count = TILE;
    const unsigned char *p = take(count * pitch);
    dispatch((Matrix){y + i, q, p, count, cols, scales, batch, rows});
    i += count;
  }
}
static void norm(float *y, const float *x, int batch) {
  unsigned char *w = take(D * 4);
  for (int t = 0; t < batch; t++, x += D, y += D) {
    float a = 0;
    for (int i = 0; i < D; i++)
      a += x[i] * x[i];
    float scale = 1 / sqrtf(a / D + 1e-5f);
    for (int i = 0; i < D; i++)
      y[i] = x[i] * scale * scalar(w + 4 * i);
  }
}
static float cosine[BATCH][H / 2], sine[BATCH][H / 2];
static void rotations(int pos, int batch) {
  for (int i = 0; i < H / 2; i++) {
    float frequency = powf(100000, -2.f * i / H);
    for (int t = 0; t < batch; t++) {
      float phase = (pos + t) * frequency;
      cosine[t][i] = cosf(phase);
      sine[t][i] = sinf(phase);
    }
  }
}
static void rope(float *x, int n, int t) {
  for (int j = 0; j < n; j += H)
    for (int i = 0; i < H / 2; i++) {
      float c = cosine[t][i], s = sine[t][i], a = x[j + i],
            b = x[j + i + H / 2];
      x[j + i] = a * c - b * s;
      x[j + i + H / 2] = a * s + b * c;
    }
}
static void attention(float *out, float *q, float *k, float *v, int layer,
                      int pos, int slot) {
  rope(q, D, slot);
  rope(k, K, slot);
  for (int g = 0; g < 3; g++) {
    Block *b = kv + (layer * 3 + g) * context * 2;
    b[2 * pos].s = quant(b[2 * pos].q, k + g * H, H);
    b[2 * pos + 1].s = quant(b[2 * pos + 1].q, v + g * H, H);
    for (int h = g * 3; h < g * 3 + 3; h++) {
      float scores[8192], peak = -1e30f, total = 0;
      Block query;
      query.s = quant(query.q, q + h * H, H);
      for (int t = 0; t <= pos; t++) {
        Block key = b[2 * t];
        scores[t] = dot(query.q, key.q, H) * query.s * key.s / 8;
        peak = fmaxf(peak, scores[t]);
      }
      float *y = out + h * H;
      memset(y, 0, H * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        Block value = b[2 * t + 1];
        float p = expf(scores[t] - peak);
        total += p;
        for (int j = 0; j < H; j++)
          y[j] += p * value.s * value.q[j];
      }
      for (int j = 0; j < H; j++)
        y[j] /= total;
    }
  }
}
#ifdef EMBER_GPU
#ifdef _WIN32
static int (*gpu_head)(const int8_t *, int *);
static int gpu_start(const void *data) {
  wchar_t path[MAX_PATH];
  DWORD n = GetModuleFileNameW(NULL, path, MAX_PATH);
  if (!n || n >= MAX_PATH)
    return 0;
  wchar_t *end = wcsrchr(path, L'\\');
  if (!end || end - path + 17 >= MAX_PATH)
    return 0;
  wcscpy(end + 1, L"ember_cuda.dll");
  HMODULE dll = LoadLibraryExW(path, NULL,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                   LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!dll)
    return 0;
  int (*start)(const void *) =
      (int (*)(const void *))GetProcAddress(dll, "gpu_start");
  gpu_head = (int (*)(const int8_t *, int *))GetProcAddress(dll, "gpu_head");
  return start && gpu_head && start(data);
}
#else
extern int gpu_start(const void *);
extern int gpu_head(const int8_t *, int *);
#endif
static void project_gpu(float *logits, const float *z) {
  int8_t x[D];
  static int sums[V];
  float s = quant(x, z, D);
  if (!gpu_head(x, sums))
    fail("GPU projection failed");
  int check = getenv("EMBER_VERIFY_GPU") != NULL;
  for (int j = 0; j < V; j++) {
    unsigned char *p = pool + 8 + j * (D + 4);
    if (check && dot(x, (int8_t *)(p + 4), D) != sums[j])
      fail("GPU dot mismatch");
    logits[j] = s * (scalar(p) * sums[j]);
  }
}
#endif
static void embedding(float *x, int id) {
  offset = 8 + id * (stride(D));
  unsigned char *p = take(stride(D));
  if (q4) {
    for (int i = 0; i < D; i += 32, p += 20) {
      for (int j = 0; j < 16; j++) {
        x[i + j] = scalar(p) * ((p[4 + j] & 15) - 8);
        x[i + j + 16] = scalar(p) * ((p[4 + j] >> 4) - 8);
      }
    }
  } else
    for (int i = 0; i < D; i++)
      x[i] = scalar(p) * (int8_t)p[i + 4];
}
static void forward(const int *ids, int pos, int batch, int predictions,
                    int *result) {
  enum { QKV = D + 2 * K };
  static float x[BATCH * D], z[BATCH * D], qkv[BATCH * QKV], tmp[BATCH * D],
      pair[BATCH * 2 * F], gate[BATCH * F];
  static float logits[(DRAFT + 1) * V];
  rotations(pos, batch);
  for (int t = 0; t < batch; t++)
    embedding(x + t * D, ids[t]);
  offset = 8 + V * stride(D);
  for (int l = 0; l < L; l++) {
    norm(z, x, batch);
    // The pack stores Q,K,V and gate,up consecutively with identical row
    // widths.
    linear(qkv, z, QKV, D, batch);
    for (int t = 0; t < batch; t++) {
      float *q = qkv + t * QKV;
      attention(z + t * D, q, q + D, q + D + K, l, pos + t, t);
    }
    linear(tmp, z, D, D, batch);
    for (int i = 0; i < batch * D; i++)
      x[i] += tmp[i];
    norm(z, x, batch);
    linear(pair, z, 2 * F, D, batch);
    for (int t = 0; t < batch; t++) {
      float *g = pair + 2 * t * F;
      for (int i = 0; i < F; i++)
        gate[t * F + i] = g[i] * (g[i + F] / (1 + expf(-g[i])));
    }
    linear(tmp, gate, D, F, batch);
    for (int i = 0; i < batch * D; i++)
      x[i] += tmp[i];
  }
  if (!predictions)
    return;
  norm(z, x + (batch - predictions) * D, predictions);
  if (offset != model_size)
    fail("bad layout");
  offset = 8;
#ifdef EMBER_GPU
  for (int t = 0; t < predictions; t++)
    project_gpu(logits + t * V, z + t * D);
#else
  linear(logits, z, V, D, predictions);
#endif
  for (int t = 0; t < predictions; t++) {
    const float *scores = logits + t * V;
    int best = 0;
    for (int j = 1; j < V; j++)
      if (scores[j] > scores[best])
        best = j;
    result[t] = best;
  }
}

// Propose a prior continuation of the longest recent matching suffix.
// Candidates must come entirely from the already committed token history.
static int propose(int *ids, int len, int limit) {
  if (limit <= 0)
    return 0;
  for (int size = 8; size >= 3; size--) {
    for (int i = len - size - 1; i >= 0 && i >= len - 2048; i--) {
      if (ids[i] != ids[len - size] ||
          memcmp(ids + i, ids + len - size, size * sizeof(int)))
        continue;
      int n = len - i - size;
      if (n > limit)
        n = limit;
      memcpy(ids + len, ids + i + size, n * sizeof(int));
      return n;
    }
  }
  return 0;
}
static int number(char *s, int max) {
  char *end;
  long n = strtol(s, &end, 10);
  if (end == s || *end || n < 0 || n > max)
    fail("argument out of range");
  return (int)n;
}
int main(int argc, char **argv) {
  if (argc != 6 || strcmp(argv[4], "--stdin"))
    fail("ember model_file resident_MiB new_tokens --stdin prompt_length < "
         "ids.txt");
  cap = number(argv[2], 130) * 1048576L;

  int count = number(argv[3], 8192), prompt = number(argv[5], 8192);
  context = prompt + count - 1;
  if (!prompt || !count || context > 8192)
    fail("invalid context");
  file = fopen(argv[1], "rb");
  char magic[8];
  if (!file || fread(magic, 1, 8, file) != 8)
    fail("missing model or header");
  q4 = !memcmp(magic, "EMBER004", 8);
  if (!q4 && memcmp(magic, "EMBER001", 8))
    fail("unknown format");
  model_size =
      8 + V * stride(D) +
      L * (2 * D * 4 + (2 * D + 2 * K + 2 * F) * stride(D) + D * stride(F)) +
      D * 4;
  if (cap > model_size)
    cap = model_size;
  if (fseek(file, 0, SEEK_END) || ftell(file) != model_size)
    fail("invalid model");
  rewind(file);
  pool = map_prefix(file, cap);
  int mapped = pool != NULL;
  if (!mapped)
    pool = malloc(cap + 1);
  kv = calloc(context * L * 6, sizeof(Block));
  if (!kv || !pool || (!mapped && fread(pool, 1, cap, file) != (size_t)cap))
    fail("allocation/load failed");
#ifdef EMBER_GPU
  if (q4 || cap < 8 + V * (D + 4))
    fail("GPU requires Q8 and at least 28 MiB resident");
  if (!gpu_start(pool + 8))
    fail("GPU initialization failed");
#endif
  char *setting = getenv("EMBER_THREADS");
  int n = setting ? number(setting, MAX_THREADS) : 1;
  if (!n)
    fail("invalid worker count");
  static int ids[8193];
  int results[DRAFT + 1];
  for (int i = 0; i < prompt; i++) {
    char line[16];
    if (!fgets(line, sizeof line, stdin) || !strchr(line, '\n'))
      fail("missing prompt token");
    line[strcspn(line, "\r\n")] = 0;
    ids[i] = number(line, V - 1);
  }
  char *draft = getenv("EMBER_DRAFT");
  int width = draft ? number(draft, DRAFT) : 0;
  char *chunk = getenv("EMBER_BATCH");
  int block = chunk ? number(chunk, BATCH) : BATCH;
  if (!block)
    fail("invalid batch size");
  if (cap == model_size)
    launch(n);
  for (int pos = 0; pos < prompt;) {
    int size = prompt - pos < block ? prompt - pos : block;
    forward(ids + pos, pos, size, pos + size == prompt, results);
    pos += size;
  }
  int len = prompt, proposed = 0, accepted = 0, ready = 1;
  while (len <= context) {
    int guesses = 0;
    if (!ready) {
      int remaining = context - len;
      guesses = propose(ids, len, width < remaining ? width : remaining);
      proposed += guesses;
      forward(ids + len - 1, len - 1, guesses + 1, guesses + 1, results);
    }
    ready = 0;
    // Reject at the first mismatch. Stale KV slots beyond len are masked
    // by causal attention and overwritten on the next forward pass.
    for (int i = 0; i <= guesses; i++) {
      int match = i < guesses && ids[len] == results[i];
      ids[len++] = results[i];
      printf("%d\n", results[i]);
      if (match)
        accepted++;
      if (results[i] == 2 || !match)
        break;
    }
    fflush(stdout);
    if (ids[len - 1] == 2)
      break;
  }
  if (width)
    fprintf(stderr, "draft_accepted=%d proposed=%d\n", accepted, proposed);
  fprintf(stderr, "resident=%ld kv=%zu tile=%zu file_reads=%.0f bytes\n", cap,
          context * L * 6 * sizeof(Block), sizeof scratch, (double)streamed);
  shutdown_workers();
  free(kv);
  if (mapped)
    unmap_prefix(pool, cap);
  else
    free(pool);
  fclose(file);
}
