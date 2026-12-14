// Packed Qwen4 dense projections. One warp owns a row for one to four tokens.
#include "iq_layout.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#define EXPORT extern "C" __declspec(dllexport)
constexpr int maxcols = 8192, maxrows = 248320;
struct Dense {
  uint8_t *weights;
  size_t size;
  float z[4 * maxcols], x[4 * maxcols], y[4 * maxrows];
};
__device__ __constant__ int8_t nonlinear[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ float halfscale(const uint8_t *p) {
  return __half2float(__ushort_as_half(u16(p)));
}
template <int kind> __device__ float unpack(const uint8_t *p, int i) {
  int g = i / 32, lane = i % 32;
  if (kind == 512)
    return __uint_as_float(unsigned(u16(p + 2 * i)) << 16);
  if (kind == 34)
    return halfscale(p) * (int8_t)p[2 + i];
  if (kind == 210) {
    int lo = (p[i / 128 * 64 + i % 64] >> (g & 2) * 2) & 15;
    int hi = (p[128 + i / 128 * 32 + lane] >> (g % 4) * 2) & 3;
    return halfscale(p + 208) * (int8_t)p[192 + i / 16] * (lo + 16 * hi - 32);
  }
  if (kind == 136) {
    int s = nibble(p + 4, g) | (((u16(p + 2) >> (2 * g)) & 3) << 4);
    int q = (p[8 + g * 16 + lane % 16] >> (lane / 16 * 4)) & 15;
    return halfscale(p) * (s - 32) * nonlinear[q];
  }
  const uint8_t *s = p + 4 + g % 4;
  int sc = g < 4 ? s[0] & 63 : (s[8] & 15) | ((s[0] >> 2) & 48);
  int m = g < 4 ? s[4] & 63 : (s[8] >> 4) | ((s[4] >> 2) & 48);
  int q =
      (p[(kind == 176 ? 48 : 16) + lane + 32 * (g / 2)] >> (4 * (g % 2))) & 15;
  if (kind == 176)
    q |= ((p[16 + lane] >> g) & 1) << 4;
  return halfscale(p) * sc * q - halfscale(p + 2) * m;
}
template <int kind, int batch>
__global__ void project(Dense *d, size_t offset, int rows, int cols, int count,
                        float *out) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows)
    return;
  constexpr int block = kind == 34 ? 32 : 256;
  const uint8_t *p = d->weights + offset + size_t(row) * (cols / block) * kind;
  float sum[batch] = {};
  for (int b = 0; b < cols; b += block, p += kind) {
#pragma unroll
    for (int i = lane; i < block; i += 32) {
      float w = unpack<kind>(p, i);
#pragma unroll
      for (int t = 0; t < batch; t++)
        if (t < count)
          sum[t] += w * d->x[t * cols + b + i];
    }
  }
  for (int t = 0; t < count; t++) {
    for (int k = 16; k; k /= 2)
      sum[t] += __shfl_down_sync(0xffffffff, sum[t], k);
    if (!lane)
      out[t * rows + row] = sum[t];
  }
}
struct Store {
  Dense *dev;
  uint8_t *pool;
  size_t size;
  cudaStream_t stream;
  float *input, *output;
};
EXPORT void dense_free(Store *s) {
  if (s) {
    if (s->stream) {
      cudaStreamSynchronize(s->stream);
      cudaStreamDestroy(s->stream);
    }
    cudaFreeHost(s->input);
    cudaFreeHost(s->output);
    cudaFree(s->pool);
    cudaFree(s->dev);
    delete s;
  }
}
EXPORT Store *dense_new(size_t bytes) {
  size_t available, total;
  if (!bytes || bytes > (size_t(4096) << 20) ||
      cudaMemGetInfo(&available, &total) != cudaSuccess ||
      available < bytes + sizeof(Dense) + (192u << 20))
    return nullptr;
  Store *s = new Store{nullptr, nullptr, bytes};
  if (cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaMallocHost(&s->input, sizeof(s->dev->x)) != cudaSuccess ||
      cudaMallocHost(&s->output, sizeof(s->dev->y)) != cudaSuccess ||
      cudaMalloc(&s->dev, sizeof(Dense)) != cudaSuccess ||
      cudaMalloc(&s->pool, bytes) != cudaSuccess ||
      cudaMemcpy(&s->dev->weights, &s->pool, sizeof(s->pool),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    dense_free(s);
    return nullptr;
  }
  return s;
}
EXPORT int dense_upload(Store *s, size_t offset, size_t len, const void *src) {
  if (!s || offset > s->size || len > s->size - offset)
    return 0;
  return cudaMemcpyAsync(s->pool + offset, src, len, cudaMemcpyHostToDevice,
                         s->stream) == cudaSuccess &&
         cudaStreamSynchronize(s->stream) == cudaSuccess;
}
// The store has one owner. Enqueue a whole projection group before waiting.
struct Matrix {
  size_t offset;
  int kind, rows, cols;
};
static bool valid(Store *s, Matrix w) {
  int block = w.kind == 34 ? 32 : 256;
  return w.offset <= s->size && w.rows > 0 && w.rows <= maxrows && w.cols > 0 &&
         w.cols <= maxcols && w.cols % block == 0 &&
         size_t(w.rows) * (w.cols / block) * w.kind <= s->size - w.offset;
}
static bool launch(Store *s, Matrix w, int count, float *out) {
  size_t offset = w.offset;
  int kind = w.kind, rows = w.rows, cols = w.cols;
#define LAUNCH(k)                                                              \
  case k:                                                                      \
    if (count == 1)                                                            \
      project<k, 1><<<(rows + 3) / 4, 128, 0, s->stream>>>(                    \
          s->dev, offset, rows, cols, count, out);                             \
    else                                                                       \
      project<k, 4><<<(rows + 3) / 4, 128, 0, s->stream>>>(                    \
          s->dev, offset, rows, cols, count, out);                             \
    break
  switch (kind) {
    LAUNCH(34);
    LAUNCH(136);
    LAUNCH(144);
    LAUNCH(176);
    LAUNCH(210);
    LAUNCH(512);
  default:
    return 0;
  }
#undef LAUNCH
  return cudaGetLastError() == cudaSuccess;
}

__global__ void hidden(Dense *d, int n, bool gated) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float x = d->y[i] * (gated ? 1.f : 0.25f);
    float act = x * (1.f / (1.f + expf(-fminf(80.f, fmaxf(-80.f, x)))));
    d->x[i] = gated ? act * d->y[n + i] : act;
  }
}

// mode 0: parallel projections, 1: HC down -> SiLU -> up,
// 2: shared gate and up -> SwiGLU -> down.
EXPORT int dense_group(Store *s, const Matrix *w, int n, int mode, int count,
                       const float *x, float *y) {
  if (!s || !w || !x || !y || n < 1 || n > 3 || count < 1 || count > 4 ||
      mode < 0 || mode > 2 || (mode && n != mode + 1))
    return 0;
  int first = mode ? n - 1 : n, rows = 0;
  for (int i = 0; i < n; ++i) {
    if (!valid(s, w[i]))
      return 0;
    if (i < first) {
      if (w[i].cols != w[0].cols || (mode && w[i].rows != w[0].rows))
        return 0;
      rows += w[i].rows;
    } else if (w[i].cols != w[0].rows)
      return 0;
  }
  if (rows > maxrows)
    return 0;
  size_t bytes = count * w[0].cols * sizeof(float);
  memcpy(s->input, x, bytes);
  bool ok = cudaMemcpyAsync(s->dev->x, s->input, bytes, cudaMemcpyHostToDevice,
                            s->stream) == cudaSuccess;
  int pos = 0;
  for (int i = 0; ok && i < first; ++i) {
    ok = launch(s, w[i], count, s->dev->y + pos);
    pos += count * w[i].rows;
  }
  if (ok && mode) {
    int len = count * w[0].rows;
    hidden<<<(len + 255) / 256, 256, 0, s->stream>>>(s->dev, len, mode == 2);
    ok = cudaGetLastError() == cudaSuccess &&
         launch(s, w[first], count, s->dev->y);
    rows = w[first].rows;
  }
  bytes = count * rows * sizeof(float);
  ok = ok && cudaMemcpyAsync(s->output, s->dev->y, bytes,
                             cudaMemcpyDeviceToHost, s->stream) == cudaSuccess;
  if (cudaStreamSynchronize(s->stream) != cudaSuccess || !ok)
    return 0;
  memcpy(y, s->output, bytes);
  return 1;
}

// Reduce 16 groups of 128 elements using eight independent accumulators
// per group, then combine adjacent pairs, matching the host RMS layout.
__global__ void normalize_hc(Dense *d, const float *norm, const float *input) {
  int t = threadIdx.x, base = blockIdx.x * 2048;
  int j = (t / 8) * 128 + t % 8;
  float sum = 0;
  for (int i = 0; i < 128; i += 8) {
    float v = input[base + j + i];
    sum = __fadd_rn(sum, __fmul_rn(v, v));
  }
  for (int step = 1; step <= 16; step *= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, step);
  __shared__ float warp[4];
  if (!(t % 32))
    warp[t / 32] = sum;
  __syncthreads();
  float denom =
      sqrtf((warp[0] + warp[1] + (warp[2] + warp[3])) * (1.f / 2048.f) + 1e-6f);
  for (int i = t; i < 2048; i += 128) {
    float v = (input[base + i] / denom) * norm[(blockIdx.x % 4) * 2048 + i];
    d->x[base + i] = v;
    d->z[base + i] = v;
  }
}

__device__ float hc_sigmoid(float x) {
  return 1.f / (1.f + expf(-fminf(80.f, fmaxf(-80.f, x))));
}

__global__ void inject_hc(Dense *d, const float *inject, float *out) {
  int tid = threadIdx.x;
  const float *w = inject + (blockIdx.x % 4) * 8192;
  const float *x = d->z + (blockIdx.x / 4) * 8192;
  float v = 0;
  for (int i = tid; i < 8192; i += 256)
    v += w[i] * x[i];
  for (int k = 16; k; k /= 2)
    v += __shfl_down_sync(0xffffffff, v, k);
  __shared__ float sums[8];
  if (!(tid % 32))
    sums[tid / 32] = v;
  __syncthreads();
  if (tid < 32) {
    v = tid < 8 ? sums[tid] : 0.f;
    for (int k = 4; k; k /= 2)
      v += __shfl_down_sync(0xffffffff, v, k);
    if (!tid)
      out[blockIdx.x] = 2.f * hc_sigmoid(v * 0.25f);
  }
}

__global__ void read_hc(Dense *d, const float *logits) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int base = (i / 2048) * 8192 + i % 2048;
  float v = 0;
  for (int c = 0; c < 4; ++c) {
    int j = base + c * 2048;
    v = __fadd_rn(v, __fmul_rn(hc_sigmoid(logits[j]), d->z[j]));
  }
  d->x[i] = d->y[i] = v * 0.25f;
}

// Query heads are interleaved with their gates. Eight queries share a KV head.
// Cache rows contain K0, K1, V0, V1 at the absolute position.
__global__ void attention_inputs(float *qkv, float *cache, const float *params,
                                 int count, int start) {
  int t = blockIdx.x / 18, h = blockIdx.x % 18, i = threadIdx.x;
  bool key = h >= 16;
  float *q = key ? qkv + count * 8192 + t * 512 + (h - 16) * 256
                 : qkv + t * 8192 + h * 512;
  __shared__ float a[256];
  float x = q[i];
  a[i] = x * x;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (i < step)
      a[i] += a[i + step];
    __syncthreads();
  }
  float denom = sqrtf(a[0] / 256.f + 1e-6f);
  __syncthreads();
  a[i] = (x / denom) * params[(key ? 256 : 0) + i];
  __syncthreads();
  float r = a[i];
  if (i < 64) {
    int j = i % 32;
    float angle = (start + t) * powf(10000000.f, -j / 32.f);
    float s, c;
    sincosf(angle, &s, &c);
    r = i < 32 ? r * c - a[i + 32] * s : r * c + a[i - 32] * s;
  }
  if (key) {
    int col = (h - 16) * 256 + i;
    float *row = cache + (start + t) * 1024;
    row[col] = r;
    row[512 + col] = qkv[count * (8192 + 512) + t * 512 + col];
  } else
    q[i] = r;
}

__global__ void attention_scores(const float *qkv, const float *cache,
                                 float *scores, int start) {
  int row = blockIdx.y, t = row / 16, h = row % 16;
  int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (i > start + t)
    return;
  const float *q = qkv + row * 512;
  const float *k = cache + i * 1024 + (h / 8) * 256;
  float dot = 0;
  for (int j = lane; j < 256; j += 32)
    dot += q[j] * k[j];
  for (int j = 16; j; j /= 2)
    dot += __shfl_down_sync(0xffffffff, dot, j);
  if (!lane)
    scores[row * 2048 + i] = dot / 16.f;
}

__global__ void attention_values(Dense *d, const float *qkv, const float *cache,
                                 const float *scores, int start) {
  int row = blockIdx.x, tid = threadIdx.x, len = start + row / 16 + 1;
  const float *src = scores + row * 2048;
  __shared__ float prob[2048], reduce[256];
  float mx = -CUDART_INF_F;
  for (int j = tid; j < len; j += 256)
    mx = fmaxf(mx, src[j]);
  reduce[tid] = mx;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (tid < step)
      reduce[tid] = fmaxf(reduce[tid], reduce[tid + step]);
    __syncthreads();
  }
  mx = reduce[0];
  float sum = 0;
  for (int j = tid; j < len; j += 256) {
    prob[j] = expf(src[j] - mx);
    sum += prob[j];
  }
  __syncthreads();
  reduce[tid] = sum;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (tid < step)
      reduce[tid] += reduce[tid + step];
    __syncthreads();
  }
  const float *v = cache + 512 + (row % 16 / 8) * 256 + tid;
  float y = 0;
  for (int j = 0; j < len; ++j)
    y += prob[j] * v[j * 1024];
  d->x[row * 256 + tid] =
      (y / reduce[0]) * hc_sigmoid(qkv[row * 512 + 256 + tid]);
}

EXPORT int dense_download(Store *s, size_t offset, size_t len, float *dst) {
  if (!s || !dst || offset > s->size || len > s->size - offset)
    return 0;
  return cudaMemcpyAsync(dst, s->pool + offset, len, cudaMemcpyDeviceToHost,
                         s->stream) == cudaSuccess &&
         cudaStreamSynchronize(s->stream) == cudaSuccess;
}

#include "recurrent.cuh"

static bool run_hc(Store *s, const Matrix *w, int count, size_t params,
                   const float *input, float *tmp) {
  Dense *d = s->dev;
  const float *norm = reinterpret_cast<const float *>(s->pool + params);
  normalize_hc<<<count * 4, 128, 0, s->stream>>>(d, norm, input);
  inject_hc<<<count * 4, 256, 0, s->stream>>>(d, norm + 8192,
                                              d->y + count * 2048);

  // hidden consumes only the first 256 floats per row, before read_hc
  // overwrites that space with the final mixed vectors.
  bool ok = cudaGetLastError() == cudaSuccess && launch(s, w[0], count, d->y);
  if (ok) {
    hidden<<<count, 256, 0, s->stream>>>(d, count * 256, false);
    ok = cudaGetLastError() == cudaSuccess && launch(s, w[1], count, tmp);
  }
  if (ok) {
    read_hc<<<count * 8, 256, 0, s->stream>>>(d, tmp);
    ok = cudaGetLastError() == cudaSuccess;
  }
  return ok;
}

__global__ void apply_residual(float *h, const float *inject,
                               const float *projected) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int j = (i / 8192) * 2048 + i % 2048;
  // Match the two separate FP32 operations in the host residual update.
  h[i] = __fadd_rn(h[i], __fmul_rn(inject[i / 2048], projected[j]));
}

// The FFN mixer leaves its routing input in x. One warp computes each
// expert score, sharing each weight load across the verification window.
template <int batch>
__global__ void router_scores(const float *x, const float *weights,
                              float *scores, int count) {
  int id = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float sum[batch] = {};
  for (int col = lane; col < 2048; col += 32) {
    float w = weights[id * 2048 + col];
#pragma unroll
    for (int t = 0; t < batch; t++)
      if (t < count)
        sum[t] += w * x[t * 2048 + col];
  }
#pragma unroll
  for (int t = 0; t < batch; t++)
    if (t < count) {
      for (int step = 16; step; step /= 2)
        sum[t] += __shfl_down_sync(0xffffffff, sum[t], step);
      if (!lane)
        scores[t * 256 + id] = sum[t];
    }
}

// Keep the lowest expert ID on ties, as in stable descending argsort.
// Return the gap at the selection boundary to flag close calls for host review.
__global__ void router_select(const float *scores, float *out) {
  int t = blockIdx.x, lane = threadIdx.x;
  float values[8];
#pragma unroll
  for (int i = 0; i < 8; i++)
    values[i] = scores[t * 256 + lane + 32 * i];
  out += 17 * t;
  bool finite = true;
#pragma unroll
  for (int i = 0; i < 8; i++)
    finite = finite && isfinite(values[i]);
  if (!__all_sync(0xffffffff, finite)) {
    if (!lane)
      out[16] = -1.f;
    return;
  }
  float best[9];
  for (int k = 0; k < 9; k++) {
    float v = -CUDART_INF_F;
    int id = 256;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      if (values[i] > v) {
        v = values[i];
        id = lane + i * 32;
      }
    }
    for (int step = 16; step; step /= 2) {
      float alt = __shfl_xor_sync(0xffffffff, v, step);
      int other = __shfl_xor_sync(0xffffffff, id, step);
      if (alt > v || (alt == v && other < id)) {
        v = alt;
        id = other;
      }
    }
    best[k] = v;
    if (!lane && k < 8)
      out[k] = float(id);
#pragma unroll
    for (int i = 0; i < 8; i++)
      if (lane + i * 32 == id)
        values[i] = -CUDART_INF_F;
  }
  if (!lane) {
    out[16] = best[7] - best[8];
    float maximum = best[0], sum = 0;
    for (int i = 0; i < 8; i++) {
      best[i] = expf(best[i] - maximum);
      sum += best[i];
    }
    for (int i = 0; i < 8; i++)
      out[8 + i] = best[i] / sum;
  }
}

// Fixed layout: down, up, then optional attention projections.
// Output packs the mixed vector, four injection scales, then projections.
EXPORT int dense_mixer_v5(Store *s, const Matrix *w, int n, size_t params,
                          int count, const float *h, float *out, size_t attn,
                          int start, int slots, int current, int save,
                          const Matrix *ffn, size_t fparams, size_t router) {
  if (!s || !w || !h || !out || count < 1 || count > 4 || n < 2 || n > 6 ||
      params % 4 || params > s->size ||
      5 * 8192 * sizeof(float) > s->size - params || w[0].cols != 8192 ||
      w[0].rows != 256 || w[1].cols != 256 || w[1].rows != 8192)
    return 0;
  if (router && (!ffn || router % 4 || router > s->size ||
                 256 * 2048 * sizeof(float) > s->size - router))
    return 0;
  bool full = n == 6;
  if (ffn && ((!full && !slots) || fparams % 4 || fparams > s->size ||
              5 * 8192 * sizeof(float) > s->size - fparams ||
              !valid(s, ffn[0]) || !valid(s, ffn[1]) || ffn[0].cols != 8192 ||
              ffn[0].rows != 256 || ffn[1].cols != 256 || ffn[1].rows != 8192))
    return 0;
  if (full &&
      (start < 0 || start > 2048 - count || attn % 4 || attn > s->size ||
       (512 + 2048 * 1024) * sizeof(float) > s->size - attn ||
       w[2].rows != 8192 || w[3].rows != 512 || w[4].rows != 512 ||
       w[5].cols != 4096 || w[5].rows != 2048 || !valid(s, w[5])))
    return 0;
  if (slots &&
      (slots < 1 || slots > 4 || current < 0 || current >= slots ||
       (save && count > slots) || start < 0 || n != 5 || attn % 4 ||
       attn > s->size ||
       (rec_params + slots * slot_size) * sizeof(float) > s->size - attn ||
       w[2].rows != 8192 || w[3].rows != 4096 || w[4].rows != 2048 ||
       w[4].cols != 4096 || !valid(s, w[4])))
    return 0;
  if (full || slots)
    --n;
  int width = 2052;
  for (int i = 0; i < n; ++i) {
    if (!valid(s, w[i]))
      return 0;
    if (i >= 2) {
      if (w[i].cols != 2048 || w[i].rows > 8192)
        return 0;
      width += w[i].rows;
    }
  }
  Dense *d = s->dev;
  // In paired mode keep raw residuals between the return header and
  // projection scratch. The second HC rewrites only the header and scratch.
  float *input = ffn ? d->y + count * 2052 : d->x;
  float *qkv = d->y + count * (ffn ? 10244 : 2052);
  size_t bytes = count * 8192 * sizeof(float);
  memcpy(s->input, h, bytes);
  if (cudaMemcpyAsync(input, s->input, bytes, cudaMemcpyHostToDevice,
                      s->stream) != cudaSuccess)
    return 0;
  bool ok = run_hc(s, w, count, params, input, qkv);
  float *tmp = qkv;
  for (int i = 2; ok && i < n; ++i) {
    ok = launch(s, w[i], count, tmp);
    tmp += count * w[i].rows;
  }
  if (ok && slots) {
    float *p = reinterpret_cast<float *>(s->pool + attn);
    Window window{p + rec_params, current, slots, save};
    if (!start &&
        cudaMemsetAsync(window.base + current * slot_size, 0,
                        slot_size * sizeof(float), s->stream) != cudaSuccess)
      return 0;
    coefficients<<<64 * count, 128, 0, s->stream>>>(d->x, p + taps, tmp);
    convolve<<<32, 256, 0, s->stream>>>(qkv, p, window, count);
    rec_norm<false><<<32 * count, 128, 0, s->stream>>>(qkv, nullptr, nullptr);
    delta_update<<<512, 32, 0, s->stream>>>(window, qkv, tmp, d->x, count);
    rec_norm<true><<<32 * count, 128, 0, s->stream>>>(d->x, qkv + count * 8192,
                                                      p + rec_params - 128);
    ok = cudaGetLastError() == cudaSuccess && launch(s, w[4], count, qkv);
    width = 4100;
  }
  if (ok && full) {
    float *params_attn = reinterpret_cast<float *>(s->pool + attn);
    float *cache = params_attn + 512;
    float *scores = tmp;
    attention_inputs<<<18 * count, 256, 0, s->stream>>>(qkv, cache, params_attn,
                                                        count, start);
    attention_scores<<<dim3((start + count + 7) / 8, count * 16), 256, 0,
                       s->stream>>>(qkv, cache, scores, start);
    attention_values<<<count * 16, 256, 0, s->stream>>>(d, qkv, cache, scores,
                                                        start);
    ok = cudaGetLastError() == cudaSuccess && launch(s, w[5], count, qkv);
    width = 2052 + 2048;
  }
  if (ok && ffn) {
    apply_residual<<<count * 32, 256, 0, s->stream>>>(input,
                                                      d->y + count * 2048, qkv);
    ok = cudaGetLastError() == cudaSuccess &&
         run_hc(s, ffn, count, fparams, input, qkv);
    width = 2052 + 8192;
    if (ok && router) {
      const float *weights = reinterpret_cast<const float *>(s->pool + router);
      float *scores = qkv + count * 17;
      if (count == 1)
        router_scores<1>
            <<<64, 128, 0, s->stream>>>(d->x, weights, scores, count);
      else
        router_scores<4>
            <<<64, 128, 0, s->stream>>>(d->x, weights, scores, count);
      router_select<<<count, 32, 0, s->stream>>>(scores, qkv);
      width += 17;
      ok = cudaGetLastError() == cudaSuccess;
    }
  }
  bytes = count * width * sizeof(float);
  ok = ok && cudaMemcpyAsync(s->output, d->y, bytes, cudaMemcpyDeviceToHost,
                             s->stream) == cudaSuccess;
  if (cudaStreamSynchronize(s->stream) != cudaSuccess || !ok)
    return 0;
  memcpy(out, s->output, bytes);
  return 1;
}
