// Packed Qwen4 dense projections. One warp owns a row for one to four tokens.
#include "iq_layout.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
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
__global__ void normalize_hc(Dense *d, const float *norm) {
  int t = threadIdx.x, base = blockIdx.x * 2048;
  int j = (t / 8) * 128 + t % 8;
  float sum = 0;
  for (int i = 0; i < 128; i += 8) {
    float v = d->x[base + j + i];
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
    float v = (d->x[base + i] / denom) * norm[(blockIdx.x % 4) * 2048 + i];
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

// Fixed layout: down, up, then optional attention projections.
// Output packs the mixed vector, four injection scales, then projections.
EXPORT int dense_mixer(Store *s, const Matrix *w, int n, size_t params,
                       int count, const float *h, float *out) {
  if (!s || !w || !h || !out || count < 1 || count > 4 || n < 2 || n > 5 ||
      params % 4 || params > s->size ||
      5 * 8192 * sizeof(float) > s->size - params || w[0].cols != 8192 ||
      w[0].rows != 256 || w[1].cols != 256 || w[1].rows != 8192)
    return 0;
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
  const float *norm = reinterpret_cast<const float *>(s->pool + params);
  size_t bytes = count * 8192 * sizeof(float);
  memcpy(s->input, h, bytes);
  if (cudaMemcpyAsync(d->x, s->input, bytes, cudaMemcpyHostToDevice,
                      s->stream) != cudaSuccess)
    return 0;
  normalize_hc<<<count * 4, 128, 0, s->stream>>>(d, norm);
  inject_hc<<<count * 4, 256, 0, s->stream>>>(d, norm + 8192,
                                              d->y + count * 2048);
  float *tmp = d->y + count * 2052;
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
  for (int i = 2; ok && i < n; ++i) {
    ok = launch(s, w[i], count, tmp);
    tmp += count * w[i].rows;
  }
  bytes = count * width * sizeof(float);
  ok = ok && cudaMemcpyAsync(s->output, d->y, bytes, cudaMemcpyDeviceToHost,
                             s->stream) == cudaSuccess;
  if (cudaStreamSynchronize(s->stream) != cudaSuccess || !ok)
    return 0;
  memcpy(out, s->output, bytes);
  return 1;
}
