// Packed Qwen4 dense projections. One warp owns a row for one to four tokens.
#include "iq_layout.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define EXPORT extern "C" __declspec(dllexport)
constexpr int maxcols = 8192, maxrows = 248320;
struct Dense {
  uint8_t *weights;
  size_t size;
  float x[4 * maxcols], y[4 * maxrows];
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
__global__ void project(Dense *d, size_t offset, int rows, int cols,
                        int count) {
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
      d->y[t * rows + row] = sum[t];
  }
}
struct Store {
  Dense *dev;
  uint8_t *pool;
  size_t size;
};
EXPORT void dense_free(Store *s) {
  if (s) {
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
  if (cudaMalloc(&s->dev, sizeof(Dense)) != cudaSuccess ||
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
  return cudaMemcpy(s->pool + offset, src, len, cudaMemcpyHostToDevice) ==
         cudaSuccess;
}
EXPORT int dense_run(Store *s, size_t offset, int kind, int rows, int cols,
                     int count, const float *x, float *y) {
  if (!s || offset > s->size || rows < 1 || rows > maxrows || cols < 1 ||
      cols > maxcols || count < 1 || count > 4)
    return 0;
  int block = kind == 34 ? 32 : 256;
  if (cols % block || size_t(rows) * (cols / block) * kind > s->size - offset)
    return 0;
  if (cudaMemcpy(s->dev->x, x, count * cols * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return 0;
#define LAUNCH(k)                                                              \
  case k:                                                                      \
    if (count == 1)                                                            \
      project<k, 1>                                                            \
          <<<(rows + 3) / 4, 128>>>(s->dev, offset, rows, cols, count);        \
    else                                                                       \
      project<k, 4>                                                            \
          <<<(rows + 3) / 4, 128>>>(s->dev, offset, rows, cols, count);        \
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
  return cudaGetLastError() == cudaSuccess &&
         cudaMemcpy(y, s->dev->y, count * rows * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}
