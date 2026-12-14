// One warp per SC117 output row. Each lane reads a different Q6_K column.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

struct Head {
  uint8_t *w;
  float *x, *y;
  int rows;
};

__global__ void q6_rows(Head h) {
  int lane = threadIdx.x % 32;
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= h.rows)
    return;
  const uint8_t *p = h.w + row * 1680;
  float sum = 0;
  for (int b = 0; b < 8; b++, p += 210) {
    float d = __half2float(*reinterpret_cast<const __half *>(p + 208));
    for (int g = 0; g < 8; g++) {
      int lo = p[64 * (g / 4) + 32 * (g % 2) + lane];
      int hi = p[128 + 32 * (g / 4) + lane];
      int q = ((lo >> (4 * ((g / 2) % 2))) & 15) |
              (((hi >> (2 * (g % 4))) & 3) << 4);
      int sc = static_cast<int8_t>(p[192 + 2 * g + lane / 16]);
      sum += d * sc * (q - 32) * h.x[b * 256 + g * 32 + lane];
    }
  }
  for (int i = 16; i; i /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, i);
  if (lane == 0)
    h.y[row] = sum;
}

EXPORT void q6_close(Head *h) {
  if (!h)
    return;
  cudaFree(h->w);
  cudaFree(h->x);
  cudaFree(h->y);
  delete h;
}

EXPORT Head *q6_open(const uint8_t *src, int rows) {
  if (!src || rows < 1 || rows > 248320)
    return nullptr;
  size_t free_bytes, total;
  size_t bytes = rows * 1680;
  if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess ||
      free_bytes < bytes + rows * sizeof(float) + 8192 + (192u << 20))
    return nullptr;
  Head *h = new Head{nullptr, nullptr, nullptr, rows};
  if (cudaMalloc(&h->w, bytes) != cudaSuccess ||
      cudaMalloc(&h->x, 8192) != cudaSuccess ||
      cudaMalloc(&h->y, rows * sizeof(float)) != cudaSuccess ||
      cudaMemcpy(h->w, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    q6_close(h);
    return nullptr;
  }
  return h;
}

EXPORT int q6_run(Head *h, const float *x, float *y) {
  if (!h || cudaMemcpy(h->x, x, 8192, cudaMemcpyHostToDevice) != cudaSuccess)
    return 0;
  q6_rows<<<(h->rows + 3) / 4, 128>>>(*h);
  return cudaGetLastError() == cudaSuccess &&
         cudaMemcpy(y, h->y, h->rows * sizeof(float), cudaMemcpyDeviceToHost) ==
             cudaSuccess;
}
