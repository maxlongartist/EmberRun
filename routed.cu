// Bounded staging for 1-4 tokens, eight selected experts per token.
#include "iq_layout.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
constexpr int max_jobs = 32, matrix_blocks = 4096,
              max_bytes = matrix_blocks * 110;
struct Buffer {
  uint8_t weights[3][max_jobs * max_bytes];
  float x[4][2048], gate[max_jobs][512], up[max_jobs][512], out[max_jobs][2048];
  float grid[7][16384];
  uint8_t parity[128];
};
struct Routed {
  Buffer *dev;
  uint8_t *host;
};

__device__ float dot8(const uint8_t *p, int kind, const float *grid,
                      const uint8_t *parity, const float *x, int j) {
  IQGroup z = iq_group(kind, p, j, parity);
  const float *a = grid + z.idx * (kind >= 98 ? 4 : 8);
  const float *b = kind >= 98 ? grid + z.idx2 * 4 : a + 4;
  float total = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float q = (i < 4 ? a[i] : b[i - 4]) + z.delta;
    total += ((z.sign >> i) & 1 ? -q : q) * x[8 * j + i];
  }
  return total * z.factor *
         __half2float(__ushort_as_half(iq_scale_bits(kind, p)));
}

template <bool down>
__global__ void project(Buffer *buf, int op, int kind, int grid_id) {
  int job = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32,
      lane = threadIdx.x % 32;
  constexpr int blocks = down ? 2 : 8;
  const uint8_t *p =
      buf->weights[op] + (job * matrix_blocks + row * blocks) * kind;
  const float *x = down ? buf->gate[job] : buf->x[job / 8];
  float sum = 0;
  for (int i = 0; i < blocks; i++)
    sum += dot8(p + i * kind, kind, buf->grid[grid_id], buf->parity,
                x + 256 * i, lane);
  for (int n = 16; n; n /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, n);
  if (!lane) {
    if (down)
      buf->out[job][row] = sum;
    else if (op == 0)
      buf->gate[job][row] = sum;
    else
      buf->up[job][row] = sum;
  }
}

__global__ void activate(Buffer *buf) {
  int j = blockIdx.x, i = threadIdx.x;
  float v = buf->gate[j][i];
  buf->gate[j][i] =
      v / (1.f + expf(-fminf(80.f, fmaxf(-80.f, v)))) * buf->up[j][i];
}

EXPORT void routed_free(Routed *h) {
  if (!h)
    return;
  cudaFree(h->dev);
  cudaFreeHost(h->host);
  delete h;
}

EXPORT Routed *routed_new(const float *grid, const uint8_t *parity) {
  size_t free_bytes, total;
  if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess ||
      free_bytes < sizeof(Buffer) + (192u << 20))
    return nullptr;
  Routed *h = new Routed{nullptr, nullptr};
  if (cudaMalloc(&h->dev, sizeof(Buffer)) != cudaSuccess ||
      cudaMallocHost(&h->host, 3 * max_jobs * max_bytes) != cudaSuccess ||
      cudaMemcpy(h->dev->grid, grid, sizeof(h->dev->grid),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(h->dev->parity, parity, 128, cudaMemcpyHostToDevice) !=
          cudaSuccess) {
    routed_free(h);
    return nullptr;
  }
  return h;
}

EXPORT int routed_run(Routed *h, int count, const int *kinds,
                      const uint8_t *const *src, const float *x, float *y) {
  if (!h || count < 1 || count > 4)
    return 0;
  int jobs = count * 8;
  constexpr int strides[] = {50, 56, 66, 74, 82, 98, 110};
  int ids[3];
  for (int op = 0; op < 3; op++) {
    int i = 0;
    while (i < 7 && strides[i] != kinds[op])
      i++;
    if (i == 7)
      return 0;
    ids[op] = i;
  }
  Buffer *buf = h->dev;
  if (cudaMemcpy(buf->x, x, count * 2048 * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return 0;
  for (int op = 0; op < 3; op++) {
    size_t bytes = kinds[op] * matrix_blocks;
    uint8_t *dst = h->host + op * max_jobs * max_bytes;
    for (int j = 0; j < jobs; j++)
      memcpy(dst + j * bytes, src[3 * j + op], bytes);
    if (cudaMemcpy(buf->weights[op], dst, jobs * bytes,
                   cudaMemcpyHostToDevice) != cudaSuccess)
      return 0;
    if (op < 2)
      project<false><<<dim3(128, jobs), 128>>>(buf, op, kinds[op], ids[op]);
    else {
      activate<<<jobs, 512>>>(buf);
      project<true><<<dim3(512, jobs), 128>>>(buf, op, kinds[op], ids[op]);
    }
    if (cudaGetLastError() != cudaSuccess)
      return 0;
  }
  return cudaMemcpy(y, buf->out, jobs * 2048 * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}
