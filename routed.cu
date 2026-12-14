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
  float x[4][2048], gate[max_jobs][512], out[max_jobs][2048];
  float grid[7][16384];
  uint8_t parity[128];
};
struct Weights {
  const uint8_t *row[max_jobs];
};
struct Routed {
  Buffer *dev;
  uint8_t *host, *cache;
  int pages;
  cudaStream_t stream;
  float *input, *output;
  int pending;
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
__global__ void project(Buffer *buf, int op, int kind, int grid_id,
                        Weights weights) {
  int job = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32,
      lane = threadIdx.x % 32;
  constexpr int blocks = down ? 2 : 8;
  const uint8_t *p = weights.row[job] + row * blocks * kind;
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
    else {
      float v = buf->gate[job][row];
      buf->gate[job][row] =
          v / (1.f + expf(-fminf(80.f, fmaxf(-80.f, v)))) * sum;
    }
  }
}

EXPORT void routed_free(Routed *h) {
  if (!h)
    return;
  if (h->stream) {
    cudaStreamSynchronize(h->stream);
    cudaStreamDestroy(h->stream);
  }
  cudaFreeHost(h->input);
  cudaFreeHost(h->output);
  cudaFree(h->dev);
  cudaFree(h->cache);
  cudaFreeHost(h->host);
  delete h;
}

EXPORT Routed *routed_new_v4(const float *grid, const uint8_t *parity,
                             int pages) {
  if (pages < 0 || pages > 12288 * 256)
    return nullptr;
  size_t cache_bytes = size_t(pages) * matrix_blocks;
  size_t free_bytes, total;
  if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess ||
      free_bytes < cache_bytes + sizeof(Buffer) + (192u << 20))
    return nullptr;
  Routed *h = new Routed{nullptr, nullptr, nullptr, pages};
  if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaMallocHost(&h->input, sizeof(h->dev->x)) != cudaSuccess ||
      cudaMallocHost(&h->output, sizeof(h->dev->out)) != cudaSuccess ||
      cudaMalloc(&h->dev, sizeof(Buffer)) != cudaSuccess ||
      (pages && cudaMalloc(&h->cache, cache_bytes) != cudaSuccess) ||
      cudaMallocHost(&h->host, 3 * max_jobs * max_bytes) != cudaSuccess ||
      cudaMemcpy(h->dev->grid, grid, sizeof(h->dev->grid),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(h->dev->parity, parity, 128, cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaStreamSynchronize(nullptr) != cudaSuccess) {
    routed_free(h);
    return nullptr;
  }
  return h;
}

EXPORT int routed_begin_v4(Routed *h, int count, const int *kinds,
                           const uint8_t *const *src, const float *x,
                           const int *plan) {
  if (!h || h->pending || !kinds || !src || !x || !plan || count < 1 ||
      count > 4)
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
  size_t input_bytes = count * 2048 * sizeof(float);
  memcpy(h->input, x, input_bytes);
  if (cudaMemcpyAsync(buf->x, h->input, input_bytes, cudaMemcpyHostToDevice,
                      h->stream) != cudaSuccess)
    return 0;

  // Stage new residents as one contiguous gate/up/down transfer each.
  // Streamed rows grow from the front, resident uploads from the back.
  Weights weights[3] = {};
  int misses = 0;
  size_t stride = size_t(kinds[0] + kinds[1] + kinds[2]) * matrix_blocks;
  uint8_t *tail = h->host + 3 * max_jobs * max_bytes;
  for (int j = 0; j < jobs; ++j) {
    int entry = plan[j];
    if (entry >= h->pages || entry < -h->pages - 1)
      return 0;
    if (entry == -1) {
      ++misses;
      continue;
    }
    int slot = entry >= 0 ? entry : -entry - 2;
    if (slot + kinds[0] + kinds[1] + kinds[2] > h->pages)
      return 0;
    uint8_t *base = h->cache + size_t(slot) * matrix_blocks;
    if (entry < 0)
      tail -= stride;
    size_t offset = 0;
    for (int op = 0; op < 3; ++op) {
      weights[op].row[j] = base + offset;
      size_t len = kinds[op] * matrix_blocks;
      if (entry < 0)
        memcpy(tail + offset, src[3 * j + op], len);
      offset += len;
    }
    if (entry < 0 && cudaMemcpyAsync(base, tail, stride, cudaMemcpyHostToDevice,
                                     h->stream) != cudaSuccess)
      return 0;
  }
  uint8_t *dst = h->host;
  for (int op = 0; op < 3; ++op) {
    if (misses) {
      size_t bytes = kinds[op] * matrix_blocks;
      int n = 0;
      for (int j = 0; j < jobs; ++j) {
        if (plan[j] != -1)
          continue;
        memcpy(dst + n * bytes, src[3 * j + op], bytes);
        weights[op].row[j] = buf->weights[op] + n * bytes;
        ++n;
      }
      if (cudaMemcpyAsync(buf->weights[op], dst, n * bytes,
                          cudaMemcpyHostToDevice, h->stream) != cudaSuccess)
        return 0;
      dst += n * bytes;
    }
    if (op < 2)
      project<false><<<dim3(128, jobs), 128, 0, h->stream>>>(
          buf, op, kinds[op], ids[op], weights[op]);
    else
      project<true><<<dim3(512, jobs), 128, 0, h->stream>>>(
          buf, op, kinds[op], ids[op], weights[op]);
    if (cudaGetLastError() != cudaSuccess)
      return 0;
  }
  if (cudaMemcpyAsync(h->output, buf->out, jobs * 2048 * sizeof(float),
                      cudaMemcpyDeviceToHost, h->stream) != cudaSuccess)
    return 0;
  h->pending = jobs;
  return 1;
}

EXPORT int routed_finish_v4(Routed *h, float *y, int jobs) {
  if (!h || !y || jobs < 1 || jobs != h->pending ||
      cudaStreamSynchronize(h->stream) != cudaSuccess)
    return 0;
  memcpy(y, h->output, jobs * 2048 * sizeof(float));
  h->pending = 0;
  return 1;
}
