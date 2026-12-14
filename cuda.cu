// One warp per vocabulary row. Each lane handles packed signed byte groups.
#include <cuda_runtime.h>
#include <stdint.h>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
static int *weights, *input, *output;
__global__ void project(const int *w, const int *x, int *y) {
  int lane = threadIdx.x % 32;
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  int v = 0;
  for (int i = lane; i < 144; i += 32)
    v = __dp4a(w[row * 145 + i + 1], x[i], v);
  for (int d = 16; d; d /= 2)
    v += __shfl_down_sync(0xffffffff, v, d);
  if (!lane)
    y[row] = v;
}
EXPORT int gpu_start(const void *data) {
  return cudaMalloc(&weights, 49152 * 580) == cudaSuccess &&
         cudaMalloc(&input, 576) == cudaSuccess &&
         cudaMalloc(&output, 49152 * 4) == cudaSuccess &&
         cudaMemcpy(weights, data, 49152 * 580, cudaMemcpyHostToDevice) ==
             cudaSuccess;
}
EXPORT int gpu_head(const int8_t *x, int *y) {
  if (cudaMemcpy(input, x, 576, cudaMemcpyHostToDevice) != cudaSuccess)
    return 0;
  project<<<49152 / 4, 128>>>(weights, input, output);
  return cudaGetLastError() == cudaSuccess &&
         cudaMemcpy(y, output, 49152 * 4, cudaMemcpyDeviceToHost) ==
             cudaSuccess;
}
