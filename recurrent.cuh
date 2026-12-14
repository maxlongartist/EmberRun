// Qwen4 recurrent layout in floats. Each slot holds both the four convolution
// taps and the delta state. Verification can retain every intermediate slot.
constexpr int taps = 4 * 8192, slot_size = taps + 32 * 128 * 128;
constexpr int rec_params = taps + 64 * 2048 + 64 + 128;
struct Window {
  float *base;
  int current, slots, save;
  __device__ float *at(int t) const {
    return base + ((current + (save ? t : 0)) % slots) * slot_size;
  }
};

__global__ void coefficients(const float *x, const float *w, float *out) {
  int row = blockIdx.x % 64, t = blockIdx.x / 64, j = threadIdx.x;
  float a = 0;
  for (int i = j; i < 2048; i += 128)
    a += w[row * 2048 + i] * x[t * 2048 + i];
  for (int k = 16; k; k /= 2)
    a += __shfl_down_sync(0xffffffff, a, k);
  __shared__ float sums[4];
  if (j % 32 == 0)
    sums[j / 32] = a;
  __syncthreads();
  if (j == 0) {
    a = sums[0] + sums[1] + sums[2] + sums[3];
    const float *dt = w + 64 * 2048;
    if (row < 32)
      a = hc_sigmoid(a);
    else {
      a += dt[row - 32];
      a = expf(dt[row] * (fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)))));
    }
    out[blockIdx.x] = a;
  }
}

__global__ void convolve(float *qkv, const float *w, Window window, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  float *p = window.at(0) + j;
  float b = p[8192], c = p[16384], d = p[24576];
  w += 4 * j;
  for (int t = 0; t < count; t++) {
    float a = b;
    b = c;
    c = d;
    d = qkv[t * 8192 + j];
    float v = a * w[0] + b * w[1] + c * w[2] + d * w[3];
    qkv[t * 8192 + j] = v * hc_sigmoid(v);
    if (window.save || t == count - 1) {
      float *dst = window.at(t) + j;
      dst[0] = a;
      dst[8192] = b;
      dst[16384] = c;
      dst[24576] = d;
    }
  }
}

template <bool gate>
__global__ void rec_norm(float *data, const float *g, const float *norm) {
  int i = threadIdx.x, row = blockIdx.x;
  int j = (gate ? row : row / 32 * 64 + row % 32) * 128 + i;
  float x = data[j];
  __shared__ float s[128];
  s[i] = x * x;
  __syncthreads();
  for (int k = 64; k; k /= 2) {
    if (i < k)
      s[i] += s[i + k];
    __syncthreads();
  }
  x /= sqrtf(s[0] * (gate ? 1.f / 128 : 1.f) + 1e-6f);
  if (gate)
    x *= norm[i] * hc_sigmoid(g[j]);
  data[j] = x;
}

// Each warp owns eight value columns. Four lanes per column keep 32 key
// rows each in registers across the whole window, with no block barriers.
__global__ void delta_update(Window window, const float *qkv,
                             const float *coeff, float *out, int count) {
  int h = blockIdx.x / 16, j = blockIdx.x % 16 * 8 + threadIdx.x % 8,
      k = threadIdx.x / 8;
  int offset = taps + h * 16384 + k * 128 + j;
  float state[32];
  const float *src = window.at(0) + offset;
#pragma unroll
  for (int i = 0; i < 32; i++)
    state[i] = src[i * 512];
  for (int t = 0; t < count; t++) {
    const float *q = qkv + t * 8192 + (h % 16) * 128 + k;
    float decay = coeff[t * 64 + 32 + h], pred = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) {
      state[i] *= decay;
      pred += state[i] * q[2048 + i * 4];
    }
    pred += __shfl_xor_sync(0xffffffff, pred, 16);
    pred += __shfl_xor_sync(0xffffffff, pred, 8);
    float residual =
        (qkv[t * 8192 + 4096 + h * 128 + j] - pred) * coeff[t * 64 + h];
    float y = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) {
      state[i] += q[2048 + i * 4] * residual;
      y += state[i] * q[i * 4];
    }
    y += __shfl_down_sync(0xffffffff, y, 16);
    y += __shfl_down_sync(0xffffffff, y, 8);
    if (!k)
      out[t * 4096 + h * 128 + j] = y * 0.08838834764831845f;
    if (window.save || t == count - 1) {
      float *dst = window.at(t) + offset;
#pragma unroll
      for (int i = 0; i < 32; i++)
        dst[i * 512] = state[i];
    }
  }
}
