// Packed GGUF expert matvec. Codebooks and parity signs supplied by gguf-py.
// All formats here use 256 values per block, little-endian scale fields.
#include <stdint.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(EMBER_SCALAR)
#include <arm_neon.h>
#define EMBER_NEON 1
#endif
#include <string.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
#include "iq_layout.h"
static inline float scale(unsigned bits) {
  _Float16 h;
  uint16_t value = bits;
  memcpy(&h, &value, 2);
  return (float)h;
}
static inline float block_dot(int kind, const uint8_t *p, const float *x,
                              const float *grid, const uint8_t *parity) {
  unsigned bits = iq_scale_bits(kind, p);
#if defined(__AVX2__)
  __m256 acc = _mm256_setzero_ps();
#elif defined(EMBER_NEON)
  float32x4_t lower = vdupq_n_f32(0), upper = vdupq_n_f32(0);
  const uint32x4_t lo_bits = {1, 2, 4, 8}, hi_bits = {16, 32, 64, 128};
#else
  float result = 0;
#endif
  for (int j = 0; j < 32; j++) {
    IQGroup group = iq_group(kind, p, j, parity);
    unsigned idx = group.idx, idx2 = group.idx2, sign = group.sign;
    float factor = group.factor, delta = group.delta;
    int width = kind >= 98 ? 4 : 8;
    const float *a = grid + idx * width,
                *b = width == 4 ? grid + idx2 * 4 : a + 4;
#if defined(__AVX2__)
    __m256 values = _mm256_set_m128(_mm_loadu_ps(b), _mm_loadu_ps(a));
    __m256i masks =
        _mm256_sllv_epi32(_mm256_set1_epi32(sign),
                          _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    values = _mm256_add_ps(values, _mm256_set1_ps(delta));
    values = _mm256_xor_ps(values, _mm256_and_ps(_mm256_castsi256_ps(masks),
                                                 _mm256_set1_ps(-0.0f)));
    __m256 scaled = _mm256_mul_ps(values, _mm256_set1_ps(factor));
    acc = _mm256_add_ps(acc, _mm256_mul_ps(scaled, _mm256_loadu_ps(x + 8 * j)));
#elif defined(EMBER_NEON)
    float32x4_t lo = vaddq_f32(vld1q_f32(a), vdupq_n_f32(delta));
    float32x4_t hi = vaddq_f32(vld1q_f32(b), vdupq_n_f32(delta));
    uint32x4_t signs = vdupq_n_u32(sign);
    lo = vbslq_f32(vtstq_u32(signs, lo_bits), vnegq_f32(lo), lo);
    hi = vbslq_f32(vtstq_u32(signs, hi_bits), vnegq_f32(hi), hi);
    lower = vfmaq_f32(lower, vmulq_n_f32(lo, factor), vld1q_f32(x + 8 * j));
    upper = vfmaq_f32(upper, vmulq_n_f32(hi, factor), vld1q_f32(x + 8 * j + 4));
#else
    float sum = 0;
    for (int i = 0; i < 8; i++) {
      float v = (i < 4 ? a[i] : b[i - 4]) + delta;
      sum += x[j * 8 + i] * ((sign >> i) & 1 ? -v : v);
    }
    result += factor * sum;
#endif
  }
#if defined(__AVX2__)
  __m128 v =
      _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  v = _mm_hadd_ps(v, v);
  v = _mm_hadd_ps(v, v);
  float result = _mm_cvtss_f32(v);
#elif defined(EMBER_NEON)
  float result = vaddvq_f32(vaddq_f32(lower, upper));
#endif
  return scale(bits) * result;
}
EXPORT int iq_mv(int kind, int rows, int cols, const uint8_t *packed,
                 const float *x, const float *grid, const uint8_t *parity,
                 float *out) {
  if (rows < 1 || cols < 1 || cols % 256)
    return 0;
  if (kind != 50 && kind != 56 && kind != 66 && kind != 74 && kind != 82 &&
      kind != 98 && kind != 110)
    return 0;
  for (int r = 0; r < rows; r++) {
    float sum = 0;
    for (int i = 0; i < cols; i += 256, packed += kind)
      sum += block_dot(kind, packed, x + i, grid, parity);
    out[r] = sum;
  }
  return 1;
}

// Dense GGUF products. Decode one 16-value group into registers at a time.
// The format tag is the byte stride of a block (32 weights for Q8_0,
// 256 for all other formats). No persistent unpacked matrix is needed.
static inline void dense_row(int kind, int cols, const uint8_t *p,
                             const float *x, int count, float *out) {
  static const int8_t nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1,    13,   25,  38,  53,  69,  89,  113};
  int block = kind == 34 ? 32 : 256;
#ifdef __AVX2__
  __m256 acc[4][2] = {0};
#elif defined(EMBER_NEON)
  float32x4_t acc[4][4] = {0};
#else
  float acc[4][16] = {0};
#endif
  for (int b = 0; b < cols; b += block, p += kind) {
    float d = scale(u16(p + (kind == 210 ? 208 : 0)));
    for (int i = 0; i < block; i += 16) {
      int g = i / 32;
      float mul = d, sub = 0;
      const uint8_t *lo = p + (kind == 34 ? 2 + i : 0), *hi = p;
      int shift = 0, top = 0;
      if (kind == 210) { // Q6_K, four groups per high-bit plane
        mul *= (int8_t)p[192 + i / 16];
        lo = p + (i / 128) * 64 + i % 64;
        hi = p + 128 + (i / 128) * 32 + i % 32;
        shift = (g & 2) * 2;
        top = (g & 3) * 2;
        sub = 32 * mul;
      } else if (kind == 136) { // IQ4_XS
        int s = nibble(p + 4, g) | (((u16(p + 2) >> (2 * g)) & 3) << 4);
        mul *= s - 32;
        lo = p + 8 + 16 * g;
        shift = (i % 32) / 4;
      } else if (kind != 34) { // Q4_K or Q5_K
        const uint8_t *s = p + 4 + g % 4;
        int sc = g < 4 ? s[0] & 63 : (s[8] & 15) | ((s[0] >> 2) & 48);
        int m = g < 4 ? s[4] & 63 : (s[8] >> 4) | ((s[4] >> 2) & 48);
        mul *= sc;
        sub = scale(u16(p + 2)) * m;
        hi = p + 16 + i % 32;
        lo = hi + (kind == 176 ? 32 : 0) + 32 * (g / 2);
        shift = (g & 1) * 4;
        top = g;
      }
#ifdef __AVX2__
      __m128i q = _mm_loadu_si128((const __m128i *)lo);
      if (kind != 34) {
        q = _mm_and_si128(_mm_srl_epi16(q, _mm_cvtsi32_si128(shift)),
                          _mm_set1_epi8(15));
        if (kind == 136)
          q = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)nl), q);
        if (kind == 176 || kind == 210) {
          __m128i h = _mm_loadu_si128((const __m128i *)hi);
          h = _mm_srl_epi16(h, _mm_cvtsi32_si128(top));
          h = _mm_and_si128(h, _mm_set1_epi8(kind == 210 ? 3 : 1));
          q = _mm_or_si128(q, _mm_slli_epi16(h, 4));
        }
      }
      for (int j = 0; j < 2; j++) {
        __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
        v = _mm256_sub_ps(_mm256_mul_ps(v, _mm256_set1_ps(mul)),
                          _mm256_set1_ps(sub));
        for (int t = 0; t < count; t++)
          acc[t][j] = _mm256_add_ps(
              acc[t][j],
              _mm256_mul_ps(v, _mm256_loadu_ps(x + t * cols + b + i + j * 8)));
        q = _mm_srli_si128(q, 8);
      }
#elif defined(EMBER_NEON)
      uint8x16_t q = vld1q_u8(lo);
      if (kind != 34) {
        q = vandq_u8(vshlq_u8(q, vdupq_n_s8(-shift)), vdupq_n_u8(15));
        if (kind == 136)
          q = vqtbl1q_u8(vreinterpretq_u8_s8(vld1q_s8(nl)), q);
        if (kind == 176 || kind == 210) {
          uint8x16_t hiq = vshlq_u8(vld1q_u8(hi), vdupq_n_s8(-top));
          hiq = vandq_u8(hiq, vdupq_n_u8(kind == 210 ? 3 : 1));
          q = vorrq_u8(q, vshlq_n_u8(hiq, 4));
        }
      }
      int8x16_t signed_q = vreinterpretq_s8_u8(q);
      int16x8_t halves[2] = {vmovl_s8(vget_low_s8(signed_q)),
                             vmovl_high_s8(signed_q)};
      for (int j = 0; j < 4; j++) {
        int32x4_t wide = (j & 1) ? vmovl_high_s16(halves[j / 2])
                                 : vmovl_s16(vget_low_s16(halves[j / 2]));
        float32x4_t weights =
            vsubq_f32(vmulq_n_f32(vcvtq_f32_s32(wide), mul), vdupq_n_f32(sub));
        for (int t = 0; t < count; t++)
          acc[t][j] = vfmaq_f32(acc[t][j], weights,
                                vld1q_f32(x + t * cols + b + i + j * 4));
      }
#else
      for (int j = 0; j < 16; j++) {
        int q = (lo[j] >> shift) & 15;
        if (kind == 34)
          q = (int8_t)lo[j];
        if (kind == 136)
          q = nl[q];
        if (kind == 176 || kind == 210)
          q |= ((hi[j] >> top) & (kind == 210 ? 3 : 1)) << 4;
        for (int t = 0; t < count; t++)
          acc[t][j] += (q * mul - sub) * x[t * cols + b + i + j];
      }
#endif
    }
  }
  for (int t = 0; t < count; t++) {
#ifdef __AVX2__
    __m256 sum = _mm256_add_ps(acc[t][0], acc[t][1]);
    __m128 v =
        _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    v = _mm_hadd_ps(v, v);
    out[t] = _mm_cvtss_f32(_mm_hadd_ps(v, v));
#elif defined(EMBER_NEON)
    out[t] = vaddvq_f32(vaddq_f32(vaddq_f32(acc[t][0], acc[t][1]),
                                  vaddq_f32(acc[t][2], acc[t][3])));
#else
    float sum = 0;
    for (int j = 0; j < 16; j++)
      sum += acc[t][j];
    out[t] = sum;
#endif
  }
}

EXPORT int dense_mv(int kind, int rows, int cols, const uint8_t *p,
                    const float *x, float *out) {
  if (kind != 34 && kind != 136 && kind != 144 && kind != 176 && kind != 210)
    return 0;
  int block = kind == 34 ? 32 : 256;
  if (rows < 1 || cols < 1 || cols > 65536 || cols % block)
    return 0;
  for (int r = 0; r < rows; r++, p += cols / block * kind)
    dense_row(kind, cols, p, x, 1, out + r);
  return 1;
}

// Four prompt rows share every unpacked group. The caller pads the tail.
EXPORT int dense_four(int kind, int rows, int cols, const uint8_t *p,
                      const float *x, float *out) {
  if (kind != 34 && kind != 136 && kind != 144 && kind != 176 && kind != 210)
    return 0;
  int block = kind == 34 ? 32 : 256;
  if (rows < 1 || cols < 1 || cols > 65536 || cols % block)
    return 0;
  for (int r = 0; r < rows; r++, p += cols / block * kind)
    dense_row(kind, cols, p, x, 4, out + 4 * r);
  return 1;
}

// Recurrent state is [heads, key, value]. Fuse decay with the key
// projection, then fuse the rank-one update with the query projection.
EXPORT void delta128(int heads, float *restrict state, const float *q,
                     const float *k, const float *v, const float *decay,
                     const float *beta, float *restrict out) {
  for (int h = 0; h < heads; h++) {
    float residual[128] = {0};
    float *s = state + h * 128 * 128;
    float *y = out + h * 128;
    for (int i = 0; i < 128; i++) {
      float key = k[h * 128 + i];
      for (int j = 0; j < 128; j++) {
        s[128 * i + j] *= decay[h];
        residual[j] += s[128 * i + j] * key;
      }
    }
    for (int j = 0; j < 128; j++) {
      residual[j] = (v[h * 128 + j] - residual[j]) * beta[h];
      y[j] = 0;
    }
    for (int i = 0; i < 128; i++) {
      float key = k[h * 128 + i], query = q[h * 128 + i];
      for (int j = 0; j < 128; j++) {
        s[128 * i + j] += key * residual[j];
        y[j] += s[128 * i + j] * query;
      }
    }
    for (int j = 0; j < 128; j++)
      y[j] *= 0.08838834764831845f;
  }
}

// Apply all four taps in chronological order. The active history is updated
// only after all rows have consumed the original taps.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
EXPORT int conv_window(int count, float *history, const float *vectors,
                       const float *weights, float *out, float **saved) {
  if (count < 1 || count > 4)
    return 0;
  const int n = 8192;
  const float *rows[8] = {history, history + n, history + 2 * n,
                          history + 3 * n};
  for (int t = 0; t < count; ++t) {
    rows[t + 4] = vectors + t * n;
    const float **window = rows + t + 1;
    if (saved && t + 1 < count) {
      for (int i = 0; i < 4; ++i)
        memcpy(saved[t] + n * i, window[i], n * sizeof(float));
    }
    for (int j = 0; j < n; ++j) {
      float a = window[0][j] * weights[4 * j];
      a += window[1][j] * weights[4 * j + 1];
      a += window[2][j] * weights[4 * j + 2];
      out[t * n + j] = a + window[3][j] * weights[4 * j + 3];
    }
  }
  memmove(history, history + count * n, (4 - count) * n * sizeof(float));
  memcpy(history + (4 - count) * n, vectors, count * n * sizeof(float));
  return 1;
}

// Each head's 64 KiB state stays hot for the complete verification window.
// The two sets of 16 value heads share query/key heads in the same order.
EXPORT int delta_window(int count, float *state, const float *qkv,
                        const float *decay, const float *beta, float *out,
                        float **saved) {
  if (count < 1 || count > 4)
    return 0;
  for (int h = 0; h < 32; ++h) {
    float *s = state + h * 128 * 128;
    for (int t = 0; t < count; ++t) {
      int row = t * 32 + h;
      const float *q = qkv + t * 8192 + (h % 16) * 128;
      const float *v = qkv + t * 8192 + 4096 + h * 128;
      delta128(1, s, q, q + 2048, v, decay + row, beta + row, out + row * 128);
      if (saved && t + 1 < count)
        memcpy(saved[t] + h * 128 * 128, s, 128 * 128 * sizeof(float));
    }
  }
  return 1;
}
