// Packed GGUF expert matvec. Codebooks and parity signs supplied by gguf-py.
// All formats here use 256 values per block, little-endian scale fields.
#include <stdint.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <string.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
static inline unsigned u16(const uint8_t *p) {
  return p[0] | (unsigned)p[1] << 8;
}
static inline unsigned u32(const uint8_t *p) {
  return u16(p) | u16(p + 2) << 16;
}
static inline float scale(unsigned bits) {
  _Float16 h;
  uint16_t value = bits;
  memcpy(&h, &value, 2);
  return (float)h;
}
static inline unsigned nibble(const uint8_t *p, int i) {
  return (p[i / 2] >> (4 * (i % 2))) & 15;
}
static inline float block_dot(int kind, const uint8_t *p, const float *x,
                              const float *grid, const uint8_t *parity) {
  unsigned bits = u16(p);
  if (kind == 56) {
    bits = 0;
    for (int i = 0; i < 4; i++)
      bits |= (u16(p + 48 + 2 * i) >> 12) << (4 * i);
  }
#if defined(__AVX2__)
  __m256 acc = _mm256_setzero_ps();
#else
  float result = 0;
#endif
  for (int j = 0; j < 32; j++) {
    unsigned idx = 0, idx2 = 0, sign = 0;
    float factor = 1, delta = 0;
    switch (kind) {
    case 56: {
      unsigned hi = nibble(p + 32, j);
      idx = p[j] + 256 * (hi & 7);
      delta = (hi & 8) ? -0.125f : 0.125f;
      factor = 1 + 2 * ((u16(p + 48 + 2 * (j / 8)) >> (3 * ((j / 2) % 4))) & 7);
      break;
    }
    case 66:
    case 98: {
      const uint8_t *q = p + 2 + 8 * (j / 4);
      unsigned mask = u32(kind == 66 ? q + 4 : p + 66 + 4 * (j / 4));
      sign = parity[(mask >> (7 * (j % 4))) & 127];
      factor = (0.5f + (mask >> 28)) * (kind == 66 ? 0.25f : 0.5f);
      if (kind == 66)
        idx = q[j % 4];
      else {
        idx = p[2 + 2 * j];
        idx2 = p[3 + 2 * j];
      }
      break;
    }
    case 74: {
      unsigned code = u16(p + 2 + 2 * j);
      idx = code & 511;
      sign = parity[code >> 9];
      factor = (0.5f + nibble(p + 66, j / 2)) * 0.25f;
      break;
    }
    case 82:
      idx = p[2 + j] + 256 * ((p[66 + j / 4] >> (2 * (j % 4))) & 3);
      sign = p[34 + j];
      factor = (0.5f + nibble(p + 74, j / 2)) * 0.25f;
      break;
    case 110: {
      unsigned hi = (p[66 + j / 4] >> (2 * (j % 4))) & 3;
      idx = p[2 + 2 * j] + 256 * (hi & 1);
      idx2 = p[3 + 2 * j] + 128 * (hi & 2);
      sign = p[74 + j];
      factor = 1 + 2 * nibble(p + 106, j / 4);
      break;
    }
    }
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
#endif
  return scale(bits) * result;
}
EXPORT int iq_mv(int kind, int rows, int cols, const uint8_t *packed,
                 const float *x, const float *grid, const uint8_t *parity,
                 float *out) {
  if (rows < 1 || cols < 1 || cols % 256)
    return 0;
  if (kind != 56 && kind != 66 && kind != 74 && kind != 82 && kind != 98 &&
      kind != 110)
    return 0;
  for (int r = 0; r < rows; r++) {
    float sum = 0;
    for (int i = 0; i < cols; i += 256, packed += kind)
      sum += block_dot(kind, packed, x + i, grid, parity);
    out[r] = sum;
  }
  return 1;
}
