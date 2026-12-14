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
    case 50: {
      unsigned code = u16(p + 34 + 2 * (j / 4));
      idx = p[2 + j] + 256 * ((code >> (3 * (j % 4))) & 7);
      factor = 1 + 2 * ((code >> 12) & 7);
      delta = (code & 32768) ? -0.125f : 0.125f;
      break;
    }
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
static inline float dense_row(int kind, int cols, const uint8_t *p,
                              const float *x) {
  static const int8_t nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1,    13,   25,  38,  53,  69,  89,  113};
  int block = kind == 34 ? 32 : 256;
#ifdef __AVX2__
  __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
#else
  float acc[16] = {0};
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
        acc[j] = _mm256_add_ps(
            acc[j], _mm256_mul_ps(v, _mm256_loadu_ps(x + b + i + j * 8)));
        q = _mm_srli_si128(q, 8);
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
        acc[j] += (q * mul - sub) * x[b + i + j];
      }
#endif
    }
  }
#ifdef __AVX2__
  __m256 sum = _mm256_add_ps(acc[0], acc[1]);
  __m128 v =
      _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
  v = _mm_hadd_ps(v, v);
  return _mm_cvtss_f32(_mm_hadd_ps(v, v));
#else
  float sum = 0;
  for (int j = 0; j < 16; j++)
    sum += acc[j];
  return sum;
#endif
}

EXPORT int dense_mv(int kind, int rows, int cols, const uint8_t *p,
                    const float *x, float *out) {
  if (kind != 34 && kind != 136 && kind != 144 && kind != 176 && kind != 210)
    return 0;
  int block = kind == 34 ? 32 : 256;
  if (rows < 1 || cols < 1 || cols > 65536 || cols % block)
    return 0;
  for (int r = 0; r < rows; r++, p += cols / block * kind)
    out[r] = dense_row(kind, cols, p, x);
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
