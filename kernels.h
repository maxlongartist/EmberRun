#include <stdint.h>
// All activation vectors use [-127,127] and lengths divisible by 64.
#if defined(__AVX2__)
#include <immintrin.h>
static inline int reduce8(__m256i v) {
  __m128i s =
      _mm_add_epi32(_mm256_extracti128_si256(v, 1), _mm256_castsi256_si128(v));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}
static inline __m256i products(__m256i x, __m256i w) {
  // Pair sums cannot saturate: 2 * 128 * 127 < 32768.
  return _mm256_madd_epi16(
      _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)),
      _mm256_set1_epi16(1));
}
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif
static int dot(const int8_t *a, const int8_t *b, int n) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
  // Every SmolLM2 matrix width and attention head is a multiple of 64.
  __m512i sum = _mm512_setzero_si512();
  for (int i = 0; i < n; i += 64) {
    __m512i x = _mm512_loadu_si512(a + i), w = _mm512_loadu_si512(b + i);
    __m512i signed_x = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(w),
                                            _mm512_setzero_si512(), x);
    sum = _mm512_dpbusd_epi32(sum, _mm512_abs_epi8(w), signed_x);
  }
  return _mm512_reduce_add_epi32(sum);
#elif defined(__AVX2__)
  __m256i sum = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 32)
    sum = _mm256_add_epi32(
        sum, products(_mm256_loadu_si256((const __m256i *)(a + i)),
                      _mm256_loadu_si256((const __m256i *)(b + i))));
  return reduce8(sum);
#elif defined(__ARM_FEATURE_DOTPROD)
  int32x4_t sum = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16)
    sum = vdotq_s32(sum, vld1q_s8(a + i), vld1q_s8(b + i));
  return vaddvq_s32(sum);
#else
  int sum = 0;
  for (int i = 0; i < n; i++)
    sum += a[i] * b[i];
  return sum;
#endif
}
static inline int group4(const unsigned char *p, const int8_t *x) {
#if defined(__AVX2__)
  __m128i bytes = _mm_loadu_si128((const __m128i *)p);
  __m256i halves = _mm256_set_m128i(_mm_srli_epi16(bytes, 4), bytes);
  __m256i w = _mm256_sub_epi8(_mm256_and_si256(halves, _mm256_set1_epi8(15)),
                              _mm256_set1_epi8(8));
  return reduce8(products(_mm256_loadu_si256((const __m256i *)x), w));
#elif defined(__ARM_FEATURE_DOTPROD)
  uint8x16_t bytes = vld1q_u8(p), bias = vdupq_n_u8(8);
  int8x16_t lo =
      vreinterpretq_s8_u8(vsubq_u8(vandq_u8(bytes, vdupq_n_u8(15)), bias));
  int8x16_t hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(bytes, 4), bias));
  int32x4_t acc = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x));
  return vaddvq_s32(vdotq_s32(acc, hi, vld1q_s8(x + 16)));
#else
  int acc = 0;
  for (int j = 0; j < 16; j++)
    acc += ((p[j] & 15) - 8) * x[j] + ((p[j] >> 4) - 8) * x[j + 16];
  return acc;
#endif
}
