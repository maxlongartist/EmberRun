// Four independent tokens share each loaded row. Preserve integer reductions
// and the per-group floating point addition order of the one-token kernels.
static inline void dot_four(const int8_t *x, const unsigned char *p, int n,
                            float *out) {
#if defined(__ARM_FEATURE_DOTPROD)
  int32x4_t sums[4] = {0};
  for (int i = 0; i < n; i += 16) {
    int8x16_t w = vld1q_s8((const int8_t *)p + 4 + i);
    for (int t = 0; t < 4; t++)
      sums[t] = vdotq_s32(sums[t], w, vld1q_s8(x + t * n + i));
  }
  for (int t = 0; t < 4; t++)
    out[t] = scalar(p) * vaddvq_s32(sums[t]);
#elif defined(__AVX2__) && !defined(__AVX512VNNI__)
  __m256i sums[4] = {0};
  for (int i = 0; i < n; i += 32) {
    __m256i w = _mm256_loadu_si256((const __m256i *)(p + 4 + i));
    for (int t = 0; t < 4; t++)
      sums[t] = _mm256_add_epi32(
          sums[t],
          products(_mm256_loadu_si256((const __m256i *)(x + t * n + i)), w));
  }
  for (int t = 0; t < 4; t++)
    out[t] = scalar(p) * reduce8(sums[t]);
#else
  for (int t = 0; t < 4; t++)
    out[t] = scalar(p) * dot(x + t * n, (const int8_t *)p + 4, n);
#endif
}
static inline void packed_four(const int8_t *x, const unsigned char *p, int n,
                               float *out) {
  for (int i = 0; i < n; i += 32, p += 20)
    for (int t = 0; t < 4; t++)
      out[t] += scalar(p) * group4(p + 4, x + t * n + i);
}
