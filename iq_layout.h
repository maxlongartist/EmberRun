// IQ format layout shared by the host and device kernels.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define IQ_INLINE static __device__ __forceinline__
#else
#define IQ_INLINE static inline
#endif
IQ_INLINE unsigned u16(const uint8_t *p) { return p[0] | (unsigned)p[1] << 8; }
IQ_INLINE unsigned u32(const uint8_t *p) { return u16(p) | u16(p + 2) << 16; }
IQ_INLINE unsigned nibble(const uint8_t *p, int i) {
  return (p[i / 2] >> (4 * (i % 2))) & 15;
}
IQ_INLINE unsigned iq_scale_bits(int kind, const uint8_t *p) {
  unsigned bits = u16(p);
  if (kind == 56) {
    bits = 0;
    for (int i = 0; i < 4; i++)
      bits |= (u16(p + 48 + 2 * i) >> 12) << (4 * i);
  }
  return bits;
}
typedef struct {
  unsigned idx, idx2, sign;
  float factor, delta;
} IQGroup;
IQ_INLINE IQGroup iq_group(int kind, const uint8_t *p, int j,
                           const uint8_t *parity) {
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
  IQGroup out = {idx, idx2, sign, factor, delta};
  return out;
}
#undef IQ_INLINE
