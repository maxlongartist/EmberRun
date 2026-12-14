#include "kernels.h"
#include <stdint.h>
#include <stdio.h>
static uint32_t seed = 7;
static uint32_t sample(void) {
  seed = seed * 1664525u + 1013904223u;
  return seed >> 8;
}
int main(void) {
  int8_t a[1536], b[1536];
  unsigned char p[16];
  for (int trial = 0; trial < 10000; trial++) {
    int n = trial % 3 == 0 ? 64 : trial % 3 == 1 ? 576 : 1536;
    int expected = 0;
    for (int i = 0; i < n; i++) {
      a[i] = trial < 2 ? 127 : (int)(sample() % 255) - 127;
      b[i] = trial < 2 ? (trial ? 127 : -128) : (int)(sample() % 256) - 128;
      expected += a[i] * b[i];
    }
    if (dot(a, b, n) != expected)
      return 1;
    expected = 0;
    for (int j = 0; j < 16; j++) {
      p[j] = sample() & 255;
      expected += ((p[j] & 15) - 8) * a[j] + ((p[j] >> 4) - 8) * a[j + 16];
    }
    if (group4(p, a) != expected)
      return 2;
  }
  puts("10000 Q8 and Q4 kernel checks passed");
}
