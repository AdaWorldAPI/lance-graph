// E1-E3 on real AMX-BF16 / AVX-512. Build: gcc -O3 -march=native native.c -o native
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
static uint16_t lift(int p, int m) { if (!m) return (uint16_t)((1 - p) << 15); int k = 31 - __builtin_clz(m); return (uint16_t)(((1 - p) << 15) | ((127 + k) << 7) | ((m << (7 - k)) & 127)); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
typedef struct __attribute__((packed)) { uint8_t pal, row, r[14]; uint16_t colsb[16]; uint8_t rows[16]; } cfg;
static uint64_t rs = 88172645463325252ull; static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
// one 16x16 float tile = A(16 x 32 bf16) * B(32 x 16 bf16, pair-packed)
static void tdp(const uint16_t *A, const uint16_t *B, float *C) { _tile_zero(0); _tile_loadd(1, A, 64); _tile_loadd(2, B, 64); _tile_dpbf16ps(0, 1, 2); _tile_stored(0, C, 64); }

int main(void) {
  if (syscall(SYS_arch_prctl, 0x1023, 18)) { puts("no AMX permission"); return 1; }
  cfg c; memset(&c, 0, sizeof c); c.pal = 1; for (int i = 0; i < 3; i++) { c.colsb[i] = 64; c.rows[i] = 16; } _tile_loadconfig(&c);
  static uint16_t A[16 * 32] __attribute__((aligned(64))), B[16 * 32] __attribute__((aligned(64))); static float C[256] __attribute__((aligned(64)));
  // E1: every code alone in a slot (rest +0), and random mixtures, coefficient: small exact integers
  long bad = 0, cases = 0;
  for (int code = 0; code < 2048 + 512; code++) {
    int p, val; uint16_t w; if (code < 2048) { p = code & 1; int m = 128 + ((code >> 1) & 127), k = code >> 8; w = (uint16_t)(((1 - p) << 15) | ((134 + k) << 7) | (m & 127)); val = (2 * p - 1) * m * (1 << k); }
    else { p = code & 1; int m = (code - 2048) >> 1; w = lift(p, m); val = (2 * p - 1) * m; }
    memset(A, 0, sizeof A); memset(B, 0, sizeof B); for (int r = 0; r < 16; r++) A[r * 32 + (code % 32)] = w; for (int j = 0; j < 16; j++) B[(code % 32) / 2 * 32 + 2 * j + (code & 1 ? (code % 32) % 2 : (code % 32) % 2)] = lift(1, j + 1);
    tdp(A, B, C); for (int j = 0; j < 16; j++) { cases++; bad += C[j] != (float)(val * (j + 1)); }
  }
  printf("E1 single codes: %ld products, %ld wrong\n", cases, bad); bad = cases = 0;
  for (int it = 0; it < 20000; it++) { static int va[16][32], vb[32][16];
    for (int r = 0; r < 16; r++) for (int i = 0; i < 32; i++) { int p = rnd() & 1, m = 128 + (rnd() & 127), k = rnd() & 7; A[r * 32 + i] = (uint16_t)(((1 - p) << 15) | ((134 + k) << 7) | (m & 127)); va[r][i] = (2 * p - 1) * m * (1 << k); }
    for (int i = 0; i < 32; i++) for (int j = 0; j < 16; j++) { int m = rnd() % 16; B[i / 2 * 32 + 2 * j + i % 2] = lift(1, m); vb[i][j] = m; }
    tdp(A, B, C); for (int r = 0; r < 16; r++) for (int j = 0; j < 16; j++) { int s = 0; for (int i = 0; i < 32; i++) s += va[r][i] * vb[i][j]; cases++; bad += C[r * 16 + j] != (float)s; } }
  printf("E1 mixtures of 32 (|sum| < 2^24): %ld sums, %ld wrong\n", cases, bad);
  // E2: kinks
  bad = 0; for (int it = 0; it < 2000; it++) { uint32_t n[257] = {0}; static uint8_t x[600]; int N = 1 + rnd() % 600; int mode = it % 3; for (int i = 0; i < N; i++) { x[i] = mode == 0 ? rnd() : mode == 1 ? 100 + rnd() % 9 : (rnd() % 2) * 255; n[x[i]]++; }
    int64_t t1 = 0, t2 = 0, T2[258] = {0}; for (int v = 255; v >= 1; v--) { t1 += n[v]; t2 += t1; T2[v] = t2; int64_t q0 = 0, q1 = 0; for (int i = 0; i < N; i++) if (x[i] >= v) { q0++; q1 += x[i] - v + 1; } bad += q0 != t1 || q1 != t2; }
    int32_t f[256]; int64_t want = 0; for (int v = 0; v < 256; v++) f[v] = (int32_t)(rnd() % 200001) - 100000; for (int i = 0; i < N; i++) want += f[x[i]];
    int64_t got = (int64_t)N * f[0] + (int64_t)(f[1] - f[0]) * T2[1]; for (int b = 2; b < 256; b++) got += (int64_t)(f[b] - 2 * f[b - 1] + f[b - 2]) * T2[b]; bad += got != want; }
  printf("E2 thresholds and arbitrary functions, 2000 populations: %ld wrong\n", bad);
  // E3: counters + walk (all 255 thresholds) against direct vector ReLU sums for K thresholds
  static uint8_t X[1 << 20] __attribute__((aligned(64))); for (size_t i = 0; i < sizeof X; i++) X[i] = rnd(); volatile uint64_t sink = 0;
  printf("E3 ns, best of 200: N | counters+walk (all thresholds) | direct per threshold | thresholds where counters start to win\n");
  for (size_t N = 64; N <= (1 << 18); N *= 8) { double bh = 1e18, bd = 1e18; uint64_t chk1 = 0, chk2 = 0;
    for (int rep = 0; rep < 200; rep++) { double t = now(); uint32_t h[4][256]; memset(h, 0, sizeof h); for (size_t i = 0; i < N; i += 8) { uint64_t w; memcpy(&w, X + i, 8); h[0][w & 255]++; h[1][w >> 8 & 255]++; h[2][w >> 16 & 255]++; h[3][w >> 24 & 255]++; h[0][w >> 32 & 255]++; h[1][w >> 40 & 255]++; h[2][w >> 48 & 255]++; h[3][w >> 56]++; }
      uint64_t T[256], t1 = 0, t2 = 0; for (int v = 255; v >= 1; v--) { t1 += h[0][v] + h[1][v] + h[2][v] + h[3][v]; t2 += t1; T[v] = t2; } sink += T[rep % 255 + 1]; t = now() - t; if (t < bh) bh = t; chk1 = 0; for (int k = 0; k < 16; k++) chk1 += T[k * 15 + 1];
      t = now(); uint64_t tot = 0; for (int k = 0; k < 16; k++) { __m512i b = _mm512_set1_epi8((char)(k * 15)), s = _mm512_setzero_si512(); for (size_t i = 0; i < N; i += 64) s = _mm512_add_epi64(s, _mm512_sad_epu8(_mm512_subs_epu8(_mm512_load_si512(X + i), b), _mm512_setzero_si512())); tot += _mm512_reduce_add_epi64(s); } t = (now() - t) / 16; sink += tot; if (t < bd) bd = t; chk2 = tot; }
    printf("%7zu | %9.0f | %8.1f | %.0f   %s\n", N, bh, bd, bh / bd, chk1 == chk2 ? "same sums" : "DIFFERENT"); }
  _tile_release(); return 0; }
