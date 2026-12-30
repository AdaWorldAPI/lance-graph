// gcc -O3 -march=sapphirerapids -shared -fPIC bf.c -o bf.so
// 16 weight rows against one resident tile of N cells x 16 channels, BF16 pairs, FP32 sums, TDPBF16PS
#include <immintrin.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>
struct cfg { uint8_t pal, row, r[14]; uint16_t col[16]; uint8_t rows[16]; };
int bf_pass(const uint16_t *w, const uint16_t *v, long n, float *z) {        // w[16][n], v[n/2][16][2], n a multiple of 32, z[16][16]
    if (syscall(SYS_arch_prctl, 0x1023, 18)) return 1;
    struct cfg c = {.pal = 1}; for (int i = 0; i < 3; i++) { c.col[i] = 64; c.rows[i] = 16; } _tile_loadconfig(&c); _tile_zero(0);
    for (long k = 0; k < n; k += 32) { _tile_loadd(1, w + k, 2 * n); _tile_loadd(2, v + 16 * k, 64); _tile_dpbf16ps(0, 1, 2); }
    _tile_stored(0, z, 64); _tile_release(); return 0;
}
