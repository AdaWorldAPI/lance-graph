// gcc -O3 -march=sapphirerapids amx.c -o amx -lm && ./amx data.bin
// N2: one resident tile (cells x 16 channels, signed bytes, VNNI order), 16 weight rows (observers x functions), one AMX pass; checked with 64-bit scalar sums
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <time.h>
enum { H = 64, W = 256, N = H * W, C = 16, Q = 16 };
static int8_t F[C][N] __attribute__((aligned(64))), V[N / 4][C][4] __attribute__((aligned(64))), TP[Q * N + 128] __attribute__((aligned(64))), (*const T)[N] = (void *)(TP + 64);
static int32_t Z[Q][C] __attribute__((aligned(64)));
struct cfg { uint8_t pal, row, r[14]; uint16_t col[16]; uint8_t rows[16]; };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static void pass(const int8_t (*w)[N], int rows, int32_t (*z)[C]) {          // rows of w against the resident tile
    struct cfg c = {.pal = 1}; c.col[0] = c.col[1] = c.col[2] = 64; c.rows[0] = c.rows[1] = rows; c.rows[2] = 16; _tile_loadconfig(&c); _tile_zero(0);
    for (int k = 0; k < N; k += 64) { _tile_loadd(1, (const int8_t *)w + k, N); _tile_loadd(2, V[k / 4], 64); _tile_dpbssd(0, 1, 2); }
    _tile_stored(0, z, 64); _tile_release();
}
static long check(const int8_t (*w)[N], int rows, int32_t (*z)[C]) {
    long bad = 0; for (int q = 0; q < rows; q++) for (int c = 0; c < C; c++) { int64_t s = 0; for (int k = 0; k < N; k++) s += (int64_t)w[q][k] * F[c][k]; bad += s != z[q][c]; } return bad;
}
// weights of the disc around (y, x) in cells at latitude lat: ring 2..6 degrees, functions 1, cos, sin, cos 2; quantised to -127..127
static void table(int8_t (*w)[N], double y, double x, double lat0) {
    double lat = lat0 - .25 * y, d = M_PI / 180;
    for (int i = 0; i < H; i++) for (int j = 0; j < W; j++) {
        double la = (lat0 - .25 * i) * d, s = pow(sin((la - lat * d) / 2), 2) + cos(la) * cos(lat * d) * pow(sin(.25 * (j - x) * d / 2), 2), r = 2 * asin(sqrt(s)) / d;
        double t = atan2(y - i, (j - x) * cos(lat * d)), g = r > 2 && r < 6 ? pow(sin(M_PI * (r - 2) / 4), 2) * cos(la) : 0;
        w[0][i*W+j] = lrint(127 * g); w[1][i*W+j] = lrint(127 * g * cos(t)); w[2][i*W+j] = lrint(127 * g * sin(t)); w[3][i*W+j] = lrint(127 * g * cos(2 * t)); }
}
int main(int n, char **a) {
    if (n < 2) { fprintf(stderr, "usage: %s data.bin [time]\n", a[0]); return 2; }
    syscall(SYS_arch_prctl, 0x1023, 18); FILE *f = fopen(a[1], "rb"); float top; int tiles = 0; long bad = 0, tot = 0, east = 0, slid = 0, north = 0, big = 0, leak = 0, spoiled = 0; size_t got;
    if (!f) return 1;
    while ((got = fread(&top, 1, 4, f)) == 4) {
        if (fread(F, 1, sizeof F, f) != sizeof F) { fprintf(stderr, "incomplete record\n"); return 2; }
        for (int k = 0; k < N; k++) for (int c = 0; c < C; c++) V[k / 4][c][k % 4] = F[c][k];
        table(T, 32, 100, top); table(T + 4, 30.4, 110.25, top); table(T + 8, 35, 141, top); table(T + 12, 32, 104, top);
        pass(T, 16, Z); bad += check(T, 16, Z); tot += Q * C; tiles++;
        for (int q = 0; q < Q; q++) for (int c = 0; c < C; c++) if (labs(Z[q][c]) > big) big = labs(Z[q][c]);
        for (int q = 0; q < 4; q++) for (int k = 0; k < N; k++) east += k % W >= 4 && T[12 + q][k] != T[q][k - 4];     // 4 cells east: the same table?
        int8_t (*u)[N] = malloc(4 * N); table(u, 33, 100, top); for (int q = 0; q < 4; q++) for (int k = W; k < N; k++) north += u[q][k] != T[q][k - W]; free(u);
        static const int dx[4] = {1, 3, 7, 50};                                  // any whole number of cells east: same bytes, address dx lower
        for (int o = 0; o < 4; o++) { static int8_t u2[4][N]; table(u2, 32, 100 + dx[o], top); pass((const int8_t (*)[N])(TP + 64 - dx[o]), 4, Z); slid += check(u2, 4, Z); }
        pass(T, 16, Z);
        int8_t keep[4]; int32_t Z2[Q][C] __attribute__((aligned(64))); memcpy(keep, V[2000][5], 4); memset(V[2000][5], 127, 4); pass(T, 16, Z2); memcpy(V[2000][5], keep, 4);   // disturb one channel
        for (int q = 0; q < Q; q++) for (int c = 0; c < C; c++) leak += c != 5 && Z2[q][c] != Z[q][c];
        if (tiles == 1) { T[3][8000] += 1; T[3][8000] ? 0 : (T[3][8000] = 1); long s = check(T, 16, Z); printf("spoiled weight: %ld sums differ (must be > 0)\n", s); T[3][8000] -= 1; spoiled = s; }
    }
    if (got || ferror(f) || !tiles) { fprintf(stderr, "empty or incomplete input\n"); return 2; }
    printf("%d resident tiles of %d cells x 16 channels, 4 observers x 4 functions: %ld sums, %ld wrong; largest %ld of 2147483647\n", tiles, N, tot, bad, big);
    printf("table moved 4 cells east: %ld entries differ; read 1, 3, 7, 50 cells east by address alone: %ld wrong sums; table moved 1 cell south: %ld entries differ; channels disturbed by changing another: %ld\n", east, slid, north, leak);
    if (n > 2) { double b1 = 1e9, b4 = 1e9; for (int r = 0; r < 2000; r++) { double t = now(); pass(T, 16, Z); t = now() - t; if (t < b1) b1 = t; t = now(); for (int o = 0; o < 4; o++) pass(&T[4 * o], 4, &Z[4 * o]); t = now() - t; if (t < b4) b4 = t; }
        printf("one pass for 4 observers %.1f us; one pass each %.1f us (best of 2000)\n", b1, b4); }
    return bad != 0 || east != 0 || slid != 0 || leak != 0 || spoiled == 0;
}
