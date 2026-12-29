// Carry the difference, or recompute? One root and sixteen, four hops, exact counts. XLOG's request (EXO-666, 67272a73).
// gcc -O3 -march=sapphirerapids -DN=1216 delta.c -o delta && ./delta trace.txt      (real map, every change)   or   ./delta (made-up maps)
// c'[j] = sum_i A[j][i] c[i]. Difference: d' = Anew d + D c_old, only over cells that changed. Every timed result is compared with a plain 64-bit reference.
#define NOMAIN
#include "worlds.c"
enum { NC = 4096, K = 7 };
typedef struct { int i, j, d; } Ch; static Ch ch[NC]; static int nc;                    // the change: A[j][i] += d
static u32 op[N + 1], oi[1 << 19]; static int ow[1 << 19], osum;                         // out lists of the new map: i -> j
static u32 ip[N + 1], ii[1 << 19]; static int iw[1 << 19];                               // in lists: j <- i
static void lists(void) { u32 a = 0, b = 0; for (int x = 0; x < N; x++) { op[x] = a; ip[x] = b; for (int y = 0; y < N; y++) { if (A[y][x]) oi[a] = y, ow[a++] = A[y][x]; if (A[x][y]) ii[b] = y, iw[b++] = A[x][y]; } } op[N] = a; ip[N] = b; osum = a; }
// ---- one root
static int c1o[H + 1][N], c1n[H + 1][N], dl[H + 1][N], li[H + 1][N], ln[H + 1]; static u8 sn[H + 1][N];
static inline void add1(int h, int j, int v) { if (!sn[h][j]) sn[h][j] = 1, li[h][ln[h]++] = j; dl[h][j] = (int)((u32)dl[h][j] + (u32)v); }   // modulo 2^32: terms may pass 2^31 before they cancel
static void diff1(void) { for (int h = 0; h < H; h++) { for (int k = 0; k < ln[h]; k++) { int i = li[h][k], v = dl[h][i]; if (v) for (u32 e = op[i]; e < op[i + 1]; e++) add1(h + 1, oi[e], (int)((u32)ow[e] * (u32)v)); }
    for (int k = 0; k < nc; k++) { int v = c1o[h][ch[k].i]; if (v) add1(h + 1, ch[k].j, (int)((u32)ch[k].d * (u32)v)); } }
  for (int h = 1; h <= H; h++) for (int k = 0; k < ln[h]; k++) c1o[h][li[h][k]] = (int)((u32)c1o[h][li[h][k]] + (u32)dl[h][li[h][k]]); }   // and bring the kept counts up to date
static int undo1(void) { int s = 0; for (int h = 1; h <= H; h++) { for (int k = 0; k < ln[h]; k++) { int j = li[h][k]; s += dl[h][j] != 0; c1o[h][j] = (int)((u32)c1o[h][j] - (u32)dl[h][j]); dl[h][j] = 0; sn[h][j] = 0; } ln[h] = 0; } return s; }
static void push1(int r) { memset(c1n, 0, sizeof c1n); static u8 s[N]; static int l[N], m[N]; int n = 1, z; l[0] = r; c1n[0][r] = 1; for (int h = 0; h < H; h++) { z = 0; for (int k = 0; k < n; k++) { int i = l[k], v = c1n[h][i]; for (u32 e = op[i]; e < op[i + 1]; e++) { int j = oi[e]; if (!s[j]) s[j] = 1, m[z++] = j; c1n[h + 1][j] += ow[e] * v; } } for (int k = 0; k < z; k++) s[m[k]] = 0, l[k] = m[k]; n = z; } }
static void pull1(int r) { memset(c1n[0], 0, sizeof c1n[0]); c1n[0][r] = 1; for (int h = 0; h < H; h++) for (int j = 0; j < N; j++) { int s = 0; for (u32 e = ip[j]; e < ip[j + 1]; e++) s += iw[e] * c1n[h][ii[e]]; c1n[h + 1][j] = s; } }
// ---- sixteen roots
static V co[H + 1][N], cn[H + 1][N], dv[H + 1][N]; static int lv[H + 1][N], lm[H + 1]; static u8 sv[H + 1][N];
static inline void add16(int h, int j, V v) { if (!sv[h][j]) sv[h][j] = 1, lv[h][lm[h]++] = j; dv[h][j] = _mm512_add_epi32(dv[h][j], v); }
static void diff16(void) { for (int h = 0; h < H; h++) { for (int k = 0; k < lm[h]; k++) { int i = lv[h][k]; V v = dv[h][i]; if (_mm512_test_epi32_mask(v, v)) for (u32 e = op[i]; e < op[i + 1]; e++) add16(h + 1, oi[e], _mm512_mullo_epi32(v, _mm512_set1_epi32(ow[e]))); }
    for (int k = 0; k < nc; k++) { V v = co[h][ch[k].i]; if (_mm512_test_epi32_mask(v, v)) add16(h + 1, ch[k].j, _mm512_mullo_epi32(v, _mm512_set1_epi32(ch[k].d))); } }
  for (int h = 1; h <= H; h++) for (int k = 0; k < lm[h]; k++) co[h][lv[h][k]] = _mm512_add_epi32(co[h][lv[h][k]], dv[h][lv[h][k]]); }
static int undo16(void) { int s = 0; for (int h = 1; h <= H; h++) { for (int k = 0; k < lm[h]; k++) { int j = lv[h][k]; s += _mm512_test_epi32_mask(dv[h][j], dv[h][j]) != 0; co[h][j] = _mm512_sub_epi32(co[h][j], dv[h][j]); dv[h][j] = _mm512_setzero_si512(); sv[h][j] = 0; } lm[h] = 0; } return s; }
static void seed(V *x, const int *r) { memset(x, 0, N * 64); for (int q = 0; q < 16; q++) ((int *)&x[r[q]])[q] = 1; }
static void pull16(const int *r) { seed(cn[0], r); for (int h = 0; h < H; h++) for (int j = 0; j < N; j++) { V s = _mm512_setzero_si512(); for (u32 e = ip[j]; e < ip[j + 1]; e++) s = _mm512_add_epi32(s, _mm512_mullo_epi32(cn[h][ii[e]], _mm512_set1_epi32(iw[e]))); cn[h + 1][j] = s; } }
static void amx16r(const int *r) { memset(D[0].d[0], 0, N * 16); for (int q = 0; q < 16; q++) D[0].d[0][(r[q] / 4) * 64 + q * 4 + (r[q] & 3)] = 1; D[0].L = 1; D[0].ub = 1; cfg(16); c16(0, 0); _tile_release(); }
// ---- the reference: every nonzero cell of the matrix, 64 bit
static i64 rf[H + 1][N]; static void refer(int r) { memset(rf, 0, sizeof rf); rf[0][r] = 1; for (int h = 0; h < H; h++) for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) if (A[j][i]) { rf[h + 1][j] += (i64)A[j][i] * rf[h][i]; if (rf[h + 1][j] > INT32_MAX) DIE("a count needs more than 32 bits\n"); } }
static long chk; static void same1(int c[H + 1][N], const char *n) { for (int h = 0; h <= H; h++) for (int j = 0; j < N; j++) if (c[h][j] != rf[h][j]) DIE("%s wrong at hop %d\n", n, h); chk += (H + 1) * N; }
static void sameq(V c[H + 1][N], int q, const char *n) { for (int h = 0; h <= H; h++) for (int j = 0; j < N; j++) if (((int *)&c[h][j])[q] != rf[h][j]) DIE("%s wrong at hop %d\n", n, h); chk += (H + 1) * N; }
static void sameD(int q) { for (int h = 0; h <= H; h++) for (int j = 0; j < N; j++) { i64 v = 0; for (int l = D[h].L - 1; l >= 0; l--) v = v * 256 + (int8_t)D[h].d[l][(j / 4) * 64 + q * 4 + (j & 3)]; if (v != rf[h][j]) DIE("AMX wrong at hop %d\n", h); } chk += (H + 1) * N; }
static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); } static double med(double *t, int n) { qsort(t, n, 8, cmpd); return n ? t[n / 2] : 0; }
#define M(b, call, after) do { double t_[K]; for (int k_ = 0; k_ < K; k_++) { double a_ = now(); call; t_[k_] = now() - a_; after; } b = med(t_, K) / 1e3; } while (0)
enum { BIN = 5, CAP = 40000 }; static const int lim[BIN] = {3, 30, 200, 600, 1 << 30}; static double tb[2][BIN][4][CAP]; static int cnt[2][BIN];
static int bin(int s) { int b = 0; while (s > lim[b]) b++; return b; }
static void maxrow(void) { maxabs = 1; for (int j = 0; j < N; j++) { i64 s = 0; for (int i = 0; i < N; i++) s += A[j][i]; if (s > maxabs) maxabs = s; } }
static int before1[128][H + 1][N]; static V before16[8][H + 1][N];
static void keep(const int *r, int nr) { for (int k = 0; k < nr; k++) { push1(r[k]); memcpy(before1[k], c1n, sizeof c1n); } for (int g = 0; g < nr / 16; g++) { pull16(r + 16 * g); memcpy(before16[g], cn, sizeof cn); } }
static void run(const int *r, int nr, int amx, int every) { // A, lists, tiles: the new map. before*: counts on the old one
  for (int k = 0; k < nr; k++) { memcpy(c1o, before1[k], sizeof c1o); diff1(); int s = undo1();
    if (!s) continue;
    if (every > 1 && k % every) continue;
    refer(r[k]); double a, b, c; diff1(); same1(c1o, "difference, one root"); undo1(); M(a, diff1(), undo1()); push1(r[k]); same1(c1n, "push"); M(b, push1(r[k]), ); pull1(r[k]); same1(c1n, "pull"); M(c, pull1(r[k]), );
    int z = bin(s); if (cnt[0][z] < CAP) { int n = cnt[0][z]++; tb[0][z][0][n] = a; tb[0][z][1][n] = b; tb[0][z][2][n] = c; } }
  for (int g = 0; g < nr / 16; g++) { memcpy(co, before16[g], sizeof co); diff16(); int s = undo16(); if (!s) continue; double a, b, c = 0; diff16(); pull16(r + 16 * g); if (amx) amx16r(r + 16 * g); for (int q = 0; q < 16; q++) { refer(r[16 * g + q]); sameq(co, q, "difference, 16 roots"); sameq(cn, q, "edge list, 16 roots"); if (amx) sameD(q); } undo16();
    M(a, diff16(), undo16()); M(b, pull16(r + 16 * g), ); if (amx) M(c, amx16r(r + 16 * g), );
    int z = bin(s); if (cnt[1][z] < CAP) { int n = cnt[1][z]++; tb[1][z][0][n] = a; tb[1][z][1][n] = b; tb[1][z][2][n] = c; } } }
static void table(void) { const char *nm[] = {"1 to 3", "4 to 30", "31 to 200", "201 to 600", "over 600"};
  for (int k = 0; k < 2; k++) { printf(k ? "  sixteen roots in one pass | cells changed over 4 hops | cases | difference | edge list, all | AMX, all\n" : "  one root | cells changed over 4 hops | cases | difference | recompute from the root | edge list, all\n");
    for (int b = 0; b < BIN; b++) if (cnt[k][b]) { int n = cnt[k][b]; double x = med(tb[k][b][0], n), y = med(tb[k][b][1], n), z = med(tb[k][b][2], n); printf("    %-11s %6d   %8.2f   %8.2f   %8.2f us", nm[b], n, x, y, z); if (k) printf("   (per root %.3f, %.3f, %.3f)", x / 16, y / 16, z / 16);
      printf("\n"); cnt[k][b] = 0; } } fflush(stdout); }
int main(int c, char **v) {
  if (syscall(SYS_arch_prctl, 0x1023, 18)) DIE("no AMX\n"); St = al(N * N); for (int h = 0; h <= H; h++) for (int l = 0; l < ML; l++) D[h].d[l] = al(N * 16);
  static int root[256]; int nr = 0; printf("median time in us of the median of %d runs per case; changing the lists or tiles themselves is not included in any path\n", K);
  if (c > 1) { FILE *f = fopen(v[1], "r"); if (!f) DIE("no %s\n", v[1]); static char ln_[1 << 20]; int state = 0, used = 0, hard = 0;
    while (fgets(ln_, sizeof ln_, f)) { char k = ln_[0]; char *p = strtok(ln_ + 1, " \n"); if (k == 'R') { for (; p; p = strtok(0, " \n")) { if (nr == 256) DIE("too many roots\n"); char *q; long r = strtol(p, &q, 10); if (q == p || *q || r < 0 || r >= N) DIE("bad root %s\n", p); root[nr++] = (int)r; } if (nr > 128) nr = 128; nr = nr / 16 * 16; continue; } if (k != 'I' && k != 'C') continue; if (!p) continue;
      static int w[N][N]; nc = 0; static int seen[1 << 14], ns; ns = 0;
      for (; p; p = strtok(0, " \n")) { int file, i, j; char sg; if (sscanf(p, "%c%9d:%9d:%9d", &sg, &file, &i, &j) != 4 || i < 0 || j < 0 || i >= N || j >= N) DIE("cannot read %s\n", p); w[j][i] += sg == '-' ? -1 : 1; seen[ns++] = j * N + i; }
      if (k == 'I') { while (ns) { int x = seen[--ns]; if (w[x / N][x % N]) A[x / N][x % N] = w[x / N][x % N], w[x / N][x % N] = 0; } stage(); lists(); keep(root, nr); continue; }
      state++; while (ns) { int x = seen[--ns]; if (w[x / N][x % N]) { ch[nc++] = (Ch){x % N, x / N, w[x / N][x % N]}; A[x / N][x % N] += w[x / N][x % N]; w[x / N][x % N] = 0; } }
      if (!nc) continue; used++; if (nc > hard) hard = nc; stage(); lists(); maxrow(); run(root, nr, 1, 1); keep(root, nr); }
    { i64 net = 0, have = 0; rewind(f); while (fgets(ln_, sizeof ln_, f)) if (*ln_ == 'I' || *ln_ == 'C') for (char *p = strtok(ln_ + 1, " \n"); p; p = strtok(0, " \n")) net += *p == '-' ? -1 : 1; for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) have += A[j][i]; if (net != have) DIE("the map holds %lld statements, the file states %lld\n", (long long)have, (long long)net); printf("statements in the file and in the map at the end: %lld\n", (long long)have); }
    printf("real map: %d nonempty changes, %d of them move a count of an edge, largest %d edges; %d roots; %d edges at the end (%.2f %% of 1197 x 1197)\n", state, used, hard, nr, osum, 100. * osum / 1197 / 1197); table(); }
  else { double oc[] = {.003, .01, .03, .1}; int ms[] = {1, 16, 256}; for (int o = 0; o < 4; o++) for (int m = 0; m < 3; m++) { for (int rep = 0; rep < 3; rep++) { for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) A[j][i] = ru() < oc[o]; nr = 32; for (int k = 0; k < nr; k++) root[k] = rnd() % N; lists(); keep(root, nr); nc = 0;
        while (nc < ms[m]) { int i = rnd() % N, j = rnd() % N, d = A[j][i] ? -1 : 1; if (d == 1 && rnd() % 2 == 0 && osum > 0) { u32 e = rnd() % osum; j = oi[e]; for (i = 0; op[i + 1] <= e; i++); if (!A[j][i]) continue; d = -1; } int dup = 0; for (int k = 0; k < nc; k++) dup |= ch[k].i == i && ch[k].j == j; if (dup) continue; ch[nc++] = (Ch){i, j, d}; A[j][i] += d; }
        stage(); lists(); maxrow(); run(root, nr, 1, 4); } printf("made-up map, %.1f %% occupied, %d edges, %d changed\n", 100 * oc[o], osum, ms[m]); table(); } }
  printf("%ld counts compared, none wrong\n", chk); }
