/* LD_PRELOAD heap-traffic counter: calls, bytes requested, peak live bytes,
   plus VmHWM at exit. Observation only; never changes what is returned. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
static atomic_ullong calls, bytes, live, peak, frees;
static void *(*r_malloc)(size_t); static void (*r_free)(void *);
static void *(*r_calloc)(size_t, size_t); static void *(*r_realloc)(void *, size_t);
static int (*r_pmemalign)(void **, size_t, size_t); static void *(*r_aligned)(size_t, size_t);
static char boot[1 << 16]; static size_t boot_used;
static void init(void) {
  r_malloc = dlsym(RTLD_NEXT, "malloc"); r_free = dlsym(RTLD_NEXT, "free");
  r_calloc = dlsym(RTLD_NEXT, "calloc"); r_realloc = dlsym(RTLD_NEXT, "realloc");
  r_pmemalign = dlsym(RTLD_NEXT, "posix_memalign"); r_aligned = dlsym(RTLD_NEXT, "aligned_alloc");
}
static void add(void *p, size_t req) {
  if (!p) return;
  calls++; bytes += req;
  unsigned long long l = (live += malloc_usable_size(p)), pk = peak;
  while (l > pk && !atomic_compare_exchange_weak(&peak, &pk, l)) {}
}
static void sub(void *p) { if (p) { frees++; live -= malloc_usable_size(p); } }
static int is_boot(void *p) { return (char *)p >= boot && (char *)p < boot + sizeof boot; }
void *malloc(size_t n) { if (!r_malloc) init(); void *p = r_malloc(n); add(p, n); return p; }
void *calloc(size_t a, size_t b) {
  if (!r_calloc) { /* dlsym itself may calloc */ void *p = boot + boot_used; boot_used += (a * b + 15) & ~15ul; return p; }
  void *p = r_calloc(a, b); add(p, a * b); return p;
}
void free(void *p) { if (!p || is_boot(p)) return; if (!r_free) init(); sub(p); r_free(p); }
void *realloc(void *o, size_t n) {
  if (!r_realloc) init();
  if (o && !is_boot(o)) sub(o);
  void *p = r_realloc(o, n); add(p, n); return p;
}
int posix_memalign(void **m, size_t a, size_t n) { if (!r_pmemalign) init(); int r = r_pmemalign(m, a, n); if (!r) add(*m, n); return r; }
void *aligned_alloc(size_t a, size_t n) { if (!r_aligned) init(); void *p = r_aligned(a, n); add(p, n); return p; }
__attribute__((destructor)) static void report(void) {
  char buf[4096] = {0}; FILE *f = fopen("/proc/self/status", "r"); long hwm = -1;
  if (f) { while (fgets(buf, sizeof buf, f)) if (!strncmp(buf, "VmHWM:", 6)) hwm = strtol(buf + 6, 0, 10); fclose(f); }
  fprintf(stderr, "ALLOC calls=%llu bytes=%llu frees=%llu peak_live=%llu vmhwm_kb=%ld\n",
          (unsigned long long)calls, (unsigned long long)bytes, (unsigned long long)frees, (unsigned long long)peak, hwm);
}
