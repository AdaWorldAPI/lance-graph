// Research probe. Build and run on x86-64 with AVX-512 BF16:
// gcc -O3 -Wall -Wextra -std=c11 -mavx512f -mavx512bf16 dr3_bf16_exact_fold.c -o fold && ./fold
// Exact integer sum of a * m * n. Each input has magnitude <=255.
// Signed n allows effective withdrawals. Membership and admissibility are external.
// Two output accumulators share one operand. This is not an AMX benchmark.
#include <immintrin.h>
#include <assert.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static uint32_t seed=98761;
static inline uint32_t rnd(void){
    seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5; return seed;
}
static inline uint16_t exact_bf16(int v){
    assert(v>=-255 && v<=255);
    float f=(float)v;
    uint32_t bits;
    memcpy(&bits,&f,4);
    assert((bits&65535u)==0);
    return (uint16_t)(bits>>16);
}
typedef struct { uint16_t a[256], lo[256], hi[256]; } Block;
static inline int64_t put(Block *p,int i,int a,int m,int n){
    assert(m>=-255 && m<=255 && n>=-255 && n<=255);
    const int product=m*n;
    p->a[i]=exact_bf16(a);
    // C11 signed division truncates toward zero. Both digits fit.
    p->lo[i]=exact_bf16(product%256);
    p->hi[i]=exact_bf16(product/256);
    return (int64_t)a*product;
}
static inline __m512bh load(const uint16_t *src){
    return (__m512bh)_mm512_loadu_si512((const void *)src);
}
static int64_t fold(const Block *p){
    // Each product is exact. Every partial sum is bounded by
    // 256*255^2 = 16,646,400 < 2^24, even after horizontal reduction.
    __m512 lo=_mm512_setzero_ps(),hi=_mm512_setzero_ps();
    for(int i=0;i<256;i+=32){
        __m512bh a=load(p->a+i);
        lo=_mm512_dpbf16_ps(lo,a,load(p->lo+i));
        hi=_mm512_dpbf16_ps(hi,a,load(p->hi+i));
    }
    const int64_t l=(int64_t)_mm512_reduce_add_ps(lo);
    const int64_t h=(int64_t)_mm512_reduce_add_ps(hi);
    return l+256*h;
}
static int sample(int mode){
    if(mode==0) return 255;
    if(mode==1) return (int)(rnd()&255u);
    return (int)(rnd()%511u)-255;
}
int main(void){
    Block b={0};
    int64_t want=put(&b,0,255,255,255)+put(&b,1,254,254,254);
    printf("two terms: i64=%" PRId64 " single FP32=%.0f split=%" PRId64 "\n",
           want,(double)(float)want,fold(&b));
    assert(want==fold(&b) && want!=(int64_t)(float)want);
    uint64_t checks=0;
    for(int a=0;a<256;a++) for(int m=0;m<256;m++){
        int64_t ref=0;
        for(int n=0;n<256;n++) ref+=put(&b,n,a,m,n);
        assert(ref==fold(&b));
        ++checks;
    }
    printf("all byte triples grouped into %" PRIu64 " checked dot products\n",checks);
    const int lengths[]={1,2,31,32,33,255,256,257,4096,65536};
    uint64_t trials=0,terms=0;
    for(int mode=0;mode<4;mode++) for(int j=0;j<10;j++) for(int rep=0;rep<128;rep++){
        const int length=lengths[j];
        int64_t total=0,ref=0;
        for(int start=0;start<length;start+=256){
            if(length-start<256) memset(&b,0,sizeof b);
            int64_t r=0;
            for(int i=0;i<256 && i+start<length;i++){
                int a=sample(mode),m=sample(mode),n=sample(mode);
                if(mode==3){a=255;m=255;n=(i%2==0?255:-255);}
                r+=put(&b,i,a,m,n);
                ++terms;
            }
            int64_t out=fold(&b);
            assert(out==r); total+=out;ref+=r;
        }
        assert(total==ref);
        if(mode==0 && rep==0 && length==65536)
            printf("maximum at 65536: %" PRId64 "\n",total);
        ++trials;
    }
    printf("passed %" PRIu64 " full folds, %" PRIu64 " terms, incl. signed deltas and tails\n",trials,terms);
}
