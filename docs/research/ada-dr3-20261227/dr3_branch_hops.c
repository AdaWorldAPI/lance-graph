// Synthetic research check, independent of XLOG and AMX. No benchmark.
// gcc -O3 -mavx512f -mavx512vnni -std=c11 -x c dr3_branch_hops.c -o branches && ./branches
// Counts are walks. Row i of A counts arrivals at i from column j.
// A is an unsigned byte multiplicity, including repeated edges. Each branch
// withdraws one synthetic source contributing occurrences on multiple edges.
// c'[:,q] = A c[:,q] + D[q] c[:,q]. Apply D on EVERY hop, before carrying.
// The running count is stored only as signed base-256 digits for the vector path.
// int64 is used for the independent oracle and verification, not feedback.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <inttypes.h>
#define N 1024
#define Q 16
#define L 8
#define HOPS 4
#define CHANGES 64
#define REQUIRE(x) do { if(!(x)){fprintf(stderr,"failed at line %d\n",__LINE__);exit(1);} } while(0)

static uint8_t A[N][N], removed[Q][N][N];
typedef struct {int i,j,q,d;} Edit;
static Edit edits[Q*CHANGES];
typedef int8_t Packed[L][N/4][Q][4];
static Packed banks[2] __attribute__((aligned(64)));
static int64_t refs[2][N][Q];
static int32_t correction[L][N][Q] __attribute__((aligned(64)));
static uint32_t rng=94751;
static unsigned sample(void){
    rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng;
}
static int8_t digit(int x){
    int low=(int)((unsigned)x&255u);
    return (int8_t)(low>=128?low-256:low);
}
static int64_t unpack(Packed in,int j,int q){
    int64_t r=0;
    for(int l=L-1;l>=0;l--)r=256*r+in[l][j/4][q][j%4];
    return r;
}
static void hop(Packed in,Packed out,int num,int corrected){
    memset(correction,0,sizeof correction);
    if(corrected)for(int e=0;e<num;e++){
        Edit z=edits[e];
        for(int l=0;l<L;l++)correction[l][z.i][z.q]+=z.d*in[l][z.j/4][z.q][z.j%4];
    }
    // Even with all A=255, N=1024 and 64 changed coordinates per query,
    // (1024+64)*255*128 plus carry stays inside int32.
    for(int i=0;i<N;i++){
        __m512i carry=_mm512_setzero_si512();
        for(int l=0;l<L;l++){
            __m512i acc=_mm512_load_si512(correction[l][i]);
            for(int j=0;j<N;j+=4){
                int32_t a;memcpy(&a,&A[i][j],4);
                acc=_mm512_dpbusd_epi32(acc,_mm512_set1_epi32(a),_mm512_load_si512(in[l][j/4]));
            }
            acc=_mm512_add_epi32(acc,carry);
            carry=_mm512_srai_epi32(_mm512_add_epi32(acc,_mm512_set1_epi32(128)),8);
            int32_t v[Q];_mm512_storeu_si512(v,acc);
            for(int q=0;q<Q;q++)out[l][i/4][q][i%4]=digit(v[q]);
        }
        REQUIRE(_mm512_test_epi32_mask(carry,carry)==0);
    }
}
int main(void){
    int64_t grand=0,stale=0;
    for(int kind=0;kind<3;kind++){
        // Two source policies: remove all repeats or one occurrence.
        // Third case also begins with signed changes to the input.
        memset(removed,0,sizeof removed);memset(banks,0,sizeof banks);
        for(int i=0;i<N;i++)for(int j=0;j<N;j++)A[i][j]=sample()%5;
        int num=0;
        for(int q=0;q<Q;q++)for(int e=0;e<CHANGES;e++){
            int i,j;
            do {i=sample()%N;j=sample()%N;} while(A[i][j]<2 || removed[q][i][j]);
            int amount=kind==1?1:A[i][j];
            removed[q][i][j]=(uint8_t)amount;
            edits[num++]=(Edit){i,j,q,-amount};
        }
        for(int i=0;i<N;i++)for(int q=0;q<Q;q++){
            int x=kind==2?(int)(sample()%3)-1:1;
            refs[0][i][q]=x;banks[0][0][i/4][q][i%4]=(int8_t)x;
        }
        for(int h=1;h<=HOPS;h++){
            int prev=(h-1)&1,cur=h&1;
            hop(banks[prev],banks[cur],num,1);
            // Reference uses effective matrix directly, no delta correction.
            // Max per step <= 4096^h so all references fit int64.
            int64_t peak=0;
            for(int i=0;i<N;i++)for(int q=0;q<Q;q++){
                int64_t r=0;
                for(int j=0;j<N;j++)r+=(A[i][j]-removed[q][i][j])*refs[prev][j][q];
                refs[cur][i][q]=r;
                REQUIRE(unpack(banks[cur],i,q)==r);
                grand++; if(llabs(r)>peak)peak=llabs(r);
            }
            printf("case %d hop %d max abs %" PRId64 "\n",kind,h,peak);
        }
        // Negative control. Apply the edit only on the first hop.
        memset(banks,0,sizeof banks);
        for(int i=0;i<N;i++)for(int q=0;q<Q;q++)
            banks[0][0][i/4][q][i%4]=1;
        if(kind<2){
            for(int h=1;h<=HOPS;h++)hop(banks[(h-1)&1],banks[h&1],num,h==1);
            for(int i=0;i<N;i++)for(int q=0;q<Q;q++)
                stale+=unpack(banks[HOPS&1],i,q)!=refs[HOPS&1][i][q];
        }
    }
    REQUIRE(stale>0);
    printf("matched %" PRId64 " counts; first-hop-only control wrong %" PRId64 " / %d\n",grand,stale,2*N*Q);
}
