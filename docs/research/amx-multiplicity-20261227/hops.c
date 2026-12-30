// Exact multi-hop counts c' = A c, 16 queries, presence matrix A. Every hop of every path is
// compared with 64-bit integers. Scratch research code, x86-64 with AMX INT8/BF16 and AVX-512.
// gcc -O3 -march=sapphirerapids hops.c -o hops && ./hops
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8; typedef uint16_t u16; typedef __m512i V;
#define R 16
#define ML 10
#define MP 72
#define DIE(...) do{printf(__VA_ARGS__);exit(1);}while(0)
static int N,W,maxrow; static u64 *Ar,*Ac; static u8*Ab; static u16*Af; static u32 *ptr,*idx;
static u64 s_=88172645463325252ull; static u64 rnd(void){s_^=s_<<13;s_^=s_>>7;s_^=s_<<17;return s_;} static double ru(void){return (rnd()>>11)*0x1p-53;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
static void*al(size_t n){void*p=aligned_alloc(64,(n+127)&~63ull);memset(p,0,n);return p;}
static void cfg(void){u8 c[64]__attribute__((aligned(64)))={1};for(int i=0;i<8;i++){((u16*)(c+16))[i]=64;c[48+i]=16;}__asm__ volatile("":::"memory");__asm__ volatile("ldtilecfg %0"::"m"(c));}
// ---- staging
static void st_bytes(void){for(int t=0;t<N;t++)for(int w=0;w<N/64;w++)_mm512_store_si512(Ab+(size_t)(t&~15)*N+w*1024+(t&15)*64,_mm512_maskz_set1_epi8(Ar[t*W+w],1));}
static void st_bf(void){for(int t=0;t<N;t++)for(int w=0;w<N/32;w++)_mm512_store_si512(Af+(size_t)(t&~15)*N+w*512+(t&15)*32,_mm512_maskz_set1_epi16(((u32*)(Ar+t*W))[w],0x3F80));}
static void st_csr(void){u32 e=0;for(int t=0;t<N;t++){ptr[t]=e;for(int w=0;w<W;w++){u64 b=Ar[t*W+w];while(b){idx[e++]=w*64+__builtin_ctzll(b);b&=b-1;}}}ptr[N]=e;}
static void st_col(void){memset(Ac,0,(size_t)N*W*8);for(int t=0;t<N;t++)for(int w=0;w<W;w++){u64 b=Ar[t*W+w];while(b){int j=w*64+__builtin_ctzll(b);Ac[j*W+t/64]|=1ull<<(t&63);b&=b-1;}}}
static int digits(__uint128_t ub){int l=0;while(ub){l++;ub>>=8;}return l?l:1;}
// ---- AMX INT8 on byte digits; `mode` 0 positional, 1 residues
typedef struct{u8*d[ML];u8 nz[ML][512];int L;__uint128_t ub;}Dig;
static const u32 MOD[8]={256,255,253,251,247,241,239,233};
static inline V modp(V t,u32 p){if(p==256)return _mm512_and_si512(t,_mm512_set1_epi32(255));V m=_mm512_set1_epi64((1ull<<32)/p),P=_mm512_set1_epi32(p);
 V e=_mm512_srli_epi64(_mm512_mul_epu32(t,m),32),o=_mm512_mul_epu32(_mm512_srli_epi64(t,32),m);V q=_mm512_mask_blend_epi32(0xAAAA,e,o);
 V r=_mm512_sub_epi32(t,_mm512_mullo_epi32(q,P));r=_mm512_min_epu32(r,_mm512_sub_epi32(r,P));return _mm512_min_epu32(r,_mm512_sub_epi32(r,P));}
static u32 acc[ML][16][16]__attribute__((aligned(64)));
static inline V pk4(const V*b){return _mm512_ternarylogic_epi32(_mm512_or_si512(b[0],_mm512_slli_epi32(b[1],8)),_mm512_slli_epi32(b[2],16),_mm512_slli_epi32(b[3],24),0xFE);}
static inline void trans(int L,int t,Dig*o,int mode){const V m=_mm512_set1_epi32(255);
 for(int g=0;g<4;g++){V c[4]={{0}},b[4];
  for(int l=0;l<o->L;l++){for(int r=0;r<4;r++){V x=l<L?_mm512_load_si512(acc[l][g*4+r]):_mm512_setzero_si512();
    if(mode)b[r]=modp(x,MOD[l]);else{x=_mm512_add_epi32(x,c[r]);b[r]=_mm512_and_si512(x,m);c[r]=_mm512_srli_epi32(x,8);}}
   V y=pk4(b);_mm512_store_si512(o->d[l]+(t/4+g)*64,y);o->nz[l][t/64]|=_mm512_test_epi32_mask(y,y)!=0;}}}
static u8*xb; static long tiles,tiles_all;
static double ttrans; static int time_trans;
static void hop_i8(const Dig*in,Dig*o,int expand,int mode,int skip){int L=in->L;o->ub=in->ub*maxrow;o->L=mode?L:digits(o->ub);for(int l=0;l<o->L;l++)memset(o->nz[l],0,512);
 for(int t=0;t<N;t+=16){const u8*a=Ab+(size_t)t*N;
  if(expand){for(int r=0;r<16;r++)for(int w=0;w<N/64;w++)_mm512_store_si512(xb+w*1024+r*64,_mm512_maskz_set1_epi8(Ar[(t+r)*W+w],1));a=xb;}
  for(int p=0;p<L;p+=3){int n=L-p<3?L-p:3;_tile_zero(0);_tile_zero(1);_tile_zero(2);
   for(int k=0;k<N;k+=64){int kb=k/64;
#define Z(i) (skip&&!in->nz[p+i][kb])
    int z0=Z(0),z1=n<2||Z(1),z2=n<3||Z(2);tiles_all+=n;if(z0&&z1&&z2)continue;_tile_loadd(3,a+k*16,64);
    if(!z0){tiles++;_tile_loadd(4,in->d[p]+k*16,64);_tile_dpbuud(0,3,4);}
    if(!z1){tiles++;_tile_loadd(5,in->d[p+1]+k*16,64);_tile_dpbuud(1,3,5);}
    if(!z2){tiles++;_tile_loadd(6,in->d[p+2]+k*16,64);_tile_dpbuud(2,3,6);}}
   _tile_stored(0,acc[p],64);if(n>1)_tile_stored(1,acc[p+1],64);if(n>2)_tile_stored(2,acc[p+2],64);}
  if(time_trans){double q=now();for(int z=0;z<16;z++){trans(L,t,o,mode);__asm__ volatile("":::"memory");}ttrans+=(now()-q)/16;}
  trans(L,t,o,mode);}
 if(!mode)while(o->L>1){int any=0;for(int k=0;k<N/64;k++)any|=o->nz[o->L-1][k];if(any)break;o->L--;}}
// ---- AMX BF16 on byte digits
typedef struct{u16*d[ML];int L;__uint128_t ub;}Bf;
static void hop_bf(const Bf*in,Bf*o){int L=in->L;o->ub=in->ub*maxrow;o->L=digits(o->ub);V any[ML]={{0}};
 for(int t=0;t<N;t+=16){
  for(int p=0;p<L;p+=3){int n=L-p<3?L-p:3;_tile_zero(0);_tile_zero(1);_tile_zero(2);
   for(int k=0;k<N;k+=32){_tile_loadd(3,Af+(size_t)t*N+k*16,64);
    _tile_loadd(4,in->d[p]+k*16,64);_tile_dpbf16ps(0,3,4);if(n>1){_tile_loadd(5,in->d[p+1]+k*16,64);_tile_dpbf16ps(1,3,5);}if(n>2){_tile_loadd(6,in->d[p+2]+k*16,64);_tile_dpbf16ps(2,3,6);}}
   _tile_stored(0,acc[p],64);if(n>1)_tile_stored(1,acc[p+1],64);if(n>2)_tile_stored(2,acc[p+2],64);}
  const V m=_mm512_set1_epi32(255),hi=_mm512_set1_epi32(0xFFFF0000);
  for(int g=0;g<8;g++){V c[2]={{0}};for(int l=0;l<o->L;l++){V b[2];for(int r=0;r<2;r++){V x=l<L?_mm512_cvttps_epi32(_mm512_load_ps(acc[l][g*2+r])):_mm512_setzero_si512();x=_mm512_add_epi32(x,c[r]);
     V y=_mm512_and_si512(x,m);any[l]=_mm512_or_si512(any[l],y);b[r]=_mm512_castps_si512(_mm512_cvtepi32_ps(y));c[r]=_mm512_srli_epi32(x,8);}
    _mm512_store_si512(o->d[l]+(t/2+g)*32,_mm512_or_si512(_mm512_srli_epi32(b[0],16),_mm512_and_si512(b[1],hi)));}}}
 while(o->L>1&&!_mm512_test_epi32_mask(any[o->L-1],any[o->L-1]))o->L--;}
// ---- bit planes, one set per query
typedef struct{u64*p[R];int B[R];}Pl;
static u64*cnt; static int again=1;
static void hop_pop(const Pl*in,Pl*o){
 for(int q=0;q<R;q++)o->B[q]=0;
 for(int T=0;T<N;T+=64)for(int q=0;q<R;q++){const u64*P=in->p[q];int B=in->B[q];u64*c=cnt;
  for(int t=0;t<64;t++){const u64*a=Ar+(size_t)(T+t)*W;V s=_mm512_setzero_si512();
   for(int b=B-1;b>=0;b--){V x=_mm512_setzero_si512();for(int w=0;w<W;w+=8)x=_mm512_add_epi64(x,_mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512(a+w),_mm512_load_si512(P+b*W+w))));s=_mm512_add_epi64(_mm512_add_epi64(s,s),x);}
   c[t]=_mm512_reduce_add_epi64(s);}
  // transition: 64 counters back to planes
  for(int zz=0;zz<again;zz++){__asm__ volatile("":::"memory");
  u64 m=0;for(int t=0;t<64;t++)m|=c[t];int nb=m?64-__builtin_clzll(m):0;if(nb>o->B[q]){for(int b=o->B[q];b<nb;b++)memset(o->p[q]+b*W,0,W*8);o->B[q]=nb;}
  for(int b0=0;b0<o->B[q];b0+=8){u64 y[8]__attribute__((aligned(64)));for(int i=0;i<8;i++)_mm_storel_epi64((__m128i*)&y[i],_mm512_cvtepi64_epi8(_mm512_srli_epi64(_mm512_load_si512(c+i*8),b0)));V v=_mm512_load_si512(y);
   for(int b=b0;b<b0+8&&b<o->B[q];b++)o->p[q][b*W+T/64]=_mm512_test_epi8_mask(v,_mm512_set1_epi8((char)(1<<(b-b0))));}}}}
// carry-save: columns of A added into planes; the counts never leave plane form
static V*cb[2]; static u32*lst;
static void hop_csa(const Pl*in,Pl*o){
 for(int q=0;q<R;q++){int B=in->B[q];u32 st[MP+1];u32 n=0;for(int b=0;b<B;b++){st[b]=n;for(int w=0;w<W;w++){u64 x=in->p[q][b*W+w];while(x){lst[n++]=(w*64+__builtin_ctzll(x))*W;x&=x-1;}}}st[B]=n;int BO=0;
  for(int w=0;w<W;w+=8){V*cin=cb[0],*co=cb[1];int nc=0;
   for(int b=0;b<B||nc;b++){V S=_mm512_setzero_si512();int no=0;
    #define FA(x,y) do{V X=x,Y=y;co[no++]=_mm512_ternarylogic_epi64(S,X,Y,0xE8);S=_mm512_ternarylogic_epi64(S,X,Y,0x96);}while(0)
    int i=0;for(;i+1<nc;i+=2)FA(cin[i],cin[i+1]);
    u32 j=b<B?st[b]:0,e=b<B?st[b+1]:0;
    if(i<nc){if(j<e){FA(cin[i],_mm512_load_si512(Ac+lst[j]+w));j++;}else FA(cin[i],_mm512_setzero_si512());}
    for(;j+1<e;j+=2)FA(_mm512_load_si512(Ac+lst[j]+w),_mm512_load_si512(Ac+lst[j+1]+w));
    if(j<e)FA(_mm512_load_si512(Ac+lst[j]+w),_mm512_setzero_si512());
    if(b>=BO){memset(o->p[q]+b*W,0,W*8);BO=b+1;}_mm512_store_si512(o->p[q]+b*W+w,S);
    // carries that are all zero stop the ripple
    if(no==1&&!_mm512_test_epi64_mask(co[0],co[0]))no=0;
    V*t=cin;cin=co;co=t;nc=no;}}
  while(BO>0){u64 a=0;for(int w=0;w<W;w++)a|=o->p[q][(BO-1)*W+w];if(a)break;BO--;}o->B[q]=BO;}}
static inline void fa(u64*S,const u64*x,const u64*y,u64*co){for(int w=0;w<W;w+=8){V s=_mm512_load_si512(S+w),a=_mm512_load_si512(x+w),b=_mm512_load_si512(y+w);_mm512_store_si512(co+w,_mm512_ternarylogic_epi64(s,a,b,0xE8));_mm512_store_si512(S+w,_mm512_ternarylogic_epi64(s,a,b,0x96));}}
static u64*pb,*tmp0,*zer;
static void hop_csa2(const Pl*in,Pl*o){for(int q=0;q<R;q++){const u64*pend[MP]={0};int BO=0;
  #define GROW(l) while(BO<=(l)){memset(o->p[q]+BO*W,0,W*8);BO++;}
  #define ADD(l0,x0) do{int l=l0;const u64*x=x0;for(;;){GROW(l);if(!pend[l]){if(x!=x0)memcpy(pb+l*W,x,W*8),x=pb+l*W;pend[l]=x;break;}u64*t=tmp0+(l&1)*W;fa(o->p[q]+l*W,pend[l],x,t);pend[l]=0;x=t;l++;}}while(0)
  for(int b=0;b<in->B[q];b++)for(int w=0;w<W;w++){u64 m=in->p[q][b*W+w];while(m){const u64*col=Ac+(w*64+__builtin_ctzll(m))*W;m&=m-1;ADD(b,col);}}
  for(int l=0;l<BO;l++)if(pend[l]){const u64*p=pend[l];pend[l]=0;u64*t=tmp0+(l&1)*W;fa(o->p[q]+l*W,p,zer,t);u64 a=0;for(int w=0;w<W;w++)a|=t[w];if(a){const u64*y=t;const int up=l+1;ADD(up,y);if(pend[l+1]==t){memcpy(pb+(l+1)*W,t,W*8);pend[l+1]=pb+(l+1)*W;}}}
  while(BO>0){u64 a=0;for(int w=0;w<W;w++)a|=o->p[q][(BO-1)*W+w];if(a)break;BO--;}o->B[q]=BO;}}
// ---- signed counts: balanced digits -128..127, TDPBUSD
static int hop_sg(u8*const*in,int L,u8*const*o){int Lo=L+2;const V h=_mm512_set1_epi32(128),m=_mm512_set1_epi32(255);
 for(int t=0;t<N;t+=16){for(int l=0;l<L;l++){_tile_zero(0);for(int k=0;k<N;k+=64){_tile_loadd(3,Ab+(size_t)t*N+k*16,64);_tile_loadd(4,in[l]+k*16,64);_tile_dpbusd(0,3,4);}_tile_stored(0,acc[l],64);}
  for(int g=0;g<4;g++){V c[4]={{0}},b[4];for(int l=0;l<Lo;l++){for(int r=0;r<4;r++){V x=_mm512_add_epi32(l<L?_mm512_load_si512(acc[l][g*4+r]):_mm512_setzero_si512(),c[r]);b[r]=_mm512_and_si512(x,m);c[r]=_mm512_srai_epi32(_mm512_add_epi32(x,h),8);}_mm512_store_si512(o[l]+(t/4+g)*64,pk4(b));}}}
 return Lo;}
// ---- edge list, 16 counters per member, 32 or 64 bit
typedef struct{u32*a;u64*b;int wide;__uint128_t ub;}Ct;
static void hop_csr(const Ct*in,Ct*o){o->ub=in->ub*maxrow;o->wide=o->ub>>32!=0;
 if(!o->wide)for(int t=0;t<N;t++){V s=_mm512_setzero_si512();for(u32 e=ptr[t];e<ptr[t+1];e++)s=_mm512_add_epi32(s,_mm512_load_si512(in->a+idx[e]*16));_mm512_store_si512(o->a+t*16,s);}
 else if(!in->wide)for(int t=0;t<N;t++){V s=_mm512_setzero_si512(),z=s;for(u32 e=ptr[t];e<ptr[t+1];e++){const u32*x=in->a+idx[e]*16;s=_mm512_add_epi64(s,_mm512_cvtepu32_epi64(_mm256_load_si256((const void*)x)));z=_mm512_add_epi64(z,_mm512_cvtepu32_epi64(_mm256_load_si256((const void*)(x+8))));}_mm512_store_si512(o->b+t*16,s);_mm512_store_si512(o->b+t*16+8,z);}
 else for(int t=0;t<N;t++){V s=_mm512_setzero_si512(),z=s;for(u32 e=ptr[t];e<ptr[t+1];e++){const u64*x=in->b+idx[e]*16;s=_mm512_add_epi64(s,_mm512_load_si512(x));z=_mm512_add_epi64(z,_mm512_load_si512(x+8));}_mm512_store_si512(o->b+t*16,s);_mm512_store_si512(o->b+t*16+8,z);}}
// ---- one query, one vector of counters, presence bits as add masks
static void hop_mask1(const u64*c,u64*o,int wide){
 if(!wide){static u32 v[8192]__attribute__((aligned(64)));for(int i=0;i<N;i+=8)_mm256_store_si256((void*)(v+i),_mm512_cvtepi64_epi32(_mm512_load_si512(c+i)));
  for(int t=0;t<N;t++){const u16*m=(const u16*)(Ar+(size_t)t*W);V s=_mm512_setzero_si512(),z=s;for(int k=0;k<N;k+=32){s=_mm512_mask_add_epi32(s,m[k/16],s,_mm512_load_si512(v+k));z=_mm512_mask_add_epi32(z,m[k/16+1],z,_mm512_load_si512(v+k+16));}o[t]=(u32)_mm512_reduce_add_epi32(_mm512_add_epi32(s,z));}}
 else for(int t=0;t<N;t++){const u8*m=(const u8*)(Ar+(size_t)t*W);V s=_mm512_setzero_si512(),z=s;for(int k=0;k<N;k+=16){s=_mm512_mask_add_epi64(s,m[k/8],s,_mm512_load_si512(c+k));z=_mm512_mask_add_epi64(z,m[k/8+1],z,_mm512_load_si512(c+k+8));}o[t]=_mm512_reduce_add_epi64(_mm512_add_epi64(s,z));}}
// ---- driver
#define H 4
static u64*ref[H+1];
static Dig mk(void){Dig d={0};for(int l=0;l<ML;l++)d.d[l]=al(N*16);return d;}
static void ck_dig(const char*n,const Dig*d,int h,int mode){for(int t=0;t<N;t++)for(int q=0;q<R;q++){u64 v=ref[h][t*R+q];if(mode){for(int l=0;l<d->L;l++)if(d->d[l][(t/4)*64+q*4+(t&3)]!=v%MOD[l])DIE("%s wrong hop %d\n",n,h);}
  else{u64 x=0;for(int l=0;l<d->L;l++)x|=(u64)d->d[l][(t/4)*64+q*4+(t&3)]<<(8*l);if(x!=v)DIE("%s wrong hop %d: %lu %lu\n",n,h,x,v);}}}
static void ck_pl(const char*n,const Pl*p,int h){for(int q=0;q<R;q++)for(int t=0;t<N;t++){u64 x=0;for(int b=0;b<p->B[q];b++)x|=(p->p[q][b*W+t/64]>>(t&63)&1)<<b;if(x!=ref[h][t*R+q])DIE("%s wrong hop %d\n",n,h);}}
static double best[10][H+1];
#define T(i,h,call) do{double a_=now();call;a_=now()-a_;if(a_<best[i][h])best[i][h]=a_;}while(0)
static void run(const char*name,int reps){
 W=N/64<8?8:N/64;for(int i=0;i<10;i++)for(int h=0;h<=H;h++)best[i][h]=1e30;
 st_csr();maxrow=0;for(int t=0;t<N;t++)if((int)(ptr[t+1]-ptr[t])>maxrow)maxrow=ptr[t+1]-ptr[t];
 double s0=1e30,s1=1e30,s2=1e30,s3=1e30;for(int i=0;i<5;i++){double a=now();st_bytes();double b=now();st_bf();double c=now();st_csr();double d=now();st_col();double e=now();
  if(b-a<s0)s0=b-a;if(c-b<s1)s1=c-b;if(d-c<s2)s2=d-c;if(e-d<s3)s3=e-d;}
 for(int h=0;h<=H;h++)ref[h]=al(N*R*8);for(int i=0;i<N*R;i++)ref[0][i]=rnd()&1;
 for(int h=0;h<H;h++)for(int t=0;t<N;t++)for(u32 e=ptr[t];e<ptr[t+1];e++)for(int q=0;q<R;q++)ref[h+1][t*R+q]+=ref[h][idx[e]*R+q];
 int bits[H+1];__uint128_t fin=1;for(int h=0;h<=H;h++){u64 m=0;for(int i=0;i<N*R;i++)m|=ref[h][i];bits[h]=64-__builtin_clzll(m);if(h)fin*=maxrow;}
 int ch=0;{__uint128_t p=1;while(p<=fin){p*=MOD[ch++];}} 
 Dig d[H+1],m[H+1];Bf f[H+1];Pl a[H+1],c[H+1];Ct e[H+1];
 for(int h=0;h<=H;h++){d[h]=mk();m[h]=mk();for(int l=0;l<ML;l++)f[h].d[l]=al(N*32);for(int q=0;q<R;q++){a[h].p[q]=al(MP*W*8);c[h].p[q]=al(MP*W*8);a[h].B[q]=c[h].B[q]=1;}e[h].a=al(N*64);e[h].b=al(N*128);}
 d[0].L=1;d[0].ub=1;m[0].L=ch;m[0].ub=1;f[0].L=1;f[0].ub=1;e[0].ub=1;e[0].wide=0;memset(d[0].nz,1,sizeof d[0].nz);memset(m[0].nz,1,sizeof m[0].nz);
 for(int t=0;t<N;t++)for(int q=0;q<R;q++){int v=ref[0][t*R+q];d[0].d[0][(t/4)*64+q*4+(t&3)]=v;for(int l=0;l<ch;l++)m[0].d[l][(t/4)*64+q*4+(t&3)]=v;f[0].d[0][(t/2)*32+q*2+(t&1)]=v?0x3F80:0;e[0].a[t*16+q]=v;if(v){a[0].p[q][t/64]|=1ull<<(t&63);c[0].p[q][t/64]|=1ull<<(t&63);}}
 u64*one[H+1];for(int h=0;h<=H;h++){one[h]=al(N*8);}for(int t=0;t<N;t++)one[0][t]=ref[0][t*R];
 cfg();double tt[H+1];long tl[H+1],ta[H+1];
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++){tiles=tiles_all=0;T(0,h,hop_i8(&d[h-1],&d[h],0,0,1));tl[h]=tiles;ta[h]=tiles_all;}
 for(int h=1;h<=H;h++)ck_dig("bytes staged",&d[h],h,0);for(int h=1;h<=H;h++)for(int l=0;l<ML;l++)memset(d[h].d[l],0xA5,N*16);
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(1,h,hop_i8(&d[h-1],&d[h],1,0,1));
 for(int h=1;h<=H;h++)ck_dig("bytes",&d[h],h,0);
 time_trans=1;for(int h=1;h<=H;h++){ttrans=0;hop_i8(&d[h-1],&d[h],0,0,1);tt[h]=ttrans;}time_trans=0;
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(2,h,hop_i8(&m[h-1],&m[h],0,1,1));
 for(int h=1;h<=H;h++)ck_dig("residues",&m[h],h,1);
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(3,h,hop_bf(&f[h-1],&f[h]));
 for(int h=1;h<=H;h++)for(int t=0;t<N;t++)for(int q=0;q<R;q++){u64 x=0;for(int l=0;l<f[h].L;l++){u32 b=(u32)f[h].d[l][(t/2)*32+q*2+(t&1)]<<16;float y;memcpy(&y,&b,4);x|=(u64)y<<(8*l);}if(x!=ref[h][t*R+q])DIE("bf16 wrong hop %d\n",h);}
 {u8*g[ML],*o[ML];for(int l=0;l<ML;l++){g[l]=al(N*16);o[l]=al(N*16);}int L=1;long long*x=al(N*R*8),*y=al(N*R*8);for(int i=0;i<N*R;i++){x[i]=(int)(rnd()%3)-1;g[0][(i/R/4)*64+(i%R)*4+(i/R&3)]=(u8)x[i];}
  for(int h=1;h<=3;h++){memset(y,0,N*R*8);for(int t=0;t<N;t++)for(u32 e=ptr[t];e<ptr[t+1];e++)for(int q=0;q<R;q++)y[t*R+q]+=x[idx[e]*R+q];L=hop_sg(g,L,o);
   for(int t=0;t<N;t++)for(int q=0;q<R;q++){long long v=0;for(int l=L-1;l>=0;l--)v=v*256+(int8_t)o[l][(t/4)*64+q*4+(t&3)];if(v!=y[t*R+q])DIE("signed wrong hop %d\n",h);}
   long long*z=x;x=y;y=z;for(int l=0;l<ML;l++){u8*w=g[l];g[l]=o[l];o[l]=w;}}
  for(int l=0;l<ML;l++){free(g[l]);free(o[l]);}free(x);free(y);}
 _tile_release();
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(4,h,hop_pop(&a[h-1],&a[h]));for(int h=1;h<=H;h++)ck_pl("popcount",&a[h],h);
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(5,h,hop_csa(&c[h-1],&c[h]));for(int h=1;h<=H;h++)ck_pl("carry-save",&c[h],h);
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(8,h,hop_csa2(&c[h-1],&c[h]));for(int h=1;h<=H;h++)ck_pl("carry-save 2",&c[h],h);
 again=9;for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(9,h,hop_pop(&a[h-1],&a[h]));again=1;
 for(int r=0;r<reps;r++)for(int h=1;h<=H;h++)T(6,h,hop_csr(&e[h-1],&e[h]));
 for(int h=1;h<=H;h++)for(int i=0;i<N*R;i++)if((e[h].wide?e[h].b[i]:e[h].a[i])!=ref[h][i])DIE("edges wrong hop %d\n",h);
 {__uint128_t ub=1;for(int h=1;h<=H;h++){ub*=maxrow;for(int r=0;r<reps;r++)T(7,h,hop_mask1(one[h-1],one[h],ub>>32!=0));for(int t=0;t<N;t++)if(one[h][t]!=ref[h][t*R])DIE("mask1 wrong\n");}}
 printf("\n== N=%d %s: %.1f %% present, largest row %d; bits after hop 1-4: %d %d %d %d; residue channels %d\n",N,name,100.*ptr[N]/N/N,maxrow,bits[1],bits[2],bits[3],bits[4],ch);
 printf("staging once (us): bytes %.1f | bf16 %.1f | edge list %.1f | transposed bits %.1f\n",s0/1e3,s1/1e3,s2/1e3,s3/1e3);
 const char*nm[]={"AMX bytes, A staged","AMX bytes, A kept as bits","AMX residues","AMX BF16 digits","planes: AND+popcount","planes: carry-save","edge list, 16 counters","one query, masked add","planes: carry-save, columns"};
 for(int i=0;i<9;i++){double s=0;printf("  %-27s",nm[i]);for(int h=1;h<=H;h++){printf(" %9.1f",best[i][h]/1e3);s+=best[i][h];}printf(" | chain %9.1f us\n",s/1e3);}
 printf("  back to planes, of popcount ");for(int h=1;h<=H;h++)printf(" %8.1f%%",100*(best[9][h]-best[4][h])/8/best[4][h]);printf("\n");
 printf("  carry step inside AMX bytes ");for(int h=1;h<=H;h++)printf(" %8.1f%%",100*tt[h]/best[0][h]);printf("\n  digit tiles used            ");for(int h=1;h<=H;h++)printf(" %8.1f%%",100.*tl[h]/ta[h]);printf("\n");
 for(int h=0;h<=H;h++){for(int l=0;l<ML;l++){free(d[h].d[l]);free(m[h].d[l]);free(f[h].d[l]);}for(int q=0;q<R;q++){free(a[h].p[q]);free(c[h].p[q]);}free(e[h].a);free(e[h].b);free(ref[h]);free(one[h]);}fflush(stdout);}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?1:x>y?-1:0;}
int main(void){if(syscall(SYS_arch_prctl,0x1023,18))DIE("no AMX\n");
 int M=4096;Ar=al((size_t)M*M/8);Ac=al((size_t)M*M/8);Ab=al((size_t)M*M);Af=al((size_t)M*M*2);ptr=al(4*M+4);idx=al((size_t)M*M*4);xb=al(16*M);cnt=al(512);pb=al(MP*512);tmp0=al(2*512);zer=al(512);cb[0]=al(64*8*M);cb[1]=al(64*8*M);lst=al((size_t)4*MP*M);
 int ns[]={512,1024,4096};double ds[]={.01,.1,.5};char b[64];
 for(int i=0;i<3;i++)for(int k=0;k<3;k++){N=ns[i];W=N/64;memset(Ar,0,(size_t)N*W*8);for(int t=0;t<N;t++)for(int j=0;j<N;j++)if(ru()<ds[k])Ar[t*W+j/64]|=1ull<<(j&63);sprintf(b,"uniform");run(b,N==4096?7:40);}
 // hubs: presence probability s*w_i*w_j, ids by weight or shuffled
 N=4096;W=64;static double w[4096];static int pm[4096];for(int i=0;i<N;i++){w[i]=1/ (0.02+ru());pm[i]=i;}qsort(w,N,8,cmpd);for(int i=N-1;i;i--){int j=rnd()%(i+1);int t=pm[i];pm[i]=pm[j];pm[j]=t;}
 for(int o=0;o<2;o++){memset(Ar,0,(size_t)N*W*8);u64 k=s_;s_=1234567;for(int t=0;t<N;t++)for(int j=0;j<N;j++)if(ru()<w[t]*w[j]*.004){int x=o?pm[t]:t,y=o?pm[j]:j;Ar[x*W+y/64]|=1ull<<(y&63);}s_=k;run(o?"hubs, ids shuffled":"hubs, ids ordered by degree",7);}
 printf("\nall hops of all paths equal the 64-bit reference\n");}
