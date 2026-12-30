// Sixteen worlds over one resident multiplicity matrix: c'[:,q] = A c[:,q] + D[q] c[:,q].
// D is applied to the digit sums before the carry, at every hop. Scratch research code.
// gcc -O3 -march=sapphirerapids worlds.c -o worlds && ./worlds
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
typedef uint64_t u64; typedef int64_t i64; typedef uint32_t u32; typedef uint8_t u8; typedef uint16_t u16; typedef __m512i V;
#define R 16
#define H 4
#define ML 10
#ifndef N
#define N 1024
#endif
#define W ((N/64+7)&~7)
#define DIE(...) do{printf(__VA_ARGS__);exit(1);}while(0)
#define T(b,call) do{double a_=now();call;a_=now()-a_;if(a_<b)b=a_;}while(0)
static u64 s_=88172645463325252ull; static u64 rnd(void){s_^=s_<<13;s_^=s_>>7;s_^=s_<<17;return s_;} static double ru(void){return (rnd()>>11)*0x1p-53;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
static void*al(size_t n){void*p=aligned_alloc(64,(n+127)&~63ull);memset(p,0,n);return p;}
static u8 A[N][N]__attribute__((aligned(64)));      // plain
static u8 *St,*Cl;                                   // staged tiles; sixteen private copies
#define AT(t,j) ((size_t)((t)&~15)*N+(size_t)((j)/64)*1024+((t)&15)*64+((j)&63))
static u64 Pp[3][N*W]__attribute__((aligned(64)));   // multiplicity planes
static u32 ptr[N+1],*idx; static u8*wt;
typedef struct{int i,j,d;u16 m;}Ed; static Ed*E; static int nE,Eb[N/16+1]; // sorted by i; per-world rows below
static Ed*Ew[R]; static int nW[R],Ebw[R][N/16+1];
static i64 maxabs; // largest absolute row sum in any world
static int need(__int128 ub){int l=1;__int128 c=127;while(c<ub){c=c*256+127;l++;}return l;}
static void cfg(int cols){u8 c[64]__attribute__((aligned(64)))={1};for(int i=0;i<8;i++){((u16*)(c+16))[i]=i==3?64:cols*4;c[48+i]=16;}__asm__ volatile("":::"memory");__asm__ volatile("ldtilecfg %0"::"m"(c));}
static int acc[ML][16][16]__attribute__((aligned(64)));
static inline V pk4(const V*b){return _mm512_ternarylogic_epi32(_mm512_or_si512(b[0],_mm512_slli_epi32(b[1],8)),_mm512_slli_epi32(b[2],16),_mm512_slli_epi32(b[3],24),0xFE);}
typedef struct{u8*d[ML];int L;__int128 ub;}Dg;
static inline int fit(__int128 ub){int l=need(ub);if(l>ML||ub>>62)DIE("refused: the counts need %d digits, %d are held, and the 64-bit reference ends at 2^62\n",l,ML);return l;}
// all sixteen columns
static void hop16(const u8*S,const Dg*in,Dg*o,const Ed*ed,const int*eb){int L=in->L;o->ub=in->ub*maxabs;o->L=fit(o->ub);V any[ML]={{0}};const V h=_mm512_set1_epi32(128),m=_mm512_set1_epi32(255);
 for(int t=0;t<N;t+=16){const u8*a=S+(size_t)t*N;
  for(int p=0;p<L;p+=3){int n=L-p<3?L-p:3;_tile_zero(0);_tile_zero(1);_tile_zero(2);
   for(int k=0;k<N;k+=64){_tile_loadd(3,a+k*16,64);_tile_loadd(4,in->d[p]+k*16,64);_tile_dpbusd(0,3,4);if(n>1){_tile_loadd(5,in->d[p+1]+k*16,64);_tile_dpbusd(1,3,5);}if(n>2){_tile_loadd(6,in->d[p+2]+k*16,64);_tile_dpbusd(2,3,6);}}
   _tile_stored(0,acc[p],64);if(n>1)_tile_stored(1,acc[p+1],64);if(n>2)_tile_stored(2,acc[p+2],64);}
  if(eb)for(int e=eb[t/16];e<eb[t/16+1];e++){const Ed*z=ed+e;const __m128i sh=_mm_cvtsi32_si128(24-8*(z->j&3));const V dv=_mm512_set1_epi32(z->d);
   for(int l=0;l<L;l++){V x=_mm512_srai_epi32(_mm512_sll_epi32(_mm512_load_si512(in->d[l]+(z->j/4)*64),sh),24);int*c=acc[l][z->i&15];V y=_mm512_load_si512(c);_mm512_store_si512(c,_mm512_mask_add_epi32(y,z->m,y,_mm512_mullo_epi32(x,dv)));}}
  for(int g=0;g<4;g++){V c[4]={{0}},b[4];for(int l=0;l<o->L;l++){for(int r=0;r<4;r++){V x=_mm512_add_epi32(l<L?_mm512_load_si512(acc[l][g*4+r]):_mm512_setzero_si512(),c[r]);b[r]=_mm512_and_si512(x,m);c[r]=_mm512_srai_epi32(_mm512_add_epi32(x,h),8);}V y=pk4(b);any[l]=_mm512_or_si512(any[l],y);_mm512_store_si512(o->d[l]+(t/4+g)*64,y);}}}
 while(o->L>1&&!_mm512_test_epi32_mask(any[o->L-1],any[o->L-1]))o->L--;}
// one column, one world
static void hop1(const u8*S,const Dg*in,Dg*o,const Ed*ed,const int*eb){int L=in->L;o->ub=in->ub*maxabs;o->L=fit(o->ub);__m128i any[ML]={{0}};const V h=_mm512_set1_epi32(128);static int ac[ML][16]__attribute__((aligned(64)));
 for(int t=0;t<N;t+=16){const u8*a=S+(size_t)t*N;
  for(int p=0;p<L;p+=3){int n=L-p<3?L-p:3;_tile_zero(0);_tile_zero(1);_tile_zero(2);
   for(int k=0;k<N;k+=64){_tile_loadd(3,a+k*16,64);_tile_loadd(4,in->d[p]+k,4);_tile_dpbusd(0,3,4);if(n>1){_tile_loadd(5,in->d[p+1]+k,4);_tile_dpbusd(1,3,5);}if(n>2){_tile_loadd(6,in->d[p+2]+k,4);_tile_dpbusd(2,3,6);}}
   _tile_stored(0,ac[p],4);if(n>1)_tile_stored(1,ac[p+1],4);if(n>2)_tile_stored(2,ac[p+2],4);}
  if(eb)for(int e=eb[t/16];e<eb[t/16+1];e++)for(int l=0;l<L;l++)ac[l][ed[e].i&15]+=ed[e].d*(int8_t)in->d[l][ed[e].j];
  V c=_mm512_setzero_si512();for(int l=0;l<o->L;l++){V x=l<L?_mm512_add_epi32(_mm512_load_si512(ac[l]),c):c;__m128i y=_mm512_cvtepi32_epi8(x);any[l]=_mm_or_si128(any[l],y);_mm_store_si128((void*)(o->d[l]+t),y);c=_mm512_srai_epi32(_mm512_add_epi32(x,h),8);}}
 while(o->L>1&&_mm_testz_si128(any[o->L-1],any[o->L-1]))o->L--;}
// edge list, 16 worlds, 64-bit when the bound needs it
static i64*ed64[H+1]; static int*ed32[H+1]; // counters per hop, 64 or 32 bit
static void hope(int h,int*wide,__int128*ub){const i64*in=ed64[h];i64*o=ed64[h+1];const int*x=ed32[h];int*y=ed32[h+1];__int128 u=*ub*maxabs;int wi=*wide,wo=u>>31!=0;
 #define EDGES(LOADS) for(int t=0;t<N;t++){int e2=Eb2[t];(void)e2;LOADS}
 static int Eb2[N+1];{int e=0;for(int t=0;t<=N;t++){while(e<nE&&E[e].i<t)e++;Eb2[t]=e;}}
 if(!wo){for(int t=0;t<N;t++){V s=_mm512_setzero_si512();for(u32 e=ptr[t];e<ptr[t+1];e++)s=_mm512_add_epi32(s,_mm512_mullo_epi32(_mm512_load_si512(x+idx[e]*16),_mm512_set1_epi32(wt[e])));
   for(int e=Eb2[t];e<Eb2[t+1];e++)s=_mm512_mask_add_epi32(s,E[e].m,s,_mm512_mullo_epi32(_mm512_load_si512(x+E[e].j*16),_mm512_set1_epi32(E[e].d)));_mm512_store_si512(y+t*16,s);}}
 else for(int t=0;t<N;t++){V s=_mm512_setzero_si512(),z=s;
   #define LD(j,a,b) V a,b;if(wi){a=_mm512_load_si512(in+(j)*16);b=_mm512_load_si512(in+(j)*16+8);}else{const int*p=x+(j)*16;a=_mm512_cvtepi32_epi64(_mm256_load_si256((const void*)p));b=_mm512_cvtepi32_epi64(_mm256_load_si256((const void*)(p+8)));}
   for(u32 e=ptr[t];e<ptr[t+1];e++){LD(idx[e],a,b)V k=_mm512_set1_epi64(wt[e]);s=_mm512_add_epi64(s,_mm512_mullo_epi64(a,k));z=_mm512_add_epi64(z,_mm512_mullo_epi64(b,k));}
   for(int e=Eb2[t];e<Eb2[t+1];e++){LD(E[e].j,a,b)V k=_mm512_set1_epi64(E[e].d);s=_mm512_mask_add_epi64(s,E[e].m&255,s,_mm512_mullo_epi64(a,k));z=_mm512_mask_add_epi64(z,E[e].m>>8,z,_mm512_mullo_epi64(b,k));}
   _mm512_store_si512(o+t*16,s);_mm512_store_si512(o+t*16+8,z);}
 *wide=wo;*ub=u;}
static void hope1(const i64*x,i64*y,const Ed*ed,int n){for(int t=0;t<N;t++){i64 s=0;for(u32 e=ptr[t];e<ptr[t+1];e++)s+=x[idx[e]]*wt[e];y[t]=s;}for(int e=0;e<n;e++)y[ed[e].i]+=ed[e].d*x[ed[e].j];}
// planes, one world; nonnegative counts
static int hopp(const u64*in,int B,u64*o,const i64*xc,i64*c,const Ed*ed,int n,int np){
 for(int t=0;t<N;t++){V s=_mm512_setzero_si512();for(int b=B-1;b>=0;b--){V x=_mm512_setzero_si512();const u64*q=in+b*W;for(int p=np-1;p>=0;p--){const u64*a=Pp[p]+t*W;x=_mm512_add_epi64(x,x);for(int w=0;w<W;w+=8)x=_mm512_add_epi64(x,_mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512(a+w),_mm512_load_si512(q+w))));}s=_mm512_add_epi64(_mm512_add_epi64(s,s),x);}c[t]=_mm512_reduce_add_epi64(s);}
 for(int e=0;e<n;e++)c[ed[e].i]+=ed[e].d*xc[ed[e].j];
 u64 m=0;for(int t=0;t<N;t++)m|=c[t];int nb=m?64-__builtin_clzll(m):1;
 for(int g=0;g<N;g+=64)for(int b0=0;b0<nb;b0+=8){u64 y[8]__attribute__((aligned(64)));for(int i=0;i<8;i++)_mm_storel_epi64((__m128i*)&y[i],_mm512_cvtepi64_epi8(_mm512_srli_epi64(_mm512_load_si512(c+g+i*8),b0)));V v=_mm512_load_si512(y);for(int b=b0;b<b0+8&&b<nb;b++)o[b*W+g/64]=_mm512_test_epi8_mask(v,_mm512_set1_epi8((char)(1<<(b-b0))));}
 return nb;}
static i64 ref[H+1][N][R];
static int cmpe(const void*a,const void*b){const Ed*x=a,*y=b;return x->i!=y->i?x->i-y->i:x->j-y->j;}
static void index_e(void){qsort(E,nE,sizeof(Ed),cmpe);int e=0;for(int g=0;g<=N/16;g++){while(e<nE&&E[e].i<g*16)e++;Eb[g]=e;}
 for(int q=0;q<R;q++){nW[q]=0;for(int k=0;k<nE;k++)if(E[k].m>>q&1)Ew[q][nW[q]++]=E[k];int f=0;for(int g=0;g<=N/16;g++){while(f<nW[q]&&Ew[q][f].i<g*16)f++;Ebw[q][g]=f;}}}
// one world, one cell, one entry: where a world holds two entries on a cell they become their sum
static int merge(void){qsort(E,nE,sizeof(Ed),cmpe);int n=nE,made=0;for(int a=0,b;a<n;a=b){for(b=a+1;b<n&&E[b].i==E[a].i&&E[b].j==E[a].j;b++);if(b-a>1)for(int q=0;q<R;q++){int k=0,d=0;for(int e=a;e<b;e++)if(E[e].m>>q&1)k++,d+=E[e].d;if(k>1){for(int e=a;e<b;e++)E[e].m&=~(1<<q);if(d)E[nE++]=(Ed){E[a].i,E[a].j,d,1<<q};made++;}}}
 int k=0;for(int e=0;e<nE;e++)if(E[e].m)E[k++]=E[e];nE=k;return made;}
static void stage(void){for(int t=0;t<N;t++)for(int k=0;k<N;k+=64)_mm512_store_si512(St+AT(t,k),_mm512_load_si512(A[t]+k));}
static void edges(void){u32 e=0;for(int t=0;t<N;t++){ptr[t]=e;for(int j=0;j<N;j++)if(A[t][j]){idx[e]=j;wt[e++]=A[t][j];}}ptr[N]=e;}
static void planes(void){memset(Pp,0,sizeof Pp);for(int t=0;t<N;t++)for(int j=0;j<N;j++)for(int p=0;p<3;p++)Pp[p][t*W+j/64]|=(u64)(A[t][j]>>p&1)<<(j&63);}
static void build(double occ,int mult){for(int t=0;t<N;t++)for(int j=0;j<N;j++)A[t][j]=ru()<occ?1+rnd()%mult:0;stage();edges();planes();}
// what the arithmetic assumes. NULL when it holds.
static const char*admit(void){static char why[160];
 for(int q=0;q<R;q++)for(int k=0;k<nW[q];k++){const Ed*z=Ew[q]+k;if(k&&z[-1].i==z->i&&z[-1].j==z->j){sprintf(why,"world %d changes (%d,%d) twice",q,z->i,z->j);return why;}
  int v=A[z->i][z->j]+z->d;if(v<0||v>255){sprintf(why,"world %d leaves multiplicity %d at (%d,%d)",q,v,z->i,z->j);return why;}}
 // largest possible digit sum: the shared row, then every change of a world at full size, then the carry
 static i64 add[R];for(int t=0;t<N;t++){i64 s=0,b=0;for(int j=0;j<N;j++)s+=A[t][j];memset(add,0,sizeof add);for(int e=Eb[t/16];e<Eb[t/16+1];e++)if(E[e].i==t)for(int q=0;q<R;q++)if(E[e].m>>q&1)add[q]+=abs(E[e].d);for(int q=0;q<R;q++)if(add[q]>b)b=add[q];
  if((s+b)*128+(1<<24)>INT32_MAX){sprintf(why,"row %d can overflow a 32-bit digit sum",t);return why;}}
 return 0;}
static void rowbound(void){{const char*w=admit();if(w)DIE("refused: %s\n",w);}maxabs=0;for(int t=0;t<N;t++){i64 s=0;for(int j=0;j<N;j++)s+=A[t][j];static i64 add[R];memset(add,0,sizeof add);for(int e=Eb[t/16];e<Eb[t/16+1];e++)if(E[e].i==t&&E[e].d>0)for(int q=0;q<R;q++)if(E[e].m>>q&1)add[q]+=E[e].d;i64 b=0;for(int q=0;q<R;q++)if(add[q]>b)b=add[q];if(s+b>maxabs)maxabs=s+b;}}
// shared: how many worlds each edit belongs to. Half withdraw one occurrence, the rest add one or withdraw all.
static void mkedits(int m,int same){static u8*used;if(!used)used=al(R*N*N);memset(used,0,R*N*N);nE=0;int groups=same?1:R;
 for(int g=0;g<groups;g++)for(int k=0;k<m;){int i=rnd()%N,j;if(ptr[i+1]==ptr[i])continue;int kind=rnd()%4;if(kind==3)j=rnd()%N;else j=idx[ptr[i]+rnd()%(ptr[i+1]-ptr[i])];if(used[(size_t)(g*N+i)*N+j])continue;used[(size_t)(g*N+i)*N+j]=1;
  E[nE++]=(Ed){i,j,kind==3?1:kind==2?-A[i][j]:-1,same?0xFFFF:1<<g};k++;}
 index_e();rowbound();}
// Reference: each world's own matrix is written out in full, then plain scalar 64-bit steps with overflow checks.
// Shares no code and no decomposition with the paths under test.
static int Pm[N][N]; static void (*make)(int q)=0; static i64 (*post)(i64)=0;
static void own(int q){for(int t=0;t<N;t++)for(int j=0;j<N;j++)Pm[t][j]=A[t][j];for(int e=0;e<nE;e++)if(E[e].m>>q&1)Pm[E[e].i][E[e].j]+=E[e].d;}
static void reference(void){static i64 x[N],y[N];for(int q=0;q<R;q++){(make?make:own)(q);for(int t=0;t<N;t++)x[t]=ref[0][t][q];
 for(int h=1;h<=H;h++){for(int t=0;t<N;t++){i64 s=0;for(int j=0;j<N;j++)if(Pm[t][j]){i64 p;if(__builtin_mul_overflow((i64)Pm[t][j],x[j],&p)||__builtin_add_overflow(s,p,&s))DIE("reference overflow\n");}y[t]=post?post(s):s;}
  memcpy(x,y,sizeof x);for(int t=0;t<N;t++)ref[h][t][q]=y[t];}}}
static Dg D[H+1],D1[R][H+1]; static i64*x1[H+1]; static u64*pl[H+1];
static void put(int sg){for(int t=0;t<N;t++)for(int q=0;q<R;q++){int v=sg?(int)(rnd()%3)-1:q?ref[0][t][0]:rnd()&1;ref[0][t][q]=v;D[0].d[0][(t/4)*64+q*4+(t&3)]=v;D1[q][0].d[0][t]=v;ed32[0][t*16+q]=v;}
 memset(pl[0],0,W*8);for(int t=0;t<N;t++){x1[0][t]=ref[0][t][0];if(!sg)pl[0][t/64]|=(u64)ref[0][t][0]<<(t&63);}D[0].L=1;D[0].ub=1;for(int q=0;q<R;q++){D1[q][0].L=1;D1[q][0].ub=1;}}
static void ck16(const char*n,int h){for(int t=0;t<N;t++)for(int q=0;q<R;q++){i64 v=0;for(int l=D[h].L-1;l>=0;l--)v=v*256+(int8_t)D[h].d[l][(t/4)*64+q*4+(t&3)];if(v!=ref[h][t][q])DIE("%s wrong at hop %d\n",n,h);}}
static void ck1(const char*n,int q,int h){for(int t=0;t<N;t++){i64 v=0;for(int l=D1[q][h].L-1;l>=0;l--)v=v*256+(int8_t)D1[q][h].d[l][t];if(v!=ref[h][t][q])DIE("%s wrong at hop %d\n",n,h);}}
static void c16(const Ed*e,const int*b){for(int h=0;h<H;h++)hop16(St,&D[h],&D[h+1],e,b);}
static void c1(const u8*S,int q,int e){for(int h=0;h<H;h++)hop1(S,&D1[q][h],&D1[q][h+1],e?Ew[q]:0,e?Ebw[q]:0);}
static int ew;static void ce(void){int w=0;__int128 u=1;for(int h=0;h<H;h++)hope(h,&w,&u);ew=w;}
static void ce1(int q){for(int h=0;h<H;h++)hope1(x1[h],x1[h+1],Ew[q],nW[q]);}
static int pb[H+1];static void cp1(int q,int np){pb[0]=1;for(int h=0;h<H;h++)pb[h+1]=hopp(pl[h],pb[h],pl[h+1],x1[h],x1[h+1],Ew[q],nW[q],np);}
static void ckx(const char*n,int q){for(int h=1;h<=H;h++)for(int t=0;t<N;t++)if(x1[h][t]!=ref[h][t][q])DIE("%s wrong at hop %d\n",n,h);}
static void clones(void){for(int q=0;q<R;q++){memcpy(Cl+(size_t)q*N*N,St,N*N);for(int e=0;e<nW[q];e++)Cl[(size_t)q*N*N+AT(Ew[q][e].i,Ew[q][e].j)]+=Ew[q][e].d;}}
static void indep(void){for(int q=0;q<R;q++)c1(Cl+(size_t)q*N*N,q,0);}
static void point(double occ,int mult,int m,int same,int reps){mkedits(m,same);put(0);reference();int np=mult>3?3:mult>1?2:1;
 double b[8];for(int i=0;i<8;i++)b[i]=1e30;
 cfg(16);for(int r=0;r<reps;r++)T(b[0],c16(E,Eb));for(int h=1;h<=H;h++)ck16("shared",h);
 cfg(1);for(int r=0;r<3;r++)T(b[1],clones());for(int r=0;r<reps;r++)T(b[2],indep());for(int q=0;q<R;q++)for(int h=1;h<=H;h++)ck1("private copies",q,h);
 for(int q=0;q<R;q+=5){for(int r=0;r<reps;r++)T(b[3],c1(St,q,1));for(int h=1;h<=H;h++)ck1("one world",q,h);}
 _tile_release();
 for(int r=0;r<reps;r++)T(b[4],ce());for(int t=0;t<N;t++)for(int q=0;q<R;q++)if((ew?ed64[H][t*16+q]:ed32[H][t*16+q])!=ref[H][t][q])DIE("edges wrong\n");
 for(int q=0;q<R;q+=5){for(int r=0;r<reps;r++)T(b[5],ce1(q));ckx("one world, edges",q);for(int r=0;r<reps;r++)T(b[6],cp1(q,np));ckx("one world, planes",q);}
 printf("%5.0f%% x1-%d %7d%s | %8.1f %8.1f (+%6.1f) | %8.1f || %7.1f %8.1f %8.1f\n",100*occ,mult,m,same?"s":" ",b[0]/1e3,b[2]/1e3,b[1]/1e3,b[4]/1e3,b[3]/1e3,b[6]/1e3,b[5]/1e3);fflush(stdout);}
// worlds as subsets of M edits: columns hold causes, not worlds
static void causes(double occ){enum{M=16};nE=0;while(nE<M){int i=rnd()%N,j=rnd()%N;int seen=0;for(int e=0;e<nE;e++)seen|=E[e].i==i&&E[e].j==j;if(!A[i][j]||seen)continue;E[nE++]=(Ed){i,j,-1,0xFFFF};}index_e();rowbound();
 static i64 base[H+1][N],up[H+1][N],K[H][M][M];i64 tot=0;put(0);
 double t0=now();cfg(16);// column e holds row e_i; hop k gives A^k e_i, read at e'_j
 Dg*d=D;memset(d[0].d[0],0,N*16);for(int e=0;e<M;e++)d[0].d[0][(E[e].i/4)*64+e*4+(E[e].i&3)]=1;
 for(int k=0;k<H-1;k++){for(int e=0;e<M;e++)for(int f=0;f<M;f++){i64 v=0;for(int l=d[k].L-1;l>=0;l--)v=v*256+(int8_t)d[k].d[l][(E[f].j/4)*64+e*4+(E[f].j&3)];K[k][f][e]=v;}if(k<H-2)hop16(St,&d[k],&d[k+1],0,0);}
 for(int t=0;t<N;t++){base[0][t]=ref[0][t][0];up[0][t]=1;}
 for(int h=0;h<H;h++){hope1(base[h],base[h+1],0,0);memset(up[h+1],0,sizeof up[0]);for(int t=0;t<N;t++)for(u32 e=ptr[t];e<ptr[t+1];e++)up[h+1][idx[e]]+=up[h][t]*wt[e];}
 for(int t=0;t<N;t++)tot+=base[H][t];double prep=now()-t0;
 static i64 out[65536];double t1=now();
 for(int w=0;w<65536;w++){i64 c[H][M],r=tot;for(int k=0;k<H;k++)for(int m=w;m;m&=m-1){int f=__builtin_ctz(m);i64 v=base[k][E[f].j];for(int s=0;s<k;s++)for(int n=w;n;n&=n-1){int e=__builtin_ctz(n);v-=K[k-1-s][f][e]*c[s][e];}c[k][f]=v;r-=up[H-1-k][E[f].i]*v;}out[w]=r;}
 double ev=(now()-t1)/65536;
 // check 16 x 64 random worlds with the full chain
 static i64 r0[N];for(int t=0;t<N;t++)r0[t]=ref[0][t][0];int bad=0,n=0;static Ed keep[M];memcpy(keep,E,sizeof keep);
 double full=1e30;for(int rep=0;rep<64;rep++){u16 w[R];for(int q=0;q<R;q++)w[q]=rep?rnd():(q?1<<(q-1)|0x8000:0);for(int e=0;e<M;e++){keep[e].m=0;for(int q=0;q<R;q++)keep[e].m|=(w[q]>>e&1)<<q;}memcpy(E,keep,sizeof keep);index_e();for(int t=0;t<N;t++)for(int q=0;q<R;q++){ref[0][t][q]=r0[t];D[0].d[0][(t/4)*64+q*4+(t&3)]=r0[t];}D[0].L=1;D[0].ub=1;reference();T(full,c16(E,Eb));ck16("subset worlds",H);
  for(int q=0;q<R;q++){i64 s=0;for(int t=0;t<N;t++)s+=ref[H][t][q];n++;bad+=s!=out[w[q]];}}
 if(bad)DIE("%d of %d subset worlds wrong\n",bad,n);
 printf("%3.0f%% occupied: preparation %.1f us, then %.2f us per world for one total; 16-world chain %.1f us; %d of %d checked worlds wrong\n",100*occ,prep/1e3,ev/1e3,full/1e3,bad,n);}
#ifndef NOMAIN
int main(void){if(syscall(SYS_arch_prctl,0x1023,18))DIE("no AMX\n");St=al(N*N);Cl=al((size_t)R*N*N);idx=al(N*N*4);wt=al(N*N);E=al(sizeof(Ed)*R*70000);for(int q=0;q<R;q++)Ew[q]=al(sizeof(Ed)*70000);
 for(int h=0;h<=H;h++){for(int l=0;l<ML;l++){D[h].d[l]=al(N*16);for(int q=0;q<R;q++)D1[q][h].d[l]=al(N);}ed64[h]=al(N*128);ed32[h]=al(N*64);x1[h]=al(N*8);pl[h]=al(64*W*8);}
 printf("1,024 ids, 4 hops, us. Sixteen worlds: shared AMX+corrections | private copies AMX (+making them) | shared edge list+corrections || one world alone: AMX, planes, edge list\noccup mult  edits/world ('s': the same edits in every world)\n");
 double oc[]={.01,.1,.5};int ms[]={0,1,16,64,256,1024,4096,16384};
 for(int mu=4;mu;mu=mu==4?1:0)for(int o=0;o<3;o++){build(oc[o],mu);int nz=ptr[N];for(int i=0;i<8;i++)if(ms[i]<nz/3)point(oc[o],mu,ms[i],0,20);if(256<nz/3)point(oc[o],mu,256,1,20);}
 // signed start
 build(.5,4);mkedits(64,0);put(1);reference();cfg(16);c16(E,Eb);for(int h=1;h<=H;h++)ck16("signed",h);
 // negative controls
 {put(0);reference();c16(E,Eb);for(int h=1;h<=H;h++)ck16("again",h);
  for(int h=0;h<H;h++)hop16(St,&D[h],&D[h+1],h?0:E,h?0:Eb);int w=0;for(int t=0;t<N;t++)for(int q=0;q<R;q++){i64 v=0;for(int l=D[H].L-1;l>=0;l--)v=v*256+(int8_t)D[H].d[l][(t/4)*64+q*4+(t&3)];w+=v!=ref[H][t][q];}
  printf("\ncorrection on the first hop only: %d of %d counts wrong\n",w,N*R);
  static Ed k[4096];int n=nE,rep1=0;for(int e=0;e<n;e++){k[e]=E[e];int a=A[E[e].i][E[e].j];int after=a+E[e].d;rep1+=a>1&&after>0&&E[e].d<0;E[e].d=(after>0)-(a>0);}// presence-only view of the change
  for(int h=0;h<H;h++)hop16(St,&D[h],&D[h+1],E,Eb);w=0;for(int t=0;t<N;t++)for(int q=0;q<R;q++){i64 v=0;for(int l=D[H].L-1;l>=0;l--)v=v*256+(int8_t)D[H].d[l][(t/4)*64+q*4+(t&3)];w+=v!=ref[H][t][q];}
  printf("change seen as presence only: %d of %d wrong (%d of %d edits leave the presence unchanged)\n",w,N*R,rep1,n);memcpy(E,k,sizeof(Ed)*n);index_e();}
 // accepting a world
 {build(.1,4);mkedits(256,0);double a=1e30,b=1e30,c=1e30;for(int r=0;r<9;r++){T(a,for(int e=0;e<nW[3];e++)St[AT(Ew[3][e].i,Ew[3][e].j)]+=Ew[3][e].d);for(int e=0;e<nW[3];e++)St[AT(Ew[3][e].i,Ew[3][e].j)]-=Ew[3][e].d;T(b,stage());T(c,edges());}
  // world 3 becomes main; the others keep their own meaning through the reverse edit, one masked entry each
  put(0);reference();for(int e=0;e<nW[3];e++)St[AT(Ew[3][e].i,Ew[3][e].j)]+=Ew[3][e].d;static Ed n[70000],w3[70000];int k=0,nW3=nW[3];memcpy(w3,Ew[3],sizeof(Ed)*nW3);for(int e=0;e<nE;e++){Ed z=E[e];if(z.m==1<<3){z.d=-z.d;z.m=0xFFFF^(1<<3);}n[k++]=z;}memcpy(E,n,sizeof(Ed)*k);nE=k;int both=merge();index_e();for(int e=0;e<nW3;e++)A[w3[e].i][w3[e].j]+=w3[e].d;rowbound();cfg(16);double f=1e30;for(int r=0;r<20;r++)T(f,c16(E,Eb));for(int h=1;h<=H;h++)ck16("after accept",h);
  printf("\naccepting 256 edits: %.2f us in the staged bytes; full restaging %.1f us; rebuilding the edge list %.1f us; all 16 worlds exact afterwards (%d overlapping entries merged), chain %.1f us\n",a/1e3,b/1e3,c/1e3,both,f/1e3);}
 printf("\nworlds as subsets of 16 edits, consumer = one total over all ids\n");for(int o=0;o<3;o++){build(oc[o],4);causes(oc[o]);}
 printf("\nall compared outputs equal the 64-bit reference\n");}
#endif
