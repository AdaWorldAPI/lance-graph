// Timing with median and quartiles, input and output conversion included. Every timed output is checked once.
// gcc -O3 -march=sapphirerapids worlds_time.c -o worlds_time && ./worlds_time 0.1 > time_10.csv
#define NOMAIN2
#include "worlds_check.c"
static i64 X[N][R]__attribute__((aligned(64))),Y[N][R]__attribute__((aligned(64))),y1[N]__attribute__((aligned(64)));
static void pack16(void){V mx=_mm512_setzero_si512();for(int t=0;t<N;t++)for(int z=0;z<2;z++)mx=_mm512_max_epi64(mx,_mm512_abs_epi64(_mm512_load_si512(&X[t][z*8])));i64 m=_mm512_reduce_max_epi64(mx);Dg*d=&D[0];d->ub=m;d->L=fit(m);const V k=_mm512_set1_epi64(255),h=_mm512_set1_epi64(128);
 for(int g=0;g<N/4;g++){V v[4][2];for(int r=0;r<4;r++)for(int z=0;z<2;z++)v[r][z]=_mm512_load_si512(&X[g*4+r][z*8]);for(int l=0;l<d->L;l++){V b[4];for(int r=0;r<4;r++){b[r]=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(_mm512_and_si512(v[r][0],k))),_mm512_cvtepi64_epi32(_mm512_and_si512(v[r][1],k)),1);for(int z=0;z<2;z++)v[r][z]=_mm512_srai_epi64(_mm512_add_epi64(v[r][z],h),8);}_mm512_store_si512(d->d[l]+g*64,pk4(b));}}}
static void unpack16(void){Dg*d=&D[H];for(int g=0;g<N/4;g++){V v[4][2];memset(v,0,sizeof v);for(int l=d->L-1;l>=0;l--){V w=_mm512_load_si512(d->d[l]+g*64);for(int r=0;r<4;r++){V x=_mm512_srai_epi32(_mm512_sll_epi32(w,_mm_cvtsi32_si128(24-8*r)),24);v[r][0]=_mm512_add_epi64(_mm512_slli_epi64(v[r][0],8),_mm512_cvtepi32_epi64(_mm512_castsi512_si256(x)));v[r][1]=_mm512_add_epi64(_mm512_slli_epi64(v[r][1],8),_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(x,1)));}}for(int r=0;r<4;r++)for(int z=0;z<2;z++)_mm512_store_si512(&Y[g*4+r][z*8],v[r][z]);}}
static void amx16(void){cfg(16);pack16();c16(E,Eb);unpack16();_tile_release();}
static void amx1(const u8*S,int q,int e){cfg(1);for(int t=0;t<N;t++)D1[q][0].d[0][t]=(u8)X[t][q];D1[q][0].L=1;D1[q][0].ub=1;c1(S,q,e);const Dg*d=&D1[q][H];for(int t=0;t<N;t+=8){V v=_mm512_setzero_si512();for(int l=d->L-1;l>=0;l--)v=_mm512_add_epi64(_mm512_slli_epi64(v,8),_mm512_cvtepi8_epi64(_mm_loadl_epi64((void*)(d->d[l]+t))));_mm512_store_si512(y1+t,v);}_tile_release();}
static void list16(void){for(int t=0;t<N;t++)for(int z=0;z<2;z++)_mm256_store_si256((void*)((int*)ed64[0]+t*16+z*8),_mm512_cvtepi64_epi32(_mm512_load_si512(&X[t][z*8])));ce();for(int t=0;t<N;t++)for(int z=0;z<2;z++)_mm512_store_si512(&Y[t][z*8],ew?_mm512_load_si512(ed64[H]+t*16+z*8):_mm512_cvtepi32_epi64(_mm256_load_si256((void*)((int*)ed64[H]+t*16+z*8))));}
static void list1(int q){for(int t=0;t<N;t++)x1[0][t]=X[t][q];ce1(q);memcpy(y1,x1[H],sizeof y1);}
static int NP;static void plane1(int q){memset(pl[0],0,W*8);for(int t=0;t<N;t++){x1[0][t]=X[t][q];pl[0][t/64]|=(u64)X[t][q]<<(t&63);}cp1(q,NP);memcpy(y1,x1[H],sizeof y1);}
static void privates(void){for(int q=0;q<R;q++)amx1(Cl+(size_t)q*N*N,q,0);} static void shared1(void){for(int q=0;q<R;q++)amx1(St,q,1);}
static void lists1(void){for(int q=0;q<R;q++)list1(q);}
static void y16(const char*n){for(int t=0;t<N;t++)for(int q=0;q<R;q++)if(Y[t][q]!=ref[H][t][q])DIE("%s wrong\n",n);} static void y01(const char*n,int q){for(int t=0;t<N;t++)if(y1[t]!=ref[H][t][q])DIE("%s wrong\n",n);}
static int cd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x>y?1:x<y?-1:0;}
#define K 31
static void bench(const char*w){static double t[10][K];reference();for(int a=0;a<N;a++)for(int q=0;q<R;q++)X[a][q]=ref[0][a][q];NP=1;for(int a=0;a<N;a++)for(int j=0;j<N;j++){int b=A[a][j]?32-__builtin_clz(A[a][j]):0;if(b>NP)NP=b;}
 const char*nm[]={"AMX - 16 worlds in one pass","edge list - 16 worlds in one pass","16 private copies - AMX","making the 16 copies","16 runs on the shared matrix - AMX","16 runs on the shared edge list","one world alone - AMX","one world alone - edge list","one world alone - planes"};int n=NP<=3?9:8;
 clones();amx16();y16("a");list16();y16("b");for(int q=0;q<R;q++){amx1(Cl+(size_t)q*N*N,q,0);y01("c",q);amx1(St,q,1);y01("d",q);list1(q);y01("e",q);if(n==9){plane1(q);y01("f",q);}}
 for(int k=0;k<K;k++){int q=k%R;double a=now(),b;
  #define S(i,c) a=now();c;b=now();t[i][k]=(b-a)/1e3;
  S(0,amx16())S(1,list16())S(2,privates())S(3,clones())S(4,shared1())S(5,lists1())S(6,amx1(St,q,1))S(7,list1(q))if(n==9){S(8,plane1(q))}}
 for(int i=0;i<n;i++){printf("%s,%s",w,nm[i]);double c[K];memcpy(c,t[i],sizeof c);qsort(c,K,8,cd);printf(",%.1f,%.1f,%.1f,%.1f,%.1f",c[K/2],c[K/4],c[3*K/4],c[0],c[K-1]);for(int k=0;k<K;k++)printf(",%.1f",t[i][k]);printf("\n");}fflush(stdout);}
int main(int c,char**v){init();printf("case,path,median_us,q1_us,q3_us,min_us,max_us,raw_us x%d\n",K);
 if(c>1&&v[1][0]=='r'){for(int z=0;z<2;z++){fflush(stdout);int o=dup(1);dup2(2,1);load("real_worlds.txt",z?'S':'E');fflush(stdout);dup2(o,1);close(o);bench(z?"real map: one file withdrawn per world":"real map: 16 successive states");}return 0;}
 double occ=c>1?atof(v[1]):.1;int ms[]={0,64,256,1024,4096};build(occ,4);for(int k=0;k<5;k++)if(ms[k]<(int)ptr[N]/3){mkedits(ms[k],0);put(0);for(int t=0;t<N;t++)for(int q=0;q<R;q++)ref[0][t][q]=ref[0][t][0];char b[80];sprintf(b,"%.0f%% present; %d changes per world",100*occ,ms[k]);bench(b);}}
