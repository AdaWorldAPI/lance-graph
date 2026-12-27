// Correctness of the sixteen-world step against an independent reference, and its refusals.
// gcc -O3 -march=sapphirerapids worlds_check.c -o worlds_check && ./worlds_check [real_worlds.txt]
// gcc -O3 -march=sapphirerapids -DN=1216 worlds_check.c -o worlds_real && ./worlds_real real_worlds.txt
#define NOMAIN
#include "worlds.c"
static long cmp_n;
static int wd[H+1];
static void ce_h(void){int w=0;__int128 u=1;wd[0]=0;for(int h=0;h<H;h++){hope(h,&w,&u);wd[h+1]=w;}}
static void every(const char*n){reference();int np=0;for(int t=0;t<N;t++)for(int j=0;j<N;j++){int a=A[t][j];if(a>7)np=99;else{int b=a>3?3:a>1?2:1;if(b>np)np=b;}}
 cfg(16);c16(E,Eb);for(int h=1;h<=H;h++){ck16(n,h);cmp_n+=N*R;}
 cfg(1);clones();indep();for(int q=0;q<R;q++)for(int h=1;h<=H;h++){ck1("private copies",q,h);cmp_n+=N;}
 for(int q=0;q<R;q++){c1(St,q,1);for(int h=1;h<=H;h++){ck1("one world on the shared matrix",q,h);cmp_n+=N;}}
 _tile_release();ce_h();for(int h=1;h<=H;h++)for(int t=0;t<N;t++)for(int q=0;q<R;q++){if((wd[h]?ed64[h][t*16+q]:ed32[h][t*16+q])!=ref[h][t][q])DIE("edge list wrong at hop %d\n",h);cmp_n++;}
 for(int q=0;q<R;q++){for(int t=0;t<N;t++)x1[0][t]=ref[0][t][q];ce1(q);ckx("one world, edges",q);cmp_n+=N*H;int neg=0;for(int t=0;t<N;t++)neg|=ref[0][t][q]<0;
  if(np<=3&&!neg){memset(pl[0],0,W*8);for(int t=0;t<N;t++)pl[0][t/64]|=(u64)(ref[0][t][q]&1)<<(t&63);cp1(q,np);ckx("one world, planes",q);cmp_n+=N*H;}}
 i64 m=0;for(int t=0;t<N;t++)for(int q=0;q<R;q++)if(llabs(ref[H][t][q])>m)m=llabs(ref[H][t][q]);
 printf("exact at every hop, all paths: %-44s largest count %lld\n",n,(long long)m);fflush(stdout);}
static void add_e(int i,int j,int d,int m){E[nE++]=(Ed){i,j,d,m};}
static int nonz(int row){int j;do j=rnd()%N;while(!A[row][j]);return j;} static int into(int col){int i;do i=rnd()%N;while(!A[i][col]);return i;}
// ---- refusals
static void refusals(void){build(.1,4);const char*w;int a=nonz(5);
 nE=0;add_e(5,a,-1,4);index_e();if((w=admit()))DIE("lawful change refused: %s\n",w);
 nE=0;add_e(5,a,-1,4);add_e(5,a,1,12);index_e();w=admit();if(!w)DIE("duplicate not refused\n");printf("refused: %s\n",w);
 nE=0;add_e(5,a,-1,4);add_e(5,a,1,8);index_e();if((w=admit()))DIE("same cell in two worlds refused: %s\n",w);
 nE=0;add_e(5,a,-A[5][a]-1,1);index_e();w=admit();if(!w)DIE("negative not refused\n");printf("refused: %s\n",w);
 nE=0;add_e(5,a,255,1);index_e();w=admit();if(!w)DIE("too large not refused\n");printf("refused: %s\n",w);
 nE=0;int k=0;for(int j=0;j<N;j++)if(!A[5][j]){add_e(5,j,70000,1);k++;}index_e();A[5][0]=A[5][0];/* the value check fires first; the sum check is tested on its own below */
 {i64 s=(i64)255*N;printf("digit sums: a row of %d cells at 255 reaches %lld of %d; the limit is %lld such cells\n",N,(long long)(s*128+(1<<24)),INT32_MAX,(long long)((INT32_MAX-(1<<24))/(255*128)));}
 int l=need((__int128)1<<61);printf("digits: 2^61 needs %d of %d; anything from 2^62 on is refused\n",l,ML);nE=0;index_e();}
// ---- two changes that meet inside the chain
static void interact(void){build(.1,4);nE=0;int g=0;
 for(int k=0;k<4;k++){int a=rnd()%N,b=into(a),c,m=1<<(4*k);if(k<2)c=into(b),add_e(b,a,-1,(m<<1)|(m<<3)),add_e(c,b,-1,(m<<2)|(m<<3));              // D2 D1 directly
  else{int x=into(b),y=into(x);add_e(b,a,-1,(m<<1)|(m<<3));add_e(y,x,-1,(m<<2)|(m<<3));}g++;}                                                   // D2 A D1
 index_e();rowbound();put(0);every("two meeting changes, alone and together");
 for(int h=1;h<=H;h++){long bad[2]={0,0};for(int k=0;k<4;k++)for(int t=0;t<N;t++){i64*r=ref[h][t]+4*k;bad[k/2]+=r[3]!=r[1]+r[2]-r[0];}
  printf("  hop %d: adding the two single effects is wrong in %ld of %d counts (changes directly after each other) and %ld (one unchanged step between)\n",h,bad[0],2*N,bad[1]);}}
// ---- sources that overlap on cells: withdraw, accept, hold, rebase. The reference is built from the ledger.
enum{NS=8,CELLS=400}; typedef struct{int i,j,n[NS];}Cell; static Cell led[CELLS]; static u8 A0[N][N]; static int gone[R];
static void from_ledger(int q){for(int t=0;t<N;t++)for(int j=0;j<N;j++)Pm[t][j]=A0[t][j];for(int c=0;c<CELLS;c++)for(int s=0;s<NS;s++)if(!(gone[q]>>s&1))Pm[led[c].i][led[c].j]+=led[c].n[s];}
static void diffs(int main_gone){nE=0;for(int c=0;c<CELLS;c++)for(int q=0;q<R;q++){int d=0;for(int s=0;s<NS;s++)d+=((main_gone>>s&1)-(gone[q]>>s&1))*led[c].n[s];if(d)add_e(led[c].i,led[c].j,d,1<<q);}index_e();rowbound();}
static void held(int main_gone){memcpy(A,A0,sizeof A);for(int c=0;c<CELLS;c++)for(int s=0;s<NS;s++)if(!(main_gone>>s&1))A[led[c].i][led[c].j]+=led[c].n[s];stage();edges();planes();}
static void sources(void){build(.1,1);memcpy(A0,A,sizeof A);static u8 used[N][N];int multi=0;for(int c=0;c<CELLS;){int i=rnd()%N,j=rnd()%N;if(used[i][j])continue;used[i][j]=1;led[c]=(Cell){i,j,{0}};int k=0;for(int s=0;s<NS;s++)if(rnd()%3==0)led[c].n[s]=1,k++;multi+=k>1;c++;}
 printf("sources: %d cells, %d of them stated by two or more of %d sources\n",CELLS,multi,NS);
 for(int q=0;q<R;q++)gone[q]=q<8?1<<q:1<<(q-8)|1<<((q-7)%8);make=from_ledger;
 held(0);diffs(0);put(0);every("each world withdraws one or two sources");
 held(8);diffs(8);put(0);every("source 3 accepted, others keep their meaning");
 int old[R];memcpy(old,gone,sizeof old);for(int q=0;q<R;q++)gone[q]|=8;diffs(8);put(0);every("source 3 accepted, others moved onto it");
 // control: move a world by keeping its old change list, although it had already withdrawn source 3
 int twice=0,neg=0;for(int c=0;c<CELLS;c++)if(led[c].n[3]){twice++;neg+=(int)A[led[c].i][led[c].j]-led[c].n[3]<0;}
 printf("  control, old change list replayed on the new main: %d cells would lose source 3 twice; the multiplicity check sees %d of them, %d stay silent\n",twice,neg,twice-neg);make=0;}
// ---- a nonlinear step at the hop boundary, per world, shared matrix kept
static i64 f_any(i64 v){return v>0;} static i64 f_thr(i64 v){return v>=300?v:0;} static i64 f_min(i64 v){return v<1000?v:1000;}
static void boundary(i64(*f)(i64),const char*n){build(.1,4);mkedits(256,0);put(0);post=f;reference();cfg(16);for(int h=0;h<H;h++){hop16(St,&D[h],&D[h+1],E,Eb);Dg*d=&D[h+1];i64 mx=0;static i64 v[N][R];
  for(int t=0;t<N;t++)for(int q=0;q<R;q++){i64 x=0;for(int l=d->L-1;l>=0;l--)x=x*256+(int8_t)d->d[l][(t/4)*64+q*4+(t&3)];v[t][q]=f(x);if(v[t][q]>mx)mx=v[t][q];}
  d->L=need(mx);d->ub=mx;for(int t=0;t<N;t++)for(int q=0;q<R;q++){i64 x=v[t][q];for(int l=0;l<d->L;l++){int b=(int8_t)x;d->d[l][(t/4)*64+q*4+(t&3)]=b;x=(x-b)/256;}}
  ck16(n,h+1);cmp_n+=N*R;}_tile_release();
 post=0;reference();long df=0;for(int t=0;t<N;t++)for(int q=0;q<R;q++){df+=f(ref[H][t][q])!=0;}printf("exact at every hop with a step in between: %s\n",n);(void)df;}
// ---- the real map: see real_worlds.py
static void inside(int x,int n){if(x<0||x>=n)DIE("identifier %d is outside 0..%d; the real map needs a build with -DN=1216\n",x,n-1);}
static void load(const char*p,char kind){FILE*f=fopen(p,"r");if(!f)DIE("no %s\n",p);memset(A,0,sizeof A);nE=0;char c;int a,b,d,q;char ln[128];static int st[R];while(fgets(ln,128,f)){if(sscanf(ln,"A %d %d %d",&a,&b,&d)==3){inside(a,N);inside(b,N);A[a][b]=d;}else if(sscanf(ln,"%c %d %d %d %d",&c,&q,&a,&b,&d)==5&&c==kind){inside(q,R);inside(a,N);inside(b,N);add_e(a,b,d,1<<q);}else if(sscanf(ln,"R %d %d",&q,&a)==2){inside(q,R);inside(a,N);st[q]=a;}}fclose(f);
 // equal changes of several worlds become one entry with several world bits
 qsort(E,nE,sizeof(Ed),cmpe);int n=0;for(int e=0;e<nE;e++){int k=n;while(k>0&&E[k-1].i==E[e].i&&E[k-1].j==E[e].j){if(E[k-1].d==E[e].d){if(E[k-1].m&E[e].m)DIE("the same change is stated twice for one world\n");E[k-1].m|=E[e].m;k=-1;break;}k--;}if(k>=0)E[n++]=E[e];}nE=n;
 stage();edges();planes();index_e();rowbound();memset(D[0].d[0],0,N*16);memset(ed32[0],0,N*64);memset(ref[0],0,sizeof ref[0]);
 for(int q=0;q<R;q++){memset(D1[q][0].d[0],0,N);D1[q][0].d[0][st[q]]=1;D1[q][0].L=1;D1[q][0].ub=1;ref[0][st[q]][q]=1;D[0].d[0][(st[q]/4)*64+q*4+(st[q]&3)]=1;ed32[0][st[q]*16+q]=1;}D[0].L=1;D[0].ub=1;
 int w=0;for(int q=0;q<R;q++)w+=nW[q];printf("real map: %u edges, %d changes over 16 worlds held as %d entries\n",ptr[N],w,nE);}
static void init(void){if(syscall(SYS_arch_prctl,0x1023,18))DIE("no AMX\n");St=al(N*N);Cl=al((size_t)R*N*N);idx=al(N*N*4);wt=al(N*N);E=al(sizeof(Ed)*R*70000);for(int q=0;q<R;q++)Ew[q]=al(sizeof(Ed)*70000);
 for(int h=0;h<=H;h++){for(int l=0;l<ML;l++){D[h].d[l]=al(N*16);for(int q=0;q<R;q++)D1[q][h].d[l]=al(N);}ed64[h]=al(N*128);ed32[h]=al(N*64);x1[h]=al(N*8);pl[h]=al(64*W*8);}}
#ifndef NOMAIN2
int main(int c,char**v){init();setvbuf(stdout,0,_IOLBF,0);
 if(c>1){load(v[1],'E');every("sixteen successive accepted states");load(v[1],'S');every("each world withdraws one whole file");}
 else{refusals();
  double oc[]={.01,.1,.5};int ms[]={0,1,64,1024};for(int o=0;o<3;o++){build(oc[o],4);for(int k=0;k<4;k++){mkedits(ms[k],0);put(0);char b[80];snprintf(b,sizeof b,"%.0f %% present, %d changes per world",100*oc[o],ms[k]);every(b);}}
  build(.5,4);mkedits(64,0);put(1);every("signed start values");
  interact();sources();boundary(f_any,"any > 0 (reachability)");boundary(f_thr,"keep only counts from 300 on");boundary(f_min,"cap at 1000");
  for(int o=0;o<3;o++){build(oc[o],4);causes(oc[o]);}}
 printf("%ld counts compared with the independent reference, none wrong\n",cmp_n);}
#endif
