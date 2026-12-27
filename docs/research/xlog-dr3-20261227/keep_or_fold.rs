// Lab measurement, scratch only. Every kept answer is checked against the fold.
use std::{hint::black_box, time::Instant};
struct R(u64); impl R{fn n(&mut self)->u64{self.0^=self.0<<13;self.0^=self.0>>7;self.0^=self.0<<17;self.0} fn u(&mut self,k:usize)->usize{(self.n()>>11) as usize%k}}
fn med(mut v:Vec<f64>)->f64{v.sort_by(f64::total_cmp);v[v.len()/2]}
fn time(ops:usize,mut f:impl FnMut())->f64{f();med((0..9).map(|_|{let t=Instant::now();f();t.elapsed().as_nanos() as f64/ops as f64}).collect())}
#[inline] fn andpop(a:&[u64],b:&[u64])->u32{a.iter().zip(b).map(|(x,y)|(x&y).count_ones()).sum()}
fn mat(n:usize,p:u64,r:&mut R)->Vec<u64>{let w=n/64;let mut m=vec![0;n*w];for i in 0..n{for j in 0..n{if r.n()>>32<p*(1<<32)/1000{m[i*w+j/64]|=1<<(j%64)}}}m}
fn tr(m:&[u64],n:usize)->Vec<u64>{let w=n/64;let mut t=vec![0;n*w];for i in 0..n{for k in 0..w{let mut b=m[i*w+k];while b!=0{let j=k*64+b.trailing_zeros() as usize;b&=b-1;t[j*w+i/64]|=1<<(i%64)}}}t}
fn tri(n:usize){let mut r=R(88172645463325252);let w=n/64;let (s,t)=(mat(n,100,&mut r),mat(n,100,&mut r));let tt=tr(&t,n);
  // V[b][a] = number of c with s(b,c) and t(a,c)
  let mut v=vec![0u32;n*n];for b in 0..n{for a in 0..n{v[b*n+a]=andpop(&s[b*w..][..w],&t[a*w..][..w])}}
  let ch:Vec<(u32,u32)>=(0..4096).map(|_|(r.u(n) as u32,r.u(n) as u32)).collect();
  for &(a,b) in &ch{let (a,b)=(a as usize,b as usize);assert_eq!(v[b*n+a],andpop(&s[b*w..][..w],&t[a*w..][..w]))}
  let f=time(4096,||{let mut x=0u64;for &(a,b) in &ch{let(a,b)=(a as usize,b as usize);x=x.wrapping_add(andpop(&s[b*w..][..w],&t[a*w..][..w]) as u64)}black_box(x);});
  let rd=time(4096,||{let mut x=0u64;for &(a,b) in &ch{x=x.wrapping_add(v[b as usize*n+a as usize] as u64)}black_box(x);});
  // s(b,c) added then withdrawn: row b of the view gains column c of t. One change = half of the pair.
  let up=time(2*512,||{for &(b,c) in &ch[..512]{let(b,c)=(b as usize,c as usize);let col=&tt[c*w..][..w];for sg in [1u32,u32::MAX]{let row=&mut v[b*n..][..n];
    for (k,&bits) in col.iter().enumerate(){let q=&mut row[k*64..k*64+64];for (i,x) in q.iter_mut().enumerate(){*x=x.wrapping_add(((bits>>i&1) as u32).wrapping_mul(sg))}}black_box(&mut *row);}}});
  let up2=time(2*512,||{for &(b,c) in &ch[..512]{let(b,c)=(b as usize,c as usize);for sg in [1u32,u32::MAX]{for k in 0..w{let mut z=tt[c*w+k];while z!=0{let i=k*64+z.trailing_zeros() as usize;z&=z-1;v[b*n+i]=v[b*n+i].wrapping_add(sg)}}black_box(&mut v[b*n]);}}});
  let u=up.min(up2); let q=u/(f-rd);
  println!("triangle ids {n:5}: fold {f:7.1} ns | read kept {rd:6.1} ns | upkeep {u:8.1} ns | view {:6.1} MB, lanes {:5.2} MB | {}",(n*n*4) as f64/1e6,(3*n*w*8) as f64/1e6,if f>rd{format!("keep pays above {q:.0} r changes per s change")}else{"keep never pays".into()});}
struct G{n:usize,o:Vec<Vec<u32>>,i:Vec<Vec<u32>>}
fn graph(n:usize,d:usize,r:&mut R)->G{let mut o=vec![vec![];n];let mut i=vec![vec![];n];for u in 0..n{for _ in 0..d{let v=1+r.u(n-1);if v!=u&& !o[u].contains(&(v as u32)){o[u].push(v as u32);i[v].push(u as u32)}}}G{n,o,i}}
fn bfs(g:&G,ban:(u32,u32),dist:&mut [u32],q:&mut Vec<u32>)->usize{dist.fill(u32::MAX);q.clear();q.push(0);dist[0]=0;let mut h=0;while h<q.len(){let u=q[h];h+=1;for &v in &g.o[u as usize]{if dist[v as usize]==u32::MAX&&(u,v)!=ban{dist[v as usize]=dist[u as usize]+1;q.push(v)}}}q.len()}
struct D{size:Vec<u32>,only:Vec<u32>}
fn dom(g:&G)->D{let n=g.n;let no=u32::MAX;let mut post=vec![no;n];let mut ord=vec![];let mut st=vec![(0u32,0usize)];let mut seen=vec![false;n];seen[0]=true;
  while let Some(&mut(u,ref mut k))=st.last_mut(){if let Some(&v)=g.o[u as usize].get(*k){*k+=1;if !seen[v as usize]{seen[v as usize]=true;st.push((v,0))}}else{post[u as usize]=ord.len() as u32;ord.push(u);st.pop();}}
  let mut id=vec![no;n];id[0]=0;let mut c=true;while c{c=false;for &v in ord.iter().rev().skip(1){let mut x=no;for &p in &g.i[v as usize]{if id[p as usize]!=no{x=if x==no{p}else{let(mut a,mut b)=(p,x);while a!=b{while post[a as usize]<post[b as usize]{a=id[a as usize]}while post[b as usize]<post[a as usize]{b=id[b as usize]}}a}}}if id[v as usize]!=x{id[v as usize]=x;c=true}}}
  let mut kids=vec![vec![];n];for &v in &ord{if v!=0{kids[id[v as usize] as usize].push(v)}}
  let (mut pre,mut size)=(vec![0u32;n],vec![0u32;n]);let mut t=0;let mut s=vec![(0u32,false)];while let Some((v,done))=s.pop(){if done{size[v as usize]=t-pre[v as usize]}else{pre[v as usize]=t;t+=1;s.push((v,true));for &k in &kids[v as usize]{s.push((k,false))}}}
  let mut only=vec![no;n];for &v in &ord{if v==0{continue}let(a,z)=(pre[v as usize],pre[v as usize]+size[v as usize]);let mut e=g.i[v as usize].iter().filter(|&&p|seen[p as usize]&&!(a..z).contains(&pre[p as usize]));if let(Some(&p),None)=(e.next(),e.next()){only[v as usize]=p}}
  D{size,only}}
fn reach(n:usize,d:usize){let mut r=R(0x2545F4914F6CDD1D);let g=graph(n,d,&mut r);let(mut ds,mut q)=(vec![0;n],vec![]);let all=bfs(&g,(9,0),&mut ds,&mut q);let base=ds.clone();
  let e:Vec<(u32,u32)>=(0..512).map(|_|loop{let u=q[r.u(all)];if !g.o[u as usize].is_empty(){break(u,g.o[u as usize][r.u(g.o[u as usize].len())])}}).collect();
  let dm=dom(&g);let look=|(u,v):(u32,u32)|if dm.only[v as usize]==u{dm.size[v as usize] as usize}else{0};
  let safe=|(u,v):(u32,u32)|base[u as usize]>=base[v as usize]||g.i[v as usize].iter().filter(|&&p|base[p as usize]<base[v as usize]).count()>1;
  let mut open=0;let mut lost=0;for &x in &e{let l=all-bfs(&g,x,&mut ds,&mut q);assert_eq!(l,look(x));if safe(x){assert_eq!(l,0)}else{open+=1}if l>0{lost+=1}}
  let b=time(512,||{for &x in &e{black_box(bfs(&g,x,&mut ds,&mut q));}});
  let tst=time(512,||{for &x in &e{black_box(safe(x));}});
  let f=time(512,||{for &x in &e{black_box(if safe(x){all}else{bfs(&g,x,&mut ds,&mut q)});}});
  let l=time(512,||{for &x in &e{black_box(look(x));}});
  let bu=time(16,||{for _ in 0..16{black_box(dom(&g).size[0]);}});
  println!("reach nodes {n:5} out {d}: recompute {b:8.0} ns | round test {tst:5.1} ns, leaves {:4.1}% open, {:4.1}% lose something | test+recompute {f:8.0} ns | lookup {l:4.1} ns | build index {bu:9.0} ns | pays after {:.1} questions without the round test, {:.0} with it",100.*open as f64/512.,100.*lost as f64/512.,bu/(b-l),bu/(f-l));}
fn main(){for n in[256,1024,4096,8192]{tri(n)}for n in[256,4096]{for d in[2,4,8]{reach(n,d)}}}
