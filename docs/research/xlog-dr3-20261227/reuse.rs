// Reuse between relevant invalidations, on a real history (trace.txt from trace.py). Scratch, lab only.
// Every reuse is asserted against a fresh computation.
use std::{hint::black_box,time::Instant};
const NO:u32=u32::MAX;
type E=(u32,u32);
/// Statements per edge: the row is the tail, a row holds a few (head, count).
#[derive(Clone)] struct Sup(Vec<Vec<(u32,i32)>>);
impl Sup{fn new(n:usize)->Sup{Sup(vec![vec![];n])}
 fn at(&mut self,(u,v):E)->&mut i32{let w=&mut self.0[u as usize];let k=w.iter().position(|x|x.0==v).unwrap_or_else(||{w.push((v,0));w.len()-1});&mut w[k].1}
 fn get(&self,(u,v):E)->i32{self.0[u as usize].iter().find(|x|x.0==v).map_or(0,|x|x.1)}
 fn counts(&self)->impl Iterator<Item=i32>+'_{self.0.iter().flatten().map(|x|x.1)}}
#[derive(Clone)] struct G{n:usize,o:Vec<Vec<u32>>,i:Vec<Vec<u32>>}
impl G{fn new(n:usize)->G{G{n,o:vec![vec![];n],i:vec![vec![];n]}}
 fn add(&mut self,(u,v):E){self.o[u as usize].push(v);self.i[v as usize].push(u)}
 fn del(&mut self,(u,v):E){self.o[u as usize].retain(|&x|x!=v);self.i[v as usize].retain(|&x|x!=u)}
 fn has(&self,(u,v):E)->bool{self.o[u as usize].contains(&v)}}
fn bfs(g:&G,r:u32,ban:E,d:&mut [u32],q:&mut Vec<u32>,par:&mut [u32]){d.fill(NO);q.clear();q.push(r);d[r as usize]=0;let mut h=0;while h<q.len(){let u=q[h];h+=1;for &v in &g.o[u as usize]{if d[v as usize]==NO&&(u,v)!=ban{d[v as usize]=d[u as usize]+1;par[v as usize]=u;q.push(v)}}}}
#[derive(PartialEq,Clone)] struct T{live:Vec<bool>,only:Vec<u32>,near:Vec<u32>} // near: closest v-or-above whose single entry edge is mandatory
struct D{t:T,pre:Vec<u32>,size:Vec<u32>}
fn dom(g:&G,r:u32)->D{let n=g.n;let mut post=vec![NO;n];let mut ord=vec![];let mut st=vec![(r,0usize)];let mut seen=vec![false;n];seen[r as usize]=true;
 while let Some(&mut(u,ref mut k))=st.last_mut(){if let Some(&v)=g.o[u as usize].get(*k){*k+=1;if !seen[v as usize]{seen[v as usize]=true;st.push((v,0))}}else{post[u as usize]=ord.len() as u32;ord.push(u);st.pop();}}
 let mut id=vec![NO;n];id[r as usize]=r;let mut c=true;while c{c=false;for &v in ord.iter().rev().skip(1){let mut x=NO;for &p in &g.i[v as usize]{if id[p as usize]!=NO{x=if x==NO{p}else{let(mut a,mut b)=(p,x);while a!=b{while post[a as usize]<post[b as usize]{a=id[a as usize]}while post[b as usize]<post[a as usize]{b=id[b as usize]}}a}}}if id[v as usize]!=x{id[v as usize]=x;c=true}}}
 let mut kids=vec![vec![];n];for &v in &ord{if v!=r{kids[id[v as usize] as usize].push(v)}}
 let(mut pre,mut size)=(vec![0;n],vec![0;n]);let mut order=vec![];let mut t=0;let mut s=vec![(r,false)];while let Some((v,e))=s.pop(){if e{size[v as usize]=t-pre[v as usize]}else{pre[v as usize]=t;t+=1;order.push(v);s.push((v,true));for &k in &kids[v as usize]{s.push((k,false))}}}
 let(mut only,mut near)=(vec![NO;n],vec![NO;n]);for &v in &order{if v==r{continue}let(a,z)=(pre[v as usize],pre[v as usize]+size[v as usize]);let mut e=g.i[v as usize].iter().filter(|&&p|seen[p as usize]&&!(a..z).contains(&pre[p as usize]));if let(Some(&p),None)=(e.next(),e.next()){only[v as usize]=p}
  near[v as usize]=if only[v as usize]!=NO{v}else{near[id[v as usize] as usize]}}
 D{t:T{live:seen,only,near},pre,size}}
struct Kept{d:D,k0:G,k1:G,born0:usize,born1:usize}
fn mask1(g:&G,r:u32,d:&D)->G{let mut h=G::new(g.n);for u in 0..g.n{if d.t.live[u]{for &v in &g.o[u]{if v!=r{h.add((u as u32,v))}}}}
 for v in 0..g.n as u32{let mut k=0;while h.i[v as usize].len()>1&&k<h.i[v as usize].len(){let u=h.i[v as usize][k];let(o,i)=(h.o[u as usize].clone(),h.i[v as usize].clone());h.del((u,v));if dom(&h,r).t!=d.t{h.o[u as usize]=o;h.i[v as usize]=i;k+=1}}}h}
fn mask0(g:&G,r:u32)->G{let(mut d,mut q,mut p)=(vec![0;g.n],vec![],vec![NO;g.n]);bfs(g,r,(NO,NO),&mut d,&mut q,&mut p);let mut h=G::new(g.n);for &v in &q[1..]{h.add((p[v as usize],v))}h}
fn kept(g:&G,r:u32,t:usize)->Kept{let d=dom(g,r);let k1=mask1(g,r,&d);Kept{k0:mask0(g,r),k1,d,born0:t,born1:t}}
// may an added edge be ignored by the kept table?
fn harmless(d:&D,(u,v):E,r:u32)->bool{let(u,v)=(u as usize,v as usize);if !d.t.live[u]||v==r as usize{return true}if !d.t.live[v]{return false}let w=d.t.near[v];w==NO||{let(a,z)=(d.pre[w as usize],d.pre[w as usize]+d.size[w as usize]);(a..z).contains(&d.pre[u])}}
fn main(){let txt=std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();let mut n=0;let mut ns=0;let mut roots=vec![];let mut ev:Vec<(char,usize,usize,Vec<(bool,u32,u32,u32)>)>=vec![];
 for l in txt.lines(){let mut w=l.split_whitespace();match w.next(){Some("N")=>{n=w.next().unwrap().parse().unwrap();ns=w.nth(1).unwrap().parse().unwrap()},Some("R")=>roots=w.map(|x|x.parse::<u32>().unwrap()).collect(),Some(t)=>{let(mut b,mut m)=(0,0);if t=="B"{b=w.next().unwrap().parse().unwrap();m=w.next().unwrap().parse().unwrap()}
   ev.push((t.chars().next().unwrap(),b,m,w.map(|x|{let p:Vec<u32>=x[1..].split(':').map(|y|y.parse().unwrap()).collect();(x.starts_with('+'),p[0],p[1],p[2])}).collect()))},None=>{}}}
 // presence per step
 let mut sup=Sup::new(n);let mut g=G::new(n);let mut steps=vec![];let(mut st_w,mut st_a,mut ef_w,mut ef_a)=(0,0,0,0);let mut sups=vec![];let mut own:Vec<Vec<E>>=vec![vec![];ns];
 for (t,_,_,ch) in ev.iter().filter(|e|e.0!='B'){let before=sup.clone();for &(a,s,u,v) in ch{*sup.at((u,v))+=if a{1}else{-1};if a{own[s as usize].push((u,v))}else{own[s as usize].retain(|&x|x!=(u,v))}}
  let(mut w,mut a)=(vec![],vec![]);let mut es:Vec<E>=ch.iter().map(|c|(c.2,c.3)).collect();es.sort();es.dedup();for e in es{let(x,y)=(before.get(e)>0,sup.get(e)>0);if x&&!y{w.push(e)}if !x&&y{a.push(e)}}
  if *t=='C'{st_w+=ch.iter().filter(|c|!c.0).count();st_a+=ch.iter().filter(|c|c.0).count();ef_w+=w.len();ef_a+=a.len()}
  for &e in &w{g.del(e)}for &e in &a{g.add(e)}steps.push((w,a,!ch.is_empty(),g.clone()));sups.push(sup.clone())}
 let any=steps[1..].iter().filter(|s|s.2).count();let eff=steps[1..].iter().filter(|s|!s.0.is_empty()||!s.1.is_empty()).count();
 let last=steps.last().unwrap().3.clone();println!("accepted changes {} | touch a statement {any} | change an edge {eff}",steps.len()-1);println!("statements withdrawn {st_w}, edges that left {ef_w} | stated {st_a}, edges that came {ef_a} | at the end {} edges, {} statements",sup.counts().filter(|&c|c>0).count(),sup.counts().sum::<i32>());
 // roots that reach at least 8 modules at the end; followed from the first step at which they do
 let sz=|g:&G,r:u32|dom(g,r).t.live.iter().filter(|&&x|x).count();let rs:Vec<u32>=roots.iter().copied().filter(|&r|sz(&last,r)>=8).collect();let rs:Vec<u32>=match std::env::args().nth(2){Some(k)=>{let mut x=rs;x.sort_by_key(|&r|std::cmp::Reverse(sz(&last,r)));x.truncate(k.parse().unwrap());println!("only the {} roots that reach most: {:?} modules",x.len(),x.iter().map(|&r|sz(&last,r)).collect::<Vec<_>>());x},None=>rs};
 let br:Vec<_>=ev.iter().filter(|e|e.0=='B').collect();
 let res:Vec<[usize;24]>=std::thread::scope(|sc|{let hs:Vec<_>=(0..4).map(|k|{let(rs,steps,sups,br,sz)=(&rs,&steps,&sups,&br,&sz);sc.spawn(move||{let mut c=[0usize;24];for &r in rs.iter().skip(k).step_by(4){
   let s0=(0..steps.len()).find(|&i|sz(&steps[i].3,r)>=8).unwrap();let mut kp=kept(&steps[s0].3,r,s0);let mut hist=vec![];
   let snap=|kp:&Kept|{(kp.d.t.clone(),kp.k1.clone(),kp.d.pre.clone(),kp.d.size.clone())};for _ in 0..s0{hist.push(None)}hist.push(Some(std::sync::Arc::new(snap(&kp))));
   for i in s0+1..steps.len(){let(w,a,touch,g)=&steps[i];if *touch{c[0]+=1}if w.is_empty()&&a.is_empty(){hist.push(hist[i-1].clone());continue}c[1]+=1;
    let near=w.iter().chain(a).any(|e|kp.d.t.live[e.0 as usize]&&e.1!=r);if near{c[2]+=1}
    let h0=w.iter().any(|&e|kp.k0.has(e))||a.iter().any(|e|kp.d.t.live[e.0 as usize]&&!kp.d.t.live[e.1 as usize]);
    let h1=w.iter().any(|&e|kp.k1.has(e))||a.iter().any(|&e|!harmless(&kp.d,e,r));let f=dom(g,r);
    if h0{c[3]+=1}else{assert!(f.t.live==kp.d.t.live)}if f.t.live!=kp.d.t.live{c[4]+=1}
    if h1{c[5]+=1}else{assert!(f.t==kp.d.t)}if f.t!=kp.d.t{c[6]+=1}
    if h1||h0{let o=(kp.born0,kp.born1);let same=!h1;let ok1=std::mem::replace(&mut kp.k1,G::new(0));let nw_k1=if same{ok1}else{mask1(g,r,&f)};kp=Kept{k0:mask0(g,r),k1:nw_k1,d:f,born0:i,born1:if h1{i}else{o.1}};}
    hist.push(if h1{Some(std::sync::Arc::new(snap(&kp)))}else{hist[i-1].clone()});}
   // branches: does what was kept on the base serve the branch?
   for (_,b,_,ch) in br{if ch.is_empty(){continue}let Some(k)=&hist[*b] else{continue};let(t,k1,pre,size)=&**k;let mut s:Vec<(E,i32)>=ch.iter().map(|&(a,_,u,v)|((u,v),if a{1}else{-1})).collect();s.sort();let s:Vec<_>=s.chunk_by(|a,b|a.0==b.0).map(|g|(g[0].0,g.iter().map(|x|x.1).sum::<i32>())).collect();
    let(mut w,mut a)=(vec![],vec![]);for(e,d) in s{let x=sups[*b].get(e);if x>0&&x+d<=0{w.push(e)}if x<=0&&x+d>0{a.push(e)}}
    c[8]+=1;if w.is_empty()&&a.is_empty(){c[9]+=1;continue}if !w.iter().chain(&a).any(|e|t.live[e.0 as usize]&&e.1!=r){c[10]+=1;continue}
    let d=D{t:t.clone(),pre:pre.clone(),size:size.clone()};let bad=a.iter().any(|&e|!harmless(&d,e,r));let hit:Vec<E>=w.iter().copied().filter(|&e|k1.has(e)).collect();
    let mut g=steps[*b].3.clone();for &e in &w{g.del(e)}for &e in &a{g.add(e)}let f=dom(&g,r);
    if bad{c[11]+=1}else if hit.is_empty(){c[12]+=1;assert!(f.t==*t)}else if hit.len()==1{c[13]+=1;let(u,v)=hit[0];let lost=|x:usize|t.only[v as usize]==u&&(pre[v as usize]..pre[v as usize]+size[v as usize]).contains(&pre[x]);for x in 0..g.n{assert!(f.t.live[x]==(t.live[x]&&!lost(x)))}}else{c[14]+=1}}
   }c})}).collect();hs.into_iter().map(|h|h.join().unwrap()).collect()});
 let mut c=[0;24];for r in &res{for i in 0..24{c[i]+=r[i]}}let p=|x:usize,y:usize|100.*x as f64/y as f64;let l=|x:usize|c[0] as f64/x.max(1) as f64;
 println!("\n{} roots, {} (root, accepted change) pairs that touch a statement. Kept state must be made again after:",rs.len(),c[0]);
 for(nm,i) in[("any statement change (version key)",0),("any edge change",1),("edge change next to the root's live part",2),("horizon-0 mask is hit",3),("  the answer really changed",4),("horizon-1 mask is hit",5),("  some one-withdrawal answer really changed",6)]{println!("  {nm:45} {:6} = {:5.1}%  one in {:.1}",c[i],p(c[i],c[0]),l(c[i]))}
 println!("branches x roots with a statement change: {} | no edge changes {:.1}% | not next to the live part {:.1}% | base mask missed, base table valid as it is {:.1}% | exactly one relevant withdrawal, answered by lookup {:.1}% | an addition matters {:.1}% | two or more {:.1}%",c[8],p(c[9],c[8]),p(c[10],c[8]),p(c[12],c[8]),p(c[13],c[8]),p(c[11],c[8]),p(c[14],c[8]));
 // one whole source withdrawn, at the end; and costs on the end graph
 let(mut z,mut o1,mut m2,mut noeff)=(0,0,0,0);let(mut fb,mut ft,mut fd,mut fm)=(0.,0.,0.,0.);let(mut e0,mut e1,mut el)=(0,0,0);let med=|f:&mut dyn FnMut()|{let mut v:Vec<f64>=(0..7).map(|_|{let t=Instant::now();for _ in 0..20{f()}t.elapsed().as_nanos() as f64/20.}).collect();v.sort_by(f64::total_cmp);v[3]};let mut qs=0;
 for &r in &rs{let t=Instant::now();let k=kept(&last,r,0);fm+=t.elapsed().as_nanos() as f64;for s in &own{if s.is_empty(){continue}let sole:Vec<E>=s.iter().copied().filter(|e|sup.get(*e)==1).collect();if sole.is_empty(){noeff+=1;continue}match sole.iter().filter(|&&e|k.k1.has(e)).count(){0=>z+=1,1=>o1+=1,_=>m2+=1}}
  let(mut d,mut q,mut pa)=(vec![0;n],vec![],vec![NO;n]);fb+=med(&mut||{bfs(&last,r,(NO,NO),&mut d,&mut q,&mut pa);black_box(q.len());});fd+=med(&mut||{black_box(dom(&last,r).pre[0]);});let base=d.clone();
  let es:Vec<E>=(0..n as u32).filter(|&u|k.d.t.live[u as usize]).flat_map(|u|last.o[u as usize].iter().map(move|&v|(u,v))).collect();qs+=es.len();let t=Instant::now();for &(u,v) in &es{let safe=base[u as usize]>=base[v as usize]||last.i[v as usize].iter().filter(|&&p|base[p as usize]<base[v as usize]).count()>1;if !safe{bfs(&last,r,(u,v),&mut d,&mut q,&mut pa)}black_box(q.len());}ft+=t.elapsed().as_nanos() as f64;
  let cnt=|g:&G|g.o.iter().map(|x|x.len()).sum::<usize>();e0+=cnt(&k.k0);e1+=cnt(&k.k1);el+=es.len();}
 let a=(z+o1+m2+noeff) as f64/100.;println!("one whole file withdrawn: no edge leaves {:.1}% | misses the horizon-1 mask {:.1}% | hits it once {:.1}% | twice or more {:.1}%",noeff as f64/a,z as f64/a,o1 as f64/a,m2 as f64/a);
 let k=rs.len() as f64;println!("per root: live edges {:.0}, horizon-0 mask {:.0}, horizon-1 mask {:.0} | recompute {:.0} ns, round test + recompute {:.0} ns per question, build table {:.0} ns, build with masks (plain greedy) {:.0} ns",el as f64/k,e0 as f64/k,e1 as f64/k,fb/k,ft/qs as f64,fd/k,fm/k);
 let f=ft/qs as f64;println!("table pays with: {:.0} questions per rebuild. Per accepted change: {:.1} with a version key, {:.1} with an edge-change key, {:.1} with the horizon-1 mask",fd/k/f,fd/k/f*p(c[0],c[0])/100.,fd/k/f/l(c[1]),fd/k/f/l(c[5]));}
