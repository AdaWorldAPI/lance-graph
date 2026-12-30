use ndarray::hpc::amx_matmul::*;
use std::{arch::{asm,x86_64::*},hint::black_box,time::Instant};
struct R(u64);impl R{fn n(&mut self)->u64{self.0^=self.0<<13;self.0^=self.0>>7;self.0^=self.0<<17;self.0}fn r(&mut self,a:i64,b:i64)->i64{a+(self.n()>>1) as i64%(b-a+1)}}
#[repr(align(64))]#[derive(Clone,Copy)]struct L([u8;64]);
struct Buf(Vec<L>);impl Buf{fn z(bytes:usize)->Self{Buf(vec![L([0;64]);bytes.div_ceil(64)])}fn p(&self)->*const u8{self.0.as_ptr() as _}fn m(&mut self)->*mut u8{self.0.as_mut_ptr() as _}
 fn s<T>(&mut self)->&mut [T]{unsafe{std::slice::from_raw_parts_mut(self.m() as *mut T,self.0.len()*64/size_of::<T>())}}}
fn bf(x:i32)->u16{let f=x as f32;assert_eq!(f.to_bits()&0xffff,0);(f.to_bits()>>16)as u16}
// tmm0 += rm4 x vvvv6, tmm1 += rm5 x vvvv6: two accumulators share the weights
unsafe fn dp_us(){asm!(".byte 0xc4,0xe2,0x49,0x5e,0xc4",options(nostack,nomem))} // u8 limb x i8
unsafe fn dp_ss(){asm!(".byte 0xc4,0xe2,0x4b,0x5e,0xcd",options(nostack,nomem))} // i8 limb x i8
unsafe fn dp_b0(){asm!(".byte 0xc4,0xe2,0x4a,0x5c,0xc4",options(nostack,nomem))}
unsafe fn dp_b1(){asm!(".byte 0xc4,0xe2,0x4a,0x5c,0xcd",options(nostack,nomem))}
/// 16 columns x K members of 16 bit contributions, 16 weight rows
struct P{k:usize,lo:Buf,hi:Buf,w:Buf,occ:Vec<bool>,blo:Buf,bhi:Buf,bw:Buf,x2:Buf,w16:Vec<i16>}
fn pack(x:&[i32],w:&[i32],k:usize)->P{ // x[j*k+i], w[r*k+i]
 let mut p=P{k,lo:Buf::z(16*k),hi:Buf::z(16*k),w:Buf::z(16*k),occ:vec![false;k/64],blo:Buf::z(32*k),bhi:Buf::z(32*k),bw:Buf::z(32*k),x2:Buf::z(32*k),w16:w.iter().map(|&v|v as i16).collect()};
 for j in 0..16{for i in 0..k{let v=x[j*k+i];let(l,h)=(v&255,v>>8);p.lo.s::<u8>()[j*k+i]=l as u8;p.hi.s::<i8>()[j*k+i]=h as i8;p.occ[i/64]|=h!=0;p.blo.s::<u16>()[j*k+i]=bf(l);p.bhi.s::<u16>()[j*k+i]=bf(h);p.x2.s::<i16>()[(i/2)*32+2*j+i%2]=v as i16;
  p.w.s::<i8>()[(i/4)*64+4*j+i%4]=w[j*k+i] as i8;p.bw.s::<u16>()[(i/2)*32+2*j+i%2]=bf(w[j*k+i]);}}p}
type O=[i64;256];
unsafe fn drain_i(o:&mut O,sh:u32,t:u8){let mut c=[0i32;256];tile_store(t,c.as_mut_ptr() as _,64);for(o,c)in o.iter_mut().zip(c){*o+=(c as i64)<<sh}tile_zero(t)}
unsafe fn drain_f(o:&mut O,sh:u32,t:u8){let mut c=[0f32;256];tile_store(t,c.as_mut_ptr() as _,64);for(o,c)in o.iter_mut().zip(c){*o+=(c as i64)<<sh}tile_zero(t)}
/// output is [j][r]
#[inline(never)]fn int8(p:&P,every:usize,skip:bool)->O{let mut o=[0;256];unsafe{tile_loadconfig(&TileConfig::for_dpbusd_8());tile_zero(0);tile_zero(1);
 for b in 0..p.k/64{tile_load(6,p.w.p().add(b*1024),64);tile_load(4,p.lo.p().add(b*64),p.k);dp_us();if !skip||p.occ[b]{tile_load(5,p.hi.p().add(b*64),p.k);dp_ss();}
  if (b+1)*64%every==0{drain_i(&mut o,0,0);drain_i(&mut o,8,1);}}drain_i(&mut o,0,0);drain_i(&mut o,8,1);tile_release();}o}
#[inline(never)]fn bfs(p:&P,every:usize)->O{let mut o=[0;256];unsafe{tile_loadconfig(&TileConfig::for_dpbusd_8());tile_zero(0);tile_zero(1);
 for b in 0..p.k/32{tile_load(6,p.bw.p().add(b*1024),64);tile_load(4,p.blo.p().add(b*64),2*p.k);dp_b0();tile_load(5,p.bhi.p().add(b*64),2*p.k);dp_b1();
  if (b+1)*32%every==0{drain_f(&mut o,0,0);drain_f(&mut o,8,1);}}drain_f(&mut o,0,0);drain_f(&mut o,8,1);tile_release();}o}
#[inline(never)]#[target_feature(enable="avx512f,avx512vnni,avx512bw")]unsafe fn wssd(p:&P,every:usize)->O{let mut o=[0i64;256];let k=p.k;let xp=p.x2.p() as *const i16;let w=p.w16.as_ptr();
 for rr in 0..2{let mut at=0;while at<k{let end=(at+every).min(k);let mut a=[_mm512_setzero_si512();8];let mut i=at;while i<end{let x=_mm512_load_si512(xp.add(i*16) as _);for q in 0..8{let ww=(w.add((rr*8+q)*k+i) as *const i32).read_unaligned();a[q]=_mm512_dpwssd_epi32(a[q],x,_mm512_set1_epi32(ww));}i+=2;}
  for q in 0..8{let mut t=[0i32;16];_mm512_storeu_si512(t.as_mut_ptr() as _,a[q]);for j in 0..16{o[j*16+rr*8+q]+=t[j] as i64;}}at=end;}}o}
fn truth(x:&[i32],w:&[i32],k:usize)->O{let mut o=[0;256];for j in 0..16{for r in 0..16{o[j*16+r]=(0..k).map(|i|x[j*k+i] as i64*w[r*k+i] as i64).sum()}}o}
fn t(mut g:impl FnMut())->f64{let mut b=f64::MAX;for _ in 0..60{let s=Instant::now();g();b=b.min(s.elapsed().as_nanos()as f64)}b}
fn main(){
 assert!(amx_available());let mut r=R(88172645463325252);
 // A exactness: random, cancelling, worst case; long populations
 let(mut n,mut nw)=(0,0);for &k in &[64usize,512,4096,65536]{for case in 0..6{let mut x=vec![0;16*k];let mut w=vec![0;16*k];
  for v in x.iter_mut(){let m=r.r(-255,255);let c=r.r(1,128);*v=match case{0|1=>m*c,2=>255*128,3=>-255*128,4=>32767,_=>-32768}as i32;}
  for i in 0..k{for q in 0..16{w[q*k+i]=match case{0=>r.r(-128,127),1=>if i%2==0{127}else{-127},2|5=>-128,_=>127}as i32;}}
  let p=pack(&x,&w,k);let z=truth(&x,&w,k);
  assert_eq!(int8(&p,65536,false),z,"int8 {k} {case}");assert_eq!(int8(&p,65536,true),z);assert_eq!(bfs(&p,512),z,"bf {k} {case}");
  if !(case==5){nw+=256;assert_eq!(unsafe{wssd(&p,510)},z,"wssd {k} {case}");}n+=256;
 }}println!("A exact: {n} sums, populations 64..65536, signed, cancelling and extreme: INT8 (one drain), BF16 (drain every 512) | VPDPWSSD (every 510): {nw} of them, without the case all -32768 x -128");
 // B the interval really ends there
 let k=66048;let x=vec![255;16*k];let w=vec![-128;16*k];let p=pack(&x,&w,k);let z=truth(&x,&w,k);
 println!("B {k} worst-case members without a drain: INT8 right {} | with one drain at 65,536 right {}",int8(&p,usize::MAX,false)==z,int8(&p,65536,false)==z);
 let k=1024;let x=vec![255;16*k];let mut w=vec![127;16*k];for v in w.iter_mut().step_by(3){*v=126;}let p=pack(&x,&w,k);let z=truth(&x,&w,k);
 for e in [512,1024]{println!("B BF16 limbs, {k} members, drain every {e}: right {}",bfs(&p,e)==z)}
 // C speed
 for &k in &[256usize,4096,65536]{let(mut x,mut w,mut raw)=(vec![0;16*k],vec![0;16*k],vec![(0u8,0u8);16*k]);let mut cnt=vec![0;k];for c in cnt.iter_mut(){*c=r.r(1,7)as i32;}
  for j in 0..16{for i in 0..k{let m=r.r(-255,255)as i32;x[j*k+i]=m*cnt[i];raw[j*k+i]=(m.unsigned_abs() as u8,(m>=0) as u8);w[j*k+i]=r.r(-128,127)as i32;}}
  let p=pack(&x,&w,k);let z=truth(&x,&w,k);
  let e:Vec<usize>=(0..k).flat_map(|i|std::iter::repeat_n(i,cnt[i] as usize)).collect();let ke=e.len().next_multiple_of(64);
  let mut c=|nm:&str,by:usize,f:&dyn Fn()->O|{assert_eq!(f(),z,"{nm}");let ns=t(||{black_box(f());});println!("C D={k:6} {nm:44} {ns:9.0} ns  {:.4} ns per product  {by:8} bytes",ns/(256*k)as f64)};
  c("INT8 limbs, one drain",3*16*k,&||int8(&p,65536,false));c("BF16 limbs, drain every 512",6*16*k,&||bfs(&p,512));c("AVX-512 VPDPWSSD i16, drain every 510",4*16*k,&||unsafe{wssd(&p,510)});
  if k<=4096{let mut xe=vec![0;16*ke];let mut we=vec![0;16*ke];for j in 0..16{for(o,&i)in e.iter().enumerate(){xe[j*ke+o]=x[j*k+i]/cnt[i];we[j*ke+o]=w[j*k+i];}}let pe=pack(&xe,&we,ke);c("INT8 limbs, every occurrence",3*16*ke,&||int8(&pe,65536,false));}
  // D high limb only where it is needed
  for f in [0,1,10,50]{let mut x2=vec![0;16*k];for i in 0..k{let big=(i*100/k)<f;for j in 0..16{x2[j*k+i]=if big{x[j*k+i]}else{r.r(0,255)as i32};}}
   let sorted=pack(&x2,&w,k);let mut mix=x2.clone();let mut wm=w.clone();let mut perm:Vec<usize>=(0..k).collect();for i in (1..k).rev(){perm.swap(i,(r.n()%(i as u64+1))as usize);}for j in 0..16{for i in 0..k{mix[j*k+i]=x2[j*k+perm[i]];wm[j*k+i]=w[j*k+perm[i]];}}let mixed=pack(&mix,&wm,k);
   let z=truth(&x2,&w,k);assert_eq!(int8(&sorted,65536,true),z);assert_eq!(int8(&mixed,65536,true),z);
   println!("D D={k:6} {f:2}% of members need the high limb: always both {:.0} ns, skip when mixed {:.0}, skip when grouped {:.0}",t(||{black_box(int8(&sorted,65536,false));}),t(||{black_box(int8(&mixed,65536,true));}),t(||{black_box(int8(&sorted,65536,true));}));}
 }
 // E zero point and count through one extra column
 let k=4096;let(mut x,mut w)=(vec![0;16*k],vec![0;16*k]);let zp=-37;let mut plain=vec![0;16*k];let mut cnt=vec![0;k];for i in 0..k{cnt[i]=r.r(1,128)as i32;for j in 0..16{let q=r.r(-128,127)as i32;w[j*k+i]=r.r(-128,127)as i32;plain[j*k+i]=(q-zp)*cnt[i];x[j*k+i]=if j==15{cnt[i]}else{q*cnt[i]};}}
 let p=pack(&x,&w,k);let o=int8(&p,65536,false);let z=truth(&plain,&w,k);let ok=(0..15).all(|j|(0..16).all(|r|o[j*16+r]-zp as i64*o[240+r]==z[j*16+r]));println!("E zero point {zp} removed after the sum from the count column: exact {ok}");
}
