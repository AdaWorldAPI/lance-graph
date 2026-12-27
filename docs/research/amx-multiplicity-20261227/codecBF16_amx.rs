use ndarray::simd::{bf16_tile_gemm_16x16_packed, bf16_tile_gemm_tier, F32x16, PackedBf16B};
use std::{hint::black_box,time::Instant};
fn f(b:u16)->f32{f32::from_bits((b as u32)<<16)}
/// nearest-even BF16
fn bf(x:f32)->u16{let b=x.to_bits();let r=b&0xffff;let mut h=b>>16;if r>0x8000||(r==0x8000&&h&1==1){h+=1}h as u16}
fn exact(x:f32)->u16{let b=bf(x);assert_eq!(f(b),x,"{x} not BF16");b}
fn sig(mut x:u32)->u32{if x==0{return 0}x>>=x.trailing_zeros();32-x.leading_zeros()}
/// x < 2^17 as two BF16 values, exactly
fn pair(x:u32)->(u16,u16){let hi=bf(x as f32);(hi,exact(x as f32-f(hi)))}
struct R(u64);impl R{fn n(&mut self)->u64{self.0^=self.0<<13;self.0^=self.0>>7;self.0^=self.0<<17;self.0}fn u(&mut self)->f32{(self.n()>>40) as f32/(1u64<<24) as f32}}
fn t(mut g:impl FnMut())->f64{let mut b=f64::MAX;for _ in 0..200{let s=Instant::now();g();b=b.min(s.elapsed().as_nanos()as f64)}b}

fn main(){
 println!("tier {}",bf16_tile_gemm_tier());
 // A: a*M*n for every byte triple on the hardware tile, count carried by a BF16 pair
 let (mut cases,mut single_bad,mut pair_bad)=(0u64,0u64,0u64);
 for m in 0..=255u32{ for a0 in (1..=255u32).step_by(16){ for n0 in (1..=255u32).step_by(16){
  let k=32; let mut a=vec![0u16;16*k];let mut a1=vec![0u16;16*k];
  for i in 0..16{let v=bf((a0+i as u32).min(255) as f32);a[i*k]=v;a[i*k+1]=v;a1[i*k]=v;}
  let mut b=PackedBf16B::zeroed(k);let mut b1=PackedBf16B::zeroed(k);
  for j in 0..16{let x=m*(n0+j as u32).min(255);let(h,l)=pair(x);b.data_mut()[PackedBf16B::vnni_index(0,j)]=h;b.data_mut()[PackedBf16B::vnni_index(1,j)]=l;b1.data_mut()[PackedBf16B::vnni_index(0,j)]=bf(x as f32);}
  let(mut c,mut c1)=(vec![0f32;256],vec![0f32;256]);bf16_tile_gemm_16x16_packed(&a,&b,&mut c);bf16_tile_gemm_16x16_packed(&a1,&b1,&mut c1);
  for i in 0..16{for j in 0..16{let w=((a0+i as u32).min(255)*m*(n0+j as u32).min(255)) as f32;cases+=1;pair_bad+=(c[16*i+j]!=w)as u64;single_bad+=(c1[16*i+j]!=w)as u64;}}
 }}}
 println!("A byte triples a*M*n: {cases} | wrong with one rounded word {single_bad} ({:.1}%) | wrong with a pair {pair_bad}",100.*single_bad as f64/cases as f64);
 let mut worst=0;for x in 0..(1u32<<17){let(h,l)=pair(x);assert_eq!(f(h)+f(l),x as f32);worst=worst.max(sig(x));}println!("  every integer below 2^17 is one BF16 pair (up to {worst} significant bits)");
 // naive sign-of-zero participation
 let mut b=PackedBf16B::zeroed(32);b.data_mut()[0]=0x8000;let mut a=vec![0u16;512];a[0]=0x3f80;let mut c=vec![0f32;256];bf16_tile_gemm_16x16_packed(&a,&b,&mut c);
 println!("  sentinel -0 after one tile step: bits {:08x} (0 = plain +0)",c[0].to_bits());

 // B: homogeneous multiplicity through a 6 layer net, BF16 activations, f32 accumulation
 let mut r=R(0x9E3779B97F4A7C15);let k=32;
 let ws:Vec<Vec<u16>>=(0..6).map(|_|(0..k*16).map(|_|bf((r.u()-0.5)*0.9)).collect()).collect();
 let run=|x:&[f32],scale:f32,act:&dyn Fn(f32)->f32,bias:bool|->Vec<f32>{ // 16 rows, 15 features + homogeneous coordinate
  let mut h:Vec<f32>=x.iter().map(|v|v*scale).collect();
  for w in &ws{let mut a=vec![0u16;16*k];for i in 0..16{for j in 0..15{a[i*k+j]=bf(h[i*15+j]);}a[i*k+31]=bf(if bias{scale}else{1.0});}
   let b=PackedBf16B::pack(w,k);let mut c=vec![0f32;256];bf16_tile_gemm_16x16_packed(&a,&b,&mut c);
   for i in 0..16{for j in 0..15{h[i*15+j]=act(c[i*16+j]);}}}h};
 let relu=|v:f32|v.max(0.);let prelu=|v:f32|if v>0.{v}else{0.25*v};let tanh=|v:f32|v.tanh();let gelu=|v:f32|0.5*v*(1.+(v*0.7978846).tanh());
 let xs:Vec<Vec<f32>>=(0..200).map(|_|(0..240).map(|_|(r.u()-0.5)*4.).collect()).collect();
 for (name,act,bias) in [("ReLU, bias carried",&relu as &dyn Fn(f32)->f32,true),("PReLU, bias carried",&prelu,true),("ReLU, bias NOT carried",&relu,false),("GELU",&gelu,true),("tanh",&tanh,true)]{
  print!("B {name:24}");
  for s in [2f32,8.,128.,1048576.,3.,7.]{let(mut same,mut n,mut e,mut d)=(0,0,0f64,0f64);for x in &xs{let(p,q)=(run(x,1.,act,true),run(x,s,act,bias));for(p,q)in p.iter().zip(&q){n+=1;same+=((p*s).to_bits()==q.to_bits())as u32;e+=((q/s-p)as f64).powi(2);d+=(*p as f64).powi(2);}}
   print!(" | n={s}: {:.1}% same, rel {:.1e}",100.*same as f64/n as f64,(e/d).sqrt());}
  println!();}

 // D: cost of a third factor: sum_i w[r,i]*n[i]*x[i,j], 16x16 output
 for n in [256usize,4096]{
  let x:Vec<u32>=(0..n*16).map(|_|(r.n()%256)as u32).collect();let cnt:Vec<u32>=(0..n).map(|_|1+(r.n()%7)as u32).collect();let w:Vec<f32>=(0..16*n).map(|_|f(bf(r.u()-0.5))).collect();
  let occ:usize=cnt.iter().sum::<u32>()as usize;let occ32=occ.next_multiple_of(32);
  let mut ae=vec![0u16;16*occ32];let mut be=PackedBf16B::zeroed(occ32);let mut o=0;
  for i in 0..n{for _ in 0..cnt[i]{for q in 0..16{ae[q*occ32+o]=bf(w[q*n+i]);be.data_mut()[PackedBf16B::vnni_index(o,q)]=exact(x[i*16+q]as f32);}o+=1;}}
  let mut ap=vec![0u16;16*2*n];let mut bp=PackedBf16B::zeroed(2*n);
  let a1:Vec<u16>=w.iter().map(|v|bf(*v)).collect();let mut b1=PackedBf16B::zeroed(n);
  for i in 0..n{for q in 0..16{ap[q*2*n+2*i]=bf(w[q*n+i]);ap[q*2*n+2*i+1]=bf(w[q*n+i]);let(h,l)=pair(x[i*16+q]*cnt[i]);bp.data_mut()[PackedBf16B::vnni_index(2*i,q)]=h;bp.data_mut()[PackedBf16B::vnni_index(2*i+1,q)]=l;b1.data_mut()[PackedBf16B::vnni_index(i,q)]=bf((x[i*16+q]*cnt[i])as f32);}}
  let xf:Vec<f32>=(0..n*16).map(|i|(x[i]*cnt[i/16])as f32).collect();
  let truth:Vec<f64>=(0..256).map(|p|(0..n).map(|i|w[(p/16)*n+i]as f64*(x[i*16+p%16]*cnt[i])as f64).sum()).collect();
  let err=|c:&[f32]|(c.iter().zip(&truth).map(|(c,t)|(*c as f64-t).powi(2)).sum::<f64>()/truth.iter().map(|t|t*t).sum::<f64>()).sqrt();
  let mut c=vec![0f32;256];
  let f32path=|c:&mut[f32]|{for rows in 0..2{let mut acc=[F32x16::splat(0.);8];for(i,x)in xf.as_chunks::<16>().0.iter().enumerate(){let v=F32x16::from_array(*x);for q in 0..8{acc[q]=v.mul_add(F32x16::splat(w[(rows*8+q)*n+i]),acc[q]);}}for q in 0..8{c[(rows*8+q)*16..][..16].copy_from_slice(&acc[q].to_array());}}};
  let mut go=|name:&str,g:&dyn Fn(&mut[f32]),bytes:usize|{c.fill(0.);g(&mut c);let e=err(&c);let ns=t(||{c.fill(0.);g(black_box(&mut c));});println!("D N={n} ({occ} occurrences) {name:34} {ns:9.0} ns, {bytes:8} bytes read, rel error {e:.1e}");};
  go("AMX, every occurrence",&|c|bf16_tile_gemm_16x16_packed(&ae,&be,c),2*2*16*occ32);
  go("f32 FMA, count folded in",&f32path,4*2*16*n);
  go("AMX, exact pair",&|c|bf16_tile_gemm_16x16_packed(&ap,&bp,c),2*2*16*2*n);
  go("AMX, one rounded word",&|c|bf16_tile_gemm_16x16_packed(&a1,&b1,c),2*2*16*n);
 }
}
