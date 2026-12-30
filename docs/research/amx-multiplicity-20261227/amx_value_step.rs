// value step of attention: 16 queries, K keys, 64 wide. dense AMX BF16 against a walk over the keys each query keeps
use ndarray::simd::{bf16_tile_gemm_16x16_packed_strided,bf16_tile_gemm_tier,PackedBf16B,F32x16};use std::{hint::black_box,time::Instant};
fn bf(x:f32)->u16{let b=x.to_bits();((b+0x7fff+((b>>16)&1))>>16)as u16}
fn t(mut g:impl FnMut())->f64{let mut b=f64::MAX;for _ in 0..200{let s=Instant::now();g();b=b.min(s.elapsed().as_nanos()as f64)}b}
fn main(){println!("tier {}",bf16_tile_gemm_tier());let mut s=1u64;let mut u=move||{s^=s<<13;s^=s>>7;s^=s<<17;(s>>40)as f32/(1u64<<24)as f32};
for k in[256usize,1024,4096]{let v:Vec<f32>=(0..k*64).map(|_|u()-0.5).collect();let mut b:Vec<PackedBf16B>=(0..4).map(|_|PackedBf16B::zeroed(k)).collect();for i in 0..k{for d in 0..64{b[d/16].data_mut()[PackedBf16B::vnni_index(i,d%16)]=bf(v[i*64+d]);}}
 for f in[1.0f32,0.5,0.25,0.12,0.06,0.03,0.01]{let p:Vec<f32>=(0..16*k).map(|_|if u()<f{u()}else{1e-9}).collect();let pb:Vec<u16>=p.iter().map(|x|bf(*x)).collect();
  let dense=t(||{for q in &b{let mut c=[0f32;256];bf16_tile_gemm_16x16_packed_strided(&pb,k,q,&mut c);black_box(&c);}});
  let th=F32x16::splat(1e-6);
  let walk=t(||{for q in 0..16{let mut a=[F32x16::splat(0.);4];for(g,w)in p[q*k..][..k].as_chunks::<16>().0.iter().enumerate(){let mut m=F32x16::from_array(*w).simd_gt(th).to_bitmask();while m!=0{let i=g*16+m.trailing_zeros()as usize;m&=m-1;let x=F32x16::splat(p[q*k+i]);let row=v[i*64..][..64].as_chunks::<16>().0;for d in 0..4{a[d]=F32x16::from_array(row[d]).mul_add(x,a[d]);}}}black_box(a.map(|a|a.to_array()));}});
  println!("K={k:5} kept {:5.1}%: dense AMX {dense:8.0} ns, walk {walk:8.0} ns",f*100.);}}}
