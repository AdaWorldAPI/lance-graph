//! lut9 / lut_u8 timing at the EasyOCR site-2 size (51 200 codes), the only
//! functions whose machine code differs between the two ndarray pins.
use std::hint::black_box;
use std::time::Instant;
fn main() {
    let n: usize = 51_200;
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mags: Vec<u8> = (0..n).map(|_| next() as u8).collect();
    let pres: Vec<u64> = (0..n.div_ceil(64)).map(|_| next()).collect();
    let table: [u8; 256] = core::array::from_fn(|i| (i as u8).wrapping_mul(37));
    let (mut om, mut op, mut ou) = (vec![0u8; n], vec![0u64; n.div_ceil(64)], vec![0u8; n]);
    let mut t9 = f64::INFINITY; let mut tu = f64::INFINITY;
    for _ in 0..200 {
        let t = Instant::now(); ndarray::simd::lut9(black_box(&mags), black_box(&pres), &table, &mut om, &mut op); t9 = t9.min(t.elapsed().as_nanos() as f64);
        let t = Instant::now(); ndarray::simd::lut_u8(black_box(&mags), &table, &mut ou); tu = tu.min(t.elapsed().as_nanos() as f64);
    }
    let check: u64 = om.iter().map(|&b| b as u64).sum::<u64>() ^ op.iter().fold(0, |a, &b| a ^ b) ^ ou.iter().map(|&b| b as u64).sum::<u64>();
    println!("lut9 {:.3} ns/code  lut_u8 {:.3} ns/code  check {check:#x}", t9 / n as f64, tu / n as f64);
}
