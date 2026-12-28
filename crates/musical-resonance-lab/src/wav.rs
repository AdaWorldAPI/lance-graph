//! WAV I/O (PCM16 and float32) plus explicit, separately-labelled level matching.
//! Analysis paths never apply level matching; listening copies report their gain.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

pub fn rms(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// Returns a listening copy scaled to `target_rms` plus the applied linear gain.
/// Callers must keep the original measurement signal and record this gain.
pub fn level_matched_listening_copy(original: &[f64], target_rms: f64) -> (Vec<f64>, f64) {
    let r = rms(original);
    let gain = if r > 1e-12 { target_rms / r } else { 1.0 };
    (original.iter().map(|&x| x * gain).collect(), gain)
}

fn write_header(
    file: &mut File,
    sr: u32,
    channels: u16,
    bits: u16,
    data_len: u32,
    format: u16,
) -> io::Result<()> {
    file.write_all(b"RIFF")?;
    file.write_all(&(36 + data_len).to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&format.to_le_bytes())?;
    file.write_all(&channels.to_le_bytes())?;
    file.write_all(&sr.to_le_bytes())?;
    let block_align = channels * (bits / 8);
    file.write_all(&(sr * block_align as u32).to_le_bytes())?;
    file.write_all(&block_align.to_le_bytes())?;
    file.write_all(&bits.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_len.to_le_bytes())?;
    Ok(())
}

pub fn write_wav_i16(path: &Path, sr: u32, samples: &[f64]) -> io::Result<()> {
    let mut f = File::create(path)?;
    write_header(&mut f, sr, 1, 16, (samples.len() * 2) as u32, 1)?;
    let mut buf = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-0.999, 0.999) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf)
}

pub fn write_wav_f32(path: &Path, sr: u32, samples: &[f64]) -> io::Result<()> {
    let mut f = File::create(path)?;
    write_header(&mut f, sr, 1, 32, (samples.len() * 4) as u32, 3)?;
    let mut buf = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        buf.extend_from_slice(&(s as f32).to_le_bytes());
    }
    f.write_all(&buf)
}
