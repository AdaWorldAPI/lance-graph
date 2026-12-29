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

/// Decode a mono PCM16 RIFF WAV written by `write_wav_i16` back to normalized f64.
pub fn read_wav_i16(path: &Path) -> io::Result<(u32, Vec<f64>)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a RIFF/WAVE file",
        ));
    }
    let mut pos = 12usize;
    let mut sr = 0u32;
    let mut format_ok = false;
    let mut data_range = (0usize, 0usize);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + len > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "chunk exceeds file",
            ));
        }
        if id == b"fmt " && len >= 16 {
            let fmt = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            let ch = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
            let bits = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap());
            sr = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            format_ok = fmt == 1 && ch == 1 && bits == 16;
        } else if id == b"data" {
            data_range = (pos, pos + len);
        }
        pos += len + (len % 2);
    }
    if !format_ok || data_range.1 == 0 || !(data_range.1 - data_range.0).is_multiple_of(2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported PCM16 layout",
        ));
    }
    let mut out = Vec::with_capacity((data_range.1 - data_range.0) / 2);
    for pair in bytes[data_range.0..data_range.1].as_chunks::<2>().0.iter() {
        let v = i16::from_le_bytes(*pair);
        out.push(v as f64 / 32767.0);
    }
    Ok((sr, out))
}

/// Shared-gain listening copies for a pair that must share a bit-identical target tail.
/// ONE linear gain `g` is applied to both files, derived from the common target-tail
/// RMS and capped so the larger peak of EITHER file stays at or below `headroom`
/// (strictly before PCM16 conversion). Returns `(copy_a, copy_b, gain)`.
pub fn shared_pair_listening_copies(
    a: &[f64],
    b: &[f64],
    target_tail_samples: usize,
    target_rms: f64,
    headroom: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let ta = &a[a.len() - target_tail_samples..];
    let tb = &b[b.len() - target_tail_samples..];
    let r_t = 0.5 * (rms(ta) + rms(tb));
    let mut g = if r_t > 1e-12 { target_rms / r_t } else { 1.0 };
    let max_a = a.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let max_b = b.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let peak_scaled = g * max_a.max(max_b);
    if peak_scaled > headroom {
        g *= headroom / peak_scaled;
    }
    let la = a.iter().map(|&x| x * g).collect();
    let lb = b.iter().map(|&x| x * g).collect();
    (la, lb, g)
}
