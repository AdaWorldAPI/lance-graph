//! `weather-gold-lab <dir from fetch.py> <gold.bin>`: every month of the
//! archive through the recipe, gold written as little-endian i64 sums shaped
//! `(month, pair, cell, hour, 6)`. `verify.py` checks it against numpy.

use std::{fs::File, io::Write, os::unix::fs::FileExt};
use weather_gold_lab::*;

/// Six-hourly steps from 1959-01-01 00:00 UTC to 2023-01-10 18:00.
const STEPS: usize = 93_544;

struct Lane {
    file: File,
    start: u64,
    cells: usize,
}

impl Lane {
    fn open(dir: &str, v: &str) -> R<Lane> {
        let file = File::open(format!("{dir}/{v}.npy"))?;
        let mut h = [0u8; 10];
        file.read_exact_at(&mut h, 0)?;
        let start = 10 + u64::from(u16::from_le_bytes([h[8], h[9]]));
        let bytes = (file.metadata()?.len() - start) as usize;
        if &h[..6] != b"\x93NUMPY" || bytes == 0 || !bytes.is_multiple_of(STEPS * 2) {
            return Err(format!("{v}.npy: not {STEPS} steps of i16").into());
        }
        let cells = bytes / (STEPS * 2);
        Ok(Lane { file, start, cells })
    }

    fn read(&self, a: usize, b: usize) -> R<Vec<i16>> {
        let mut buf = vec![0u8; (b - a) * self.cells * 2];
        let at = self.start + (a * self.cells * 2) as u64;
        self.file.read_exact_at(&mut buf, at)?;
        let (pairs, _) = buf.as_chunks::<2>();
        Ok(pairs.iter().map(|x| i16::from_le_bytes(*x)).collect())
    }
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let [_, dir, out] = &a[..] else {
        return Err("usage: weather-gold-lab <dir> <gold.bin>".into());
    };
    let lanes = ["t2m", "u10", "v10", "msl", "cloud"]
        .iter()
        .map(|v| Lane::open(dir, v))
        .collect::<R<Vec<_>>>()?;
    let cells = lanes[0].cells;
    if lanes.iter().any(|l| l.cells != cells) {
        return Err("the lanes differ in grid size".into());
    }
    let (groups, prof) = (cells * 4, profile()?);
    let sites = sites(groups);
    let mut f = std::io::BufWriter::new(File::create(out)?);
    let (mut s, mut seen, mut refused, mut kept, mut months) = (0, 0u64, 0u64, 0u64, 0u32);
    while s < STEPS {
        let ym = year_month(s / 4);
        let mut b = s;
        while b < STEPS && year_month(b / 4) == ym {
            b += 1;
        }
        let v = lanes.iter().map(|l| l.read(s, b)).collect::<R<Vec<_>>>()?;
        let mut rows: Vec<Row> = Vec::with_capacity((b - s) * cells * 102 / 100);
        for i in 0..(b - s) * cells {
            let site = &sites[i % cells * 4 + (s + i / cells) % 4];
            let x = [v[0][i], v[1][i], v[2][i], v[3][i], v[4][i]];
            rows.push(silver(rows.len() as i64 + 1, site, x));
            if i % 101 == 0 {
                refused += 1;
                rows.push(junk(rows.len() as i64 + 1, site));
            }
        }
        let t = table(&prof, &rows)?;
        let r = compile(&recipe(), &t)?;
        for (i, pair) in PAIRS.into_iter().enumerate() {
            for m in gold(&t, &r, pair, groups)? {
                kept += if i == 0 { m.n } else { 0 };
                let sq = [i64::try_from(m.sum_x_sq)?, i64::try_from(m.sum_y_sq)?];
                let xy = i64::try_from(m.sum_xy)?;
                for x in [m.n as i64, m.sum_x, m.sum_y, sq[0], sq[1], xy] {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
        }
        seen += rows.len() as u64;
        months += 1;
        s = b;
    }
    f.flush()?;
    println!("{months} months, {cells} cells: {seen} silver rows, {refused} flagged rows planted, {kept} kept");
    Ok(())
}
