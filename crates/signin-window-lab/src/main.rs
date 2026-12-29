//! `signin-window < hour.json > gold.jsonl`
//!
//! stdin: `{"tenant": .., "start_us": .., "silver": [..], "gold": [..]}`, the
//! rows of one closed hour as OpenObserve returns them. stdout: the Gold rows
//! still to be written, one per line; nothing when the hour is refused.

use serde_json::Value as Json;
use signin_window_lab::{Hour, HOUR_US};
use std::{error::Error, io::Read, time::SystemTime};

fn main() -> Result<(), Box<dyn Error>> {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let v: Json = serde_json::from_str(&input)?;
    let hour = Hour {
        tenant: v["tenant"].as_str().ok_or("no tenant")?,
        start_us: v["start_us"].as_i64().ok_or("no start_us")?,
        silver: v["silver"].as_array().ok_or("no silver")?,
        gold: v["gold"].as_array().ok_or("no gold")?,
    };
    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?;
    if hour.start_us.saturating_add(HOUR_US) as i128 > now.as_micros() as i128 {
        return Err("the hour is not closed yet".into());
    }
    let rows = hour.gold().map_err(|r| format!("refused: {r:?}"))?;
    for row in rows {
        println!("{row}");
    }
    Ok(())
}
