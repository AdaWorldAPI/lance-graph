//! `ResidentW0`: what it takes from the board, what it reads from the log, and
//! what it refuses. The log here is a list of versions in memory.

use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::scheduler::DatasetVersion as V;
use lance_graph_flow::cycle::{Landing, W0Source};
use lance_graph_flow::resident::{ResidentError, ResidentW0, W0Log};
use lance_graph_thought_git::spaces::row_bytes;

type Images = Vec<(u64, Vec<u8>)>;

#[derive(Default)]
struct Log {
    /// The images of version 1, 2, ...
    versions: Vec<Images>,
    /// Every read, as `(after, at)`.
    reads: Vec<(u64, u64)>,
    /// Give this many images, then fail. Once.
    breaks_after: Option<usize>,
}

impl W0Log for Log {
    type Error = &'static str;

    async fn landed(
        &mut self,
        after: V,
        at: V,
        each: &mut dyn FnMut(u64, &[u8]),
    ) -> Result<(), &'static str> {
        self.reads.push((after.0, at.0));
        let stop = self.breaks_after.take();
        let images = self.versions[after.0 as usize..at.0 as usize].iter();
        for (n, (row, image)) in images.flatten().enumerate() {
            if stop == Some(n) {
                return Err("broken off");
            }
            each(*row, image);
        }
        Ok(())
    }
}

fn base() -> Vec<NodeRow> {
    (0..8u32)
        .map(|i| NodeRow {
            key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
            edges: EdgeBlock::default(),
            value: [i as u8; 480],
        })
        .collect()
}

/// Row `row` with `x` in its first edge byte and its last value byte.
fn image(row: u64, x: u8) -> (u64, Vec<u8>) {
    let mut b = row_bytes(&base()[row as usize]);
    (b[16], b[511]) = (x, x);
    (row, b.to_vec())
}

fn landing(version: u64, rows: &[(u64, u8)]) -> Landing {
    Landing {
        version: V(version),
        rows: rows.iter().map(|&(r, x)| image(r, x)).collect(),
    }
}

fn source(versions: &[&[(u64, u8)]]) -> ResidentW0<Log> {
    let images = |v: &&[(u64, u8)]| v.iter().map(|&(r, x)| image(r, x)).collect();
    let versions = versions.iter().map(images).collect();
    let log = Log {
        versions,
        ..Log::default()
    };
    ResidentW0::new(base(), V(0), log)
}

fn ask(s: &mut ResidentW0<Log>, at: u64) -> Result<Vec<[u8; 512]>, ResidentError<&'static str>> {
    let rows = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(s.rows(V(at)))?;
    Ok(rows.iter().map(row_bytes).collect())
}

/// The base rows with `changed` written over them.
fn with(changed: &[(u64, u8)]) -> Vec<[u8; 512]> {
    let mut out: Vec<[u8; 512]> = base().iter().map(row_bytes).collect();
    for &(row, x) in changed {
        out[row as usize] = image(row, x).1.try_into().unwrap();
    }
    out
}

/// FAILS IF: what the board published is read back from the log, a row it did
/// not change changes, or the bytes of its edges or its value are lost.
#[test]
fn own_landings_are_never_read_back() {
    let mut s = source(&[]);
    assert_eq!(ask(&mut s, 0).unwrap(), with(&[]));
    s.landed(landing(1, &[(2, 50), (3, 51)]));
    assert_eq!(ask(&mut s, 1).unwrap(), with(&[(2, 50), (3, 51)]));
    s.landed(landing(2, &[(3, 60)]));
    s.landed(landing(3, &[(5, 61)]));
    let want = with(&[(2, 50), (3, 60), (5, 61)]);
    assert_eq!(ask(&mut s, 3).unwrap(), want);
    assert_eq!(ask(&mut s, 3).unwrap(), want, "asked again");
    assert_eq!((s.at(), s.log().reads.len()), (V(3), 0));
}

/// FAILS IF: a replay copies W0 instead of changing the rows it holds, or
/// changes rows that somebody still reads.
#[test]
fn w0_moves_in_place_unless_somebody_still_reads_it() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let mut s = source(&[]);
    let first = rt.block_on(s.rows(V(0))).unwrap();
    let place = first.as_ptr();
    drop(first);
    s.landed(landing(1, &[(2, 50)]));
    let second = rt.block_on(s.rows(V(1))).unwrap();
    assert_eq!(second.as_ptr(), place);
    s.landed(landing(2, &[(2, 60)]));
    let third = rt.block_on(s.rows(V(2))).unwrap();
    assert_eq!((second[2].value[479], third[2].value[479]), (50, 60));
}

/// FAILS IF: a landing of somebody else is missed, before, between or after the
/// board's own; an own landing is written over a newer one; or more is read
/// than what is missing.
#[test]
fn what_the_board_did_not_publish_comes_from_the_log() {
    let log: &[&[(u64, u8)]] = &[&[(2, 10)], &[(2, 20), (4, 21)], &[(4, 30)]];
    let end = with(&[(2, 20), (4, 30)]);
    let own = |n: u64| landing(n, log[n as usize - 1]);
    for (published, reads) in [
        (vec![], vec![(0, 3)]),
        (vec![1], vec![(1, 3)]),
        (vec![1, 2], vec![(2, 3)]),
        (vec![1, 2, 3], vec![]),
        (vec![1, 3], vec![(1, 3)]),
        (vec![2, 3], vec![(0, 3)]),
        (vec![3], vec![(0, 3)]),
    ] {
        let mut s = source(log);
        for &n in &published {
            s.landed(own(n));
        }
        assert_eq!(ask(&mut s, 3).unwrap(), end, "{published:?}");
        assert_eq!(s.log().reads, reads, "{published:?}");
    }
    // Published over version 0, but somebody else came first: Lance put it at
    // version 2, and version 1 is only in the log.
    let mut s = source(log);
    s.landed(landing(2, log[1]));
    assert_eq!(ask(&mut s, 2).unwrap(), with(&[(2, 20), (4, 21)]));
    assert_eq!(s.log().reads, [(0, 2)]);
}

/// FAILS IF: a landing above the version asked for is shown, or it is lost.
#[test]
fn a_landing_above_the_version_asked_for_waits_for_the_log() {
    let mut s = source(&[&[(2, 10)], &[(2, 20)]]);
    s.landed(landing(1, &[(2, 10)]));
    s.landed(landing(2, &[(2, 20)]));
    assert_eq!(ask(&mut s, 1).unwrap(), with(&[(2, 10)]));
    assert_eq!(ask(&mut s, 2).unwrap(), with(&[(2, 20)]));
}

/// FAILS IF: a read that broke off is taken for a whole one, the next one does
/// not start where W0 is complete, or half-written rows are given out.
#[test]
fn a_read_that_breaks_off_is_repeated() {
    let log = Log {
        versions: vec![vec![image(2, 10)], vec![image(2, 20), image(4, 21)]],
        breaks_after: Some(1),
        ..Log::default()
    };
    let mut s = ResidentW0::new(base(), V(0), log);
    s.landed(landing(1, &[(2, 10)]));
    assert_eq!(ask(&mut s, 2), Err(ResidentError::Log("broken off")));
    assert_eq!(s.at(), V(1), "the landing of the board is in");
    let behind = ResidentError::Behind {
        asked: V(1),
        held: V(2),
    };
    assert_eq!(ask(&mut s, 1), Err(behind), "row 2 is already newer");
    assert_eq!(ask(&mut s, 2).unwrap(), with(&[(2, 20), (4, 21)]));
    assert_eq!(s.log().reads, [(1, 2), (1, 2)]);
}

/// FAILS IF: W0 goes back to a version it has overwritten.
#[test]
fn w0_does_not_go_back() {
    let mut s = source(&[&[(2, 10)], &[(2, 20)]]);
    ask(&mut s, 2).unwrap();
    let behind = ResidentError::Behind {
        asked: V(1),
        held: V(2),
    };
    assert_eq!(ask(&mut s, 1), Err(behind));
    assert_eq!(ask(&mut s, 2).unwrap(), with(&[(2, 20)]), "still usable");
}

/// FAILS IF: an image that does not fit W0 is written, skipped in silence, or
/// ends in a panic, from the log or from the board.
#[test]
fn an_image_that_does_not_fit_is_refused() {
    let (row, good) = image(2, 10);
    let mut other_key = good.clone();
    other_key[15] ^= 1;
    for (at, bytes) in [
        (8, good.clone()),
        (u64::MAX, good.clone()),
        (3, good.clone()),
        (row, other_key),
        (row, good[..511].to_vec()),
        (row, Vec::new()),
    ] {
        let refused = Err(ResidentError::Image { row: at });
        let mut s = source(&[&[]]);
        s.landed(Landing {
            version: V(1),
            rows: vec![(at, bytes.clone())],
        });
        assert_eq!(ask(&mut s, 1), refused, "from the board");
        let log = Log {
            versions: vec![vec![image(1, 9), (at, bytes)]],
            ..Log::default()
        };
        let mut s = ResidentW0::new(base(), V(0), log);
        assert_eq!(ask(&mut s, 1), refused, "from the log");
        assert_eq!(s.at(), V(0));
    }
}
