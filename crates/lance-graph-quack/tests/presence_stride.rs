//! PRESENCE STRIDE through Quack (`ndarray::simd_presence`): the same
//! selection with presence as a resident plane beside the lane, and with
//! presence as a flag inside the record, lowered by Quack and executed by
//! mask-risc. Both must keep exactly the present rows whose field matches.

use lance_graph_mask_risc::{
    execute_into, words_for, Foreign, LaneRef, Out, Planes, Program, Scratch, StridedRef, Value,
};
use lance_graph_quack::{lower, lower_fused, Agg, Cmp, Col, Filter, Mask, Query};

const STRIDE: usize = 64;
const N: usize = 3 * 512 + 37;
/// The flag: bit 2 of byte 12 of the 16-byte view.
const FLAG_BYTE: usize = 12;
const FLAG_BIT: u8 = 2;

struct Fixture {
    bytes: Vec<u8>,
    plane: Vec<u64>,
}

fn fixture() -> Fixture {
    let mut s: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut bytes = vec![0u8; N * STRIDE];
    for b in bytes.iter_mut() {
        *b = next() as u8;
    }
    let mut plane = vec![0u64; words_for(N)];
    for r in 0..N {
        let at = r * STRIDE + FLAG_BYTE;
        // Dead words, full words and scattered rows.
        let present = match (r / 64) % 3 {
            0 => false,
            1 => true,
            _ => next() % 2 == 0,
        };
        if present {
            bytes[at] |= 1 << FLAG_BIT;
            plane[r / 64] |= 1 << (r % 64);
        } else {
            bytes[at] &= !(1 << FLAG_BIT);
        }
    }
    Fixture { bytes, plane }
}

fn count(p: &Program, planes: &Planes<'_>) -> usize {
    let mut s = Scratch::for_program(p, planes.n_rows).expect("addressable");
    match execute_into(p, planes, &Foreign::NONE, &mut s, Out::None).expect("runs") {
        Value::Count(c) => c,
        other => panic!("expected Count, got {other:?}"),
    }
}

/// FAILS IF: the field match under a resident presence plane, the one-pass
/// match with the presence flag inside the record, and an independent count
/// disagree, under either lowering.
#[test]
fn plane_beside_the_lane_and_flag_inside_the_record_select_the_same_rows() {
    let f = fixture();
    let view = StridedRef {
        bytes: &f.bytes,
        first_offset: 0,
        stride: STRIDE,
        records: N,
    };
    let lanes = [LaneRef::Strided(view)];
    let masks: [&[u64]; 1] = [&f.plane];
    let planes = Planes {
        n_rows: N,
        masks: &masks,
        lanes: &lanes,
    };
    // The field: the low nibble of byte 0 equals that of record 1.
    let mut pattern = [0u8; 16];
    let mut care = [0u8; 16];
    pattern[0] = f.bytes[STRIDE] & 0x0F;
    care[0] = 0x0F;
    let want = (0..N)
        .filter(|&r| {
            f.plane[r / 64] >> (r % 64) & 1 == 1 && f.bytes[r * STRIDE] & 0x0F == pattern[0]
        })
        .count();
    assert!(want > 0 && want < N, "vacuous fixture: {want}/{N}");

    let beside = Filter::and([
        Filter::plane(Mask(0)),
        Filter::cmp(Col(0), Cmp::MatchFacet16Strided { pattern, care }),
    ]);
    let inside = Filter::present_in_record(Col(0), pattern, care, FLAG_BYTE, FLAG_BIT);
    for lowering in [lower, lower_fused] {
        let a = lowering(&Query {
            filter: beside.clone(),
            agg: Agg::Count,
        })
        .expect("lowers");
        let b = lowering(&Query {
            filter: inside.clone(),
            agg: Agg::Count,
        })
        .expect("lowers");
        assert_eq!(count(&a, &planes), want, "presence plane beside the lane");
        assert_eq!(count(&b, &planes), want, "presence flag inside the record");
    }

    // Red twin: the flag at the wrong bit selects other rows.
    let wrong = Filter::present_in_record(Col(0), pattern, care, FLAG_BYTE, FLAG_BIT + 1);
    let w = lower(&Query {
        filter: wrong,
        agg: Agg::Count,
    })
    .expect("lowers");
    assert_ne!(count(&w, &planes), want);
}

/// FAILS IF: the flag lands anywhere but the named bit, or presence alone
/// (all-zero field care) is not exactly the plane's population.
#[test]
fn presence_alone_is_the_plane_population() {
    let f = fixture();
    let view = StridedRef {
        bytes: &f.bytes,
        first_offset: 0,
        stride: STRIDE,
        records: N,
    };
    let lanes = [LaneRef::Strided(view)];
    let planes = Planes {
        n_rows: N,
        masks: &[],
        lanes: &lanes,
    };
    let filter = Filter::present_in_record(Col(0), [0; 16], [0; 16], FLAG_BYTE, FLAG_BIT);
    match &filter {
        Filter::Cmp(Col(0), Cmp::MatchFacet16Strided { pattern, care }) => {
            let mut want = [0u8; 16];
            want[FLAG_BYTE] = 1 << FLAG_BIT;
            assert_eq!((*pattern, *care), (want, want));
        }
        other => panic!("unexpected leaf {other:?}"),
    }
    let p = lower(&Query {
        filter,
        agg: Agg::Count,
    })
    .expect("lowers");
    let population: u32 = f.plane.iter().map(|w| w.count_ones()).sum();
    assert_eq!(count(&p, &planes), population as usize);
}
