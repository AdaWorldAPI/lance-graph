//! PRESENCE STRIDE at `LaneBinding::borrow_all_present`: one check hands back
//! every bound lane WITH the presence plane the source holds for it (the same
//! admitted address, frame, row order and scope), and that plane is applied
//! by one AND in the same pass (`MaskOp::Pred { under }`). No position list is
//! built. The same plane's live tiles (`live_tiles`, `ndarray::simd_presence`)
//! are the tiles worth visiting on read. A DR advance writes every CHANGED
//! tile instead, including one whose last present row was cleared.

use lance_graph_intake::{ShapeConfig, Table};
use lance_graph_mask_risc::{
    execute_into, live_tiles, Foreign, LaneRef, MaskOp, Operand, Out, Planes, Pred, Program,
    Scratch, Terminal, Value,
};

const CLASS: u32 = 0x2B07_0F16;
const N: usize = 300;

/// `v` is absent for every row of 64-row tile 1, and for every seventh row
/// elsewhere; `w` is always present.
fn rows() -> Vec<[Option<String>; 3]> {
    (0..N)
        .map(|r| {
            let v = (!((64..128).contains(&r) || r.is_multiple_of(7)))
                .then(|| ((r * 37) % 5).to_string());
            [Some(r.to_string()), v, Some(((r * 11) % 3).to_string())]
        })
        .collect()
}

fn v_present(r: usize) -> bool {
    !((64..128).contains(&r) || r.is_multiple_of(7))
}

/// FAILS IF: a lane borrowed with its presence plane, filtered under that
/// plane, keeps other rows than the present rows that match, or the plane's
/// live tiles differ from the tiles that hold a present row.
#[test]
fn borrow_all_present_hands_each_lane_with_the_plane_that_gates_it() {
    let rows = rows();
    let cells: Vec<Vec<Option<&str>>> = rows
        .iter()
        .map(|r| r.iter().map(|c| c.as_deref()).collect())
        .collect();
    let config = ShapeConfig {
        key: Some("row".to_owned()),
        ..ShapeConfig::default()
    };
    let t = Table::from_rows("events", CLASS, &["row", "v", "w"], &cells, &config).unwrap();
    let w = t.witness();
    let lanes = w
        .binding
        .borrow_all_present(w.store, w.view, w.frames, w.source)
        .expect("one check admits every lane");

    let mut checked = 0;
    for item in lanes {
        let (field, lane, plane) = item.expect("lane and plane");
        if field != 1 {
            continue;
        }
        // `v == 2` under v's own presence plane: one AND in the same pass.
        let want = (0..N)
            .filter(|&r| v_present(r) && (r * 37) % 5 == 2)
            .count();
        let (pred, kind) = match lane {
            LaneRef::I32(_) => (Pred::EqI32 { lane: 0, v: 2 }, "i32"),
            LaneRef::U32(_) => (Pred::EqU32 { lane: 0, v: 2 }, "u32"),
            other => panic!("unexpected lane {other:?}"),
        };
        let masks: [&[u64]; 1] = [plane];
        let lane_refs = [lane];
        let planes = Planes {
            n_rows: N,
            masks: &masks,
            lanes: &lane_refs,
        };
        let p = Program::new(
            vec![MaskOp::Pred {
                pred,
                under: Some(Operand::Plane(0)),
                dst: 0,
            }],
            Terminal::Count {
                mask: Operand::Scratch(0),
            },
        );
        let mut s = Scratch::for_program(&p, N).unwrap();
        let got = execute_into(&p, &planes, &Foreign::NONE, &mut s, Out::None).unwrap();
        assert_eq!(
            got,
            Value::Count(want),
            "{kind} lane under its presence plane"
        );

        // Red twin: `v != 2` WITHOUT the plane counts the absent rows too (an
        // absent cell's stored value is 0, and `0 != 2`); under the plane it
        // keeps only present rows.
        let ne = |under| {
            let pred = match lane {
                LaneRef::I32(_) => Pred::NeI32 { lane: 0, v: 2 },
                _ => Pred::NeU32 { lane: 0, v: 2 },
            };
            let p = Program::new(
                vec![MaskOp::Pred {
                    pred,
                    under,
                    dst: 0,
                }],
                Terminal::Count {
                    mask: Operand::Scratch(0),
                },
            );
            let mut s = Scratch::for_program(&p, N).unwrap();
            execute_into(&p, &planes, &Foreign::NONE, &mut s, Out::None).unwrap()
        };
        let present_ne = (0..N)
            .filter(|&r| v_present(r) && (r * 37) % 5 != 2)
            .count();
        assert_eq!(ne(Some(Operand::Plane(0))), Value::Count(present_ne));
        assert_ne!(
            ne(None),
            Value::Count(present_ne),
            "presence must remove the absent rows"
        );

        // The read-side tile set: tiles with a present row.
        let dr64: Vec<usize> = live_tiles(plane, 1).collect();
        let want64: Vec<usize> = (0..N.div_ceil(64))
            .filter(|&t| (t * 64..(t * 64 + 64).min(N)).any(v_present))
            .collect();
        assert_eq!(dr64, want64);
        assert!(!dr64.contains(&1), "tile 1 holds no present row");
        assert_eq!(live_tiles(plane, 4).collect::<Vec<_>>(), [0, 1]);
        checked += 1;
    }
    assert_eq!(checked, 1, "field v was borrowed");
}
