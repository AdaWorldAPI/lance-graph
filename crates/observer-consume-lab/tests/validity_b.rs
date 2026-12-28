//! Section B: minimum existing borrowing-validity contract and its limits.
//! Reuses DT64 `FrameStore`/`Frame`/`Guards`/`CodeTable` and production `LaneBinding`.

use lance_graph_dt64::dr::{
    CodeRead, CodeSpaceId, CodeTable, Focus, FrameRefusal, FrameRevisions, FrameStore,
    GuardRefusal, MapTable, Scope, ValueKey,
};
use observer_consume_lab::validity::{meaning_at_historical_frame, ValidityWitness};
use observer_consume_lab::{ConsumeRefusal, CurrentRead, LaneView, PresenceSemantics};

fn revs(s: u64, m: u64, c: u64) -> FrameRevisions {
    FrameRevisions {
        source: s,
        relation_map: m,
        coordinates: c,
    }
}

#[test]
fn foreign_owner_reseal_and_structural_generations_are_distinct() {
    let mut fs1 = FrameStore::new(revs(1, 1, 1));
    let fs2 = FrameStore::new(revs(1, 1, 1)); // identical numeric generation numbers, other owner!
    let f1 = fs1.seal();
    let f2 = fs2.seal();

    // 1. Stable positions + equal numeric map_generation, DIFFERENT coordinate owner.
    assert_eq!(fs1.check(&f2), Err(FrameRefusal::ForeignFrame));

    // 2. Re-seal at EQUAL numeric revisions: a value-only generation check would accept it.
    fs1.advance(revs(1, 1, 1));
    assert_eq!(fs1.check(&f1), Err(FrameRefusal::FrameResealed));

    // Current seal f1_new works; positions themselves never changed.
    let f1b = fs1.seal();
    assert_eq!(fs1.check(&f1b), Ok(()));
    let _ = f1b;

    // 3. Source acceptance / withdrawal (source revision advances; positions numerically identical).
    let before_positions = [0u32, 2, 2];
    let f_cur = fs1.seal();
    fs1.advance(revs(2, 1, 1)); // source accepted/withdrawn
    assert_eq!(fs1.check(&f_cur), Err(FrameRefusal::SourceChanged));

    // 4. Append / compaction / rebase affecting coordinate assignment (positions remapped).
    let f_comp = fs1.seal();
    fs1.advance(revs(2, 1, 2)); // coordinates bumped (compaction remaps ordinals)
    assert_eq!(fs1.check(&f_comp), Err(FrameRefusal::CoordinatesChanged));
    assert_eq!(before_positions, [0, 2, 2]); // ordinals slice numerically untouched

    // 5. Relation map change (routing / map rebuild) without position remap.
    let f_map = fs1.seal();
    fs1.advance(revs(2, 2, 2));
    assert_eq!(fs1.check(&f_map), Err(FrameRefusal::MapChanged));
}

#[test]
fn stable_positions_with_changed_code_meaning_and_explicit_historical_replay() {
    let mut frames = FrameStore::new(revs(10, 3, 7));
    let space = CodeSpaceId {
        class: 0x0D2A_0001,
        property: "status".into(),
    };
    let mut codes = CodeTable::<u32>::new(&frames);
    codes
        .advance(
            &mut frames,
            vec![(
                space.clone(),
                vec![
                    (ValueKey("shipped".into()), 10),
                    (ValueKey("paid".into()), 20),
                ],
            )],
        )
        .unwrap();

    let f0 = frames.seal();
    // Raw lane value at position 0 is numeric code 10. Positions stable.
    let lane_codes = [10i32, 20, 10];
    let pos = [0u32];
    let current_f0 = CurrentRead {
        frames: &frames,
        under: &f0,
    };
    let lane = LaneView {
        values: &lane_codes,
        presence: Some(&[0b111]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    let sum_before = observer_consume_lab::sum_ordinals_direct(&lane, &pos, &current_f0).unwrap();
    assert_eq!(sum_before, 10);
    assert_eq!(codes.key(&f0, &space, 10).unwrap().0, "shipped");
    {
        let w = ValidityWitness {
            frames: &frames,
            frame: &f0,
            code_frame: &f0,
        };
        assert_eq!(w.meaning_now(&codes, &space, 10).unwrap().0, "shipped");
    }

    // Code meanings permute (bijection): code 10 now means "paid", code 20 "shipped".
    codes
        .advance(
            &mut frames,
            vec![(
                space.clone(),
                vec![
                    (ValueKey("shipped".into()), 20),
                    (ValueKey("paid".into()), 10),
                ],
            )],
        )
        .unwrap();
    let f1 = frames.seal();

    // Raw positions and raw numeric lane integers are UNCHANGED; numeric sum still 10!
    let current_f1 = CurrentRead {
        frames: &frames,
        under: &f1,
    };
    assert_eq!(
        observer_consume_lab::sum_ordinals_direct(&lane, &pos, &current_f1).unwrap(),
        10
    );
    // Code meaning changed: 10 now resolves to "paid".
    assert_eq!(codes.key(&f1, &space, 10).unwrap().0, "paid");
    // Coordinate revision did NOT move (positions stable) yet old frame is refused current:
    assert_eq!(frames.check(&f0), Err(FrameRefusal::SourceChanged));
    let stale_w = ValidityWitness {
        frames: &frames,
        frame: &f0,
        code_frame: &f0,
    };
    assert!(matches!(
        stale_w.check(),
        Err(observer_consume_lab::validity::ValidityRefusal::Frame(
            FrameRefusal::SourceChanged
        ))
    ));
    assert!(stale_w.meaning_now(&codes, &space, 10).is_err());
    // Explicit historical replay at f0 intentionally still returns the old meaning "shipped".
    assert_eq!(
        meaning_at_historical_frame(&frames, &codes, &f0, &space, 10)
            .unwrap()
            .0,
        "shipped"
    );
}

#[test]
fn code_table_refusals_are_atomic_and_external_dictionary_bypass_is_a_gap() {
    let mut frames = FrameStore::new(revs(1, 1, 1));
    let space = CodeSpaceId {
        class: 1,
        property: "p".into(),
    };
    let mut codes = CodeTable::<u32>::new(&frames);
    codes
        .advance(
            &mut frames,
            vec![(
                space.clone(),
                vec![(ValueKey("a".into()), 1), (ValueKey("b".into()), 2)],
            )],
        )
        .unwrap();
    let good = frames.seal();
    // Non-bijection (two keys -> same code 9) refused with Duplicate and changes nothing.
    let err = codes.advance(
        &mut frames,
        vec![(
            space.clone(),
            vec![(ValueKey("c".into()), 9), (ValueKey("d".into()), 9)],
        )],
    );
    assert_eq!(err, Err(CodeRead::Duplicate));
    assert_eq!(frames.check(&good), Ok(())); // untouched
                                             // Foreign store passed to advance is refused with ForeignStore and changes nothing.
    let mut other_frames = FrameStore::new(revs(1, 1, 1));
    assert_eq!(
        codes.advance(
            &mut other_frames,
            vec![(space.clone(), vec![(ValueKey("e".into()), 5)])]
        ),
        Err(CodeRead::ForeignStore)
    );
    assert_eq!(frames.check(&good), Ok(()));

    // GAP REPORT TO PHYSICAL CUBE OWNER: a raw external dictionary swapped in place
    // WITHOUT CodeTable::advance leaves FrameStore and code_frame untouched.
    let mut external_meaning_table = [100i32, 200];
    let witness = ValidityWitness {
        frames: &frames,
        frame: &good,
        code_frame: &good,
    };
    assert!(witness.check().is_ok());
    external_meaning_table[0] = 999; // changed code meaning outside FrameStore discipline
    assert!(witness.check().is_ok()); // undetectable: no epoch bumped
    assert_eq!(external_meaning_table[0], 999);
    // Conclusion: minimum contract requires code meaning owners to advance CodeTable on
    // the SAME FrameStore (or bind a separate epoch that adapter checks); raw in-place
    // codebook mutation is outside what any existing guard can prove.
}

#[test]
fn guards_separate_focus_and_authorization_scope_from_frame_identity() {
    let fs = FrameStore::new(revs(4, 5, 6));
    let frame = fs.seal();
    let bound_focus = Focus { revision: 11 };
    let bound_scope = Scope { id: 3 };
    // Current frame + matching focus/scope accepted.
    assert!(observer_consume_lab::check_guard_set(
        &fs,
        &frame,
        bound_focus,
        bound_scope,
        (bound_focus, bound_scope)
    )
    .is_ok());
    // Changed focus with SAME scope: FocusChanged, frame itself still valid.
    assert_eq!(
        observer_consume_lab::check_guard_set(
            &fs,
            &frame,
            bound_focus,
            bound_scope,
            (Focus { revision: 12 }, bound_scope)
        ),
        Err(ConsumeRefusal::Guard(GuardRefusal::FocusChanged))
    );
    assert_eq!(fs.check(&frame), Ok(()));
    // Changed authorization scope with same focus: ScopeChanged, and Scope is NOT frame identity.
    assert_eq!(
        observer_consume_lab::check_guard_set(
            &fs,
            &frame,
            bound_focus,
            bound_scope,
            (bound_focus, Scope { id: 99 })
        ),
        Err(ConsumeRefusal::Guard(GuardRefusal::ScopeChanged))
    );
    assert_eq!(fs.check(&frame), Ok(()));
}

#[test]
fn map_table_advance_codes_preserves_positions_but_invalidates_semantic_identity() {
    // Exact `MapTable::advance_codes` path (not direct CodeTable::advance): bumps
    // `revisions().source` by 1 while `coordinates` and numeric positions stay put.
    let mut table = MapTable::new(5, 3);
    let mut codes = CodeTable::<u32>::new(table.frames());
    let space = CodeSpaceId {
        class: 0x0D2A_0002,
        property: "status".into(),
    };
    table
        .advance_codes(
            &mut codes,
            vec![(
                space.clone(),
                vec![
                    (ValueKey("shipped".into()), 10),
                    (ValueKey("paid".into()), 20),
                ],
            )],
        )
        .unwrap();

    let f0 = table.seal();
    let revs0 = table.revisions();
    let positions = [0u32, 0]; // structural positions over code lane [10, 10]
    let lane_codes = [10i32, 20, 10];
    let lane = LaneView {
        values: &lane_codes,
        presence: Some(&[0b111]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    assert_eq!(
        observer_consume_lab::sum_ordinals_direct(
            &lane,
            &positions,
            &CurrentRead {
                frames: table.frames(),
                under: &f0,
            },
        )
        .unwrap(),
        20
    );

    // Permute code meanings via MapTable::advance_codes.
    table
        .advance_codes(
            &mut codes,
            vec![(
                space.clone(),
                vec![
                    (ValueKey("shipped".into()), 20),
                    (ValueKey("paid".into()), 10),
                ],
            )],
        )
        .unwrap();

    let revs1 = table.revisions();
    assert_eq!(revs1.source, revs0.source + 1);
    assert_eq!(revs1.coordinates, revs0.coordinates);
    assert_eq!(revs1.relation_map, revs0.relation_map);
    assert_eq!(positions, [0u32, 0]); // structural ordinals untouched
    assert_eq!(table.frames().check(&f0), Err(FrameRefusal::SourceChanged));

    // Fresh current seal folds the SAME numeric sum 20, yet code 10 means "paid".
    let f1 = table.seal();
    assert_eq!(
        observer_consume_lab::sum_ordinals_direct(
            &lane,
            &positions,
            &CurrentRead {
                frames: table.frames(),
                under: &f1,
            },
        )
        .unwrap(),
        20
    );
    assert_eq!(codes.key(&f1, &space, 10).unwrap().0, "paid");

    // Neither a fully stale witness NOR mixed fresh-under / stale-code_frame
    // (or stale-under / fresh-code_frame) passes current semantic identity.
    for (data_f, code_f) in [(&f0, &f0), (&f1, &f0), (&f0, &f1)] {
        let w = ValidityWitness {
            frames: table.frames(),
            frame: data_f,
            code_frame: code_f,
        };
        assert!(matches!(
            w.check(),
            Err(observer_consume_lab::validity::ValidityRefusal::Frame(
                FrameRefusal::SourceChanged
            ))
        ));
        assert!(w.meaning_now(&codes, &space, 10).is_err());
    }

    // Historical code meaning is reachable ONLY by explicit historical replay.
    assert_eq!(
        meaning_at_historical_frame(table.frames(), &codes, &f0, &space, 10)
            .unwrap()
            .0,
        "shipped"
    );

    // Atomic refusal on MapTable::advance_codes: non-bijection leaves BOTH
    // revisions and current code meaning and frame currency untouched.
    let err = table
        .advance_codes(
            &mut codes,
            vec![(
                space.clone(),
                vec![
                    (ValueKey("shipped".into()), 10),
                    (ValueKey("paid".into()), 10), // duplicate code 10
                ],
            )],
        )
        .unwrap_err();
    assert_eq!(err, CodeRead::Duplicate);
    assert_eq!(table.revisions(), revs1);
    assert_eq!(table.frames().check(&f1), Ok(()));
    assert_eq!(codes.key(&f1, &space, 10).unwrap().0, "paid");
}
