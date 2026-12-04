//! The EasyOCR recognizer against the LiteRT reference kernels: the
//! certification gates. Needs `fixtures/easyocr/recognizer.tflite` and the
//! oracle dumps (`tools/oracle.py`), so the test is `#[ignore]`d.

use std::path::Path;

use lance_graph_contract::epistemic_state5::Certification3;
use tflite_harvest_probe::certify::{
    certify_sites, compare, graph_output, intervene, plan, run_plan,
};
use tflite_harvest_probe::exec::Prepared;
use tflite_harvest_probe::fixtures::{load_stratum, strata_dirs};
use tflite_harvest_probe::kernels::{Config, Rounding};
use tflite_harvest_probe::lanes::Lane;
use tflite_harvest_probe::model::{decode, Builtin};

#[test]
#[ignore = "needs fixtures/easyocr (tools/oracle.py)"]
fn the_certified_plan_reproduces_the_reference_and_each_choice_is_load_bearing() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/easyocr");
    let bytes = std::fs::read(root.join("recognizer.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(
        &model,
        Config {
            rounding: Rounding::Double,
        },
    )
    .expect("prepare");
    let dirs = strata_dirs(&root);
    assert!(
        dirs.len() >= 2,
        "need at least two strata, found {}",
        dirs.len()
    );
    let strata: Vec<_> = dirs
        .iter()
        .map(|d| load_stratum(d, model.subgraphs[0].tensors.len()).1)
        .collect();

    let mut regs = certify_sites(&p, &strata).expect("certify");
    let choice: Vec<Lane> = plan(&regs)
        .into_iter()
        .map(|c| c.expect("every site has an exact lane"))
        .collect();

    // The rounding mode is per operator in the reference build: convolutions
    // only under double rounding, fully connected only under single.
    for r in &regs {
        match r.op {
            Builtin::Conv2d => {
                assert_eq!(
                    r.exact() >> Lane::Double.w() & 1,
                    1,
                    "site {} conv: W1 exact",
                    r.site
                );
                assert_eq!(
                    r.exact() >> Lane::Single.w() & 1,
                    0,
                    "site {} conv: W2 not exact",
                    r.site
                );
                assert_eq!(
                    r.level(Lane::Single),
                    Some(Certification3::Related),
                    "site {}: within one code",
                    r.site
                );
            }
            Builtin::FullyConnected => {
                assert_eq!(
                    r.exact() >> Lane::Single.w() & 1,
                    1,
                    "site {} fc: W2 exact",
                    r.site
                );
                assert_eq!(
                    r.exact() >> Lane::Double.w() & 1,
                    0,
                    "site {} fc: W1 not exact",
                    r.site
                );
            }
            _ => {}
        }
    }

    // The plan reproduces every stratum's output exactly.
    let out = graph_output(&p);
    let input = model.subgraphs[0].inputs[0] as usize;
    for (d, s) in dirs.iter().zip(&strata) {
        let vals = run_plan(&p, &choice, s.tensors[input].clone().unwrap()).expect("run");
        let c = compare(
            vals[out].as_ref().unwrap(),
            s.tensors[out].as_ref().unwrap(),
        );
        assert_eq!(c.equal, c.total, "{}: output", d.display());
    }

    // Interventions: can fire (some site promoted) and can stay silent (some
    // site with a non-exact alternative is not promoted).
    let promoted = intervene(&p, &mut regs, &choice, &strata).expect("intervene");
    assert!(!promoted.is_empty(), "no intervention changed the output");
    let silent = regs.iter().filter(|r| {
        let alt = Lane::ALL
            .iter()
            .any(|l| r.judged() >> l.w() & 1 == 1 && r.exact() >> l.w() & 1 == 0);
        alt && !promoted.contains(&r.site)
    });
    assert!(
        silent.count() > 0,
        "every intervention fired: the gate does not discriminate"
    );
    for &s in &promoted {
        assert_eq!(regs[s].level(choice[s]), Some(Certification3::Causes));
    }

    // lut9: the odd-table lane runs where the table is odd (the MUL by a
    // constant with zero points 0) and is exact there; elsewhere it refuses.
    let lut9_sites: Vec<&_> = regs
        .iter()
        .filter(|r| r.judged() >> Lane::Lut9.w() & 1 == 1)
        .collect();
    assert!(!lut9_sites.is_empty(), "lut9 never applied");
    for r in &lut9_sites {
        assert_eq!(
            r.op,
            Builtin::Mul,
            "site {}: only the MUL table is odd",
            r.site
        );
        assert_eq!(
            r.exact() >> Lane::Lut9.w() & 1,
            1,
            "site {}: lut9 exact",
            r.site
        );
    }
    let refused: usize = regs.iter().map(|r| r.lut.lut9_refused).sum();
    assert!(
        refused > 0,
        "lut9 refused nothing: the odd check does not discriminate"
    );
}
