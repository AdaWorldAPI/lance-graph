//! KAF-1, algebra half: can egglog derive `B op Da = B op Db  =>  Da = Db`
//! from the operator's axioms alone, without being given the law?
use egglog::{CommandOutput, EGraph};

/// Axioms of an abelian group of exponent 2 (bitwise XOR), and of a
/// bounded semilattice (bitwise OR) as the negative control. Neither set
/// contains the cancellation law.
fn axioms(op: &str) -> String {
    let common = format!(
        "(datatype V (Atom String) (Zero) ({op} V V))
         (ruleset ax)
         (rewrite ({op} a b) ({op} b a) :ruleset ax)
         (rewrite ({op} ({op} a b) c) ({op} a ({op} b c)) :ruleset ax)
         (rewrite ({op} a ({op} b c)) ({op} ({op} a b) c) :ruleset ax)
         (rewrite ({op} a (Zero)) a :ruleset ax)"
    );
    let own = if op == "Xor" {
        "(rewrite (Xor a a) (Zero) :ruleset ax)"
    } else {
        "(rewrite (Or a a) a :ruleset ax)"
    };
    format!("{common}\n{own}\n")
}

const ATOMS: [&str; 3] = ["B", "Da", "Db"];

/// One arm: premise `B op Da = B op Db`, optional seed contexts, saturate,
/// then ask egglog to prove `Da = Db`.
fn arm(op: &str, seed: Option<&str>) -> Result<String, String> {
    let mut eg = EGraph::new_with_proofs();
    let mut text = axioms(op);
    let lhs = format!("({op} (Atom \"B\") (Atom \"Da\"))");
    let rhs = format!("({op} (Atom \"B\") (Atom \"Db\"))");
    text.push_str(&format!("(let l {lhs})\n(let r {rhs})\n(union l r)\n"));
    if let Some(t) = seed {
        // The same context applied to both sides: `t op ·`.
        text.push_str(&format!(
            "(let sl ({op} (Atom \"{t}\") l))\n(let sr ({op} (Atom \"{t}\") r))\n"
        ));
    }
    text.push_str("(run-schedule (saturate (run ax)))\n");
    eg.parse_and_run_program(None, &text)
        .map_err(|e| e.to_string())?;
    let outs = eg
        .parse_and_run_program(None, "(prove (= (Atom \"Da\") (Atom \"Db\")))")
        .map_err(|e| e.to_string())?;
    for o in &outs {
        if let CommandOutput::ProveExists {
            proof_store,
            proof_id,
        } = o
        {
            return Ok(proof_store.proof_to_string(*proof_id));
        }
    }
    Err("no proof".into())
}

/// A lifted candidate: premise `Xor(base, l) = Xor(base, r)`, then the same
/// bounded seed search over the candidate's own atoms, then `l = r`.
fn candidate(op: &str, base: &str, l: &str, r: &str) -> Option<(String, usize)> {
    let atom = |s: &str| format!("(Atom {s:?})");
    for seed in [None, Some(base), Some(l), Some(r)] {
        let mut eg = EGraph::new_with_proofs();
        let mut text = axioms(op);
        text.push_str(&format!(
            "(let l ({op} {b} {a}))\n(let r ({op} {b} {c}))\n(union l r)\n",
            b = atom(base),
            a = atom(l),
            c = atom(r)
        ));
        if let Some(t) = seed {
            text.push_str(&format!(
                "(let sl ({op} {t} l))\n(let sr ({op} {t} r))\n",
                t = atom(t)
            ));
        }
        text.push_str("(run-schedule (saturate (run ax)))\n");
        if eg.parse_and_run_program(None, &text).is_err() {
            continue;
        }
        let goal = format!("(prove (= {} {}))", atom(l), atom(r));
        if let Ok(outs) = eg.parse_and_run_program(None, &goal) {
            for o in &outs {
                if let CommandOutput::ProveExists {
                    proof_store,
                    proof_id,
                } = o
                {
                    let seed = seed.map_or("none".to_string(), str::to_string);
                    return Some((seed, proof_store.proof_to_string(*proof_id).len()));
                }
            }
        }
    }
    None
}

fn main() {
    if let Some(path) = std::env::args().nth(1) {
        // candidates from lift.py --emit: function, base, left, right
        let text = std::fs::read_to_string(&path).expect("candidates file");
        for line in text.lines().filter(|l| !l.is_empty()) {
            let f: Vec<&str> = line.split('\t').collect();
            for op in ["Xor", "Or"] {
                match candidate(op, f[1], f[2], f[3]) {
                    Some((seed, n)) => println!(
                        "{} [{op}]: PROVED left = right (seed {seed}, {n}-byte proof)",
                        f[0]
                    ),
                    None => println!("{} [{op}]: not proved", f[0]),
                }
            }
        }
        return;
    }
    for op in ["Xor", "Or"] {
        let r = arm(op, None);
        println!(
            "{op} no seed: {}",
            r.as_ref()
                .map(|p| format!("PROVED ({} bytes)", p.len()))
                .unwrap_or_else(|e| format!("not proved: {}", first_line(e)))
        );
        for t in ATOMS {
            let r = arm(op, Some(t));
            println!(
                "{op} seed `{t} {op} .`: {}",
                r.as_ref()
                    .map(|p| format!("PROVED ({} bytes)", p.len()))
                    .unwrap_or_else(|e| format!("not proved: {}", first_line(e)))
            );
        }
    }
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").chars().take(160).collect()
}

#[cfg(test)]
mod tests {
    use super::candidate;

    #[test]
    fn xor_cancels_the_shared_base() {
        let got = candidate("Xor", "B", "Da", "Db");
        assert!(got.is_some(), "B ^ Da = B ^ Db must give Da = Db");
    }

    #[test]
    fn or_does_not_cancel_the_shared_base() {
        assert_eq!(candidate("Or", "B", "Da", "Db"), None);
    }
}
