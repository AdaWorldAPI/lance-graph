//! KAF-1, recognition half: which functions compare two reads that each apply
//! an XOR delta over a base? Rules name only std facts and operators, never a
//! thought-git function. Two arms: crepe (Datalog) and a plain fixpoint.
use crepe::crepe;
use std::collections::BTreeSet;

const NE: &str = "core::array::equality::{impl}::ne";
const EQ: &str = "core::array::equality::{impl}::eq";

crepe! {
    @input struct Call(&'static str, &'static str);
    @input struct Binop(&'static str, &'static str);
    @input struct HasLoop(&'static str);
    @input struct Local(&'static str);
    struct XorLoop(&'static str);
    struct AppliesXor(&'static str);
    struct ReadsOverBase(&'static str);
    struct Combines(&'static str);
    @output struct Candidate(&'static str, &'static str);

    XorLoop(f) <- HasLoop(f), Binop(f, "BitXor");
    AppliesXor(f) <- XorLoop(f);
    AppliesXor(f) <- Call(f, g), XorLoop(g);
    ReadsOverBase(r) <- Local(r), Call(r, c), AppliesXor(c), Call(r, b), Local(b), (b != c), !XorLoop(r);
    Combines(f) <- Call(f, NE);
    Combines(f) <- Call(f, EQ);
    Combines(f) <- Call(f, x), XorLoop(x);
    Candidate(f, r) <- Local(f), Combines(f), Call(f, r), ReadsOverBase(r), (f != r);
}

fn leak(s: &str) -> &'static str { Box::leak(s.to_string().into_boxed_str()) }

fn main() {
    let path = std::env::args().nth(1).expect("facts.tsv");
    let text = std::fs::read_to_string(path).unwrap();
    let (mut call, mut binop, mut lp, mut local) = (vec![], vec![], vec![], vec![]);
    for l in text.lines() {
        let c: Vec<&str> = l.split('\t').collect();
        match c[0] {
            "call" => call.push((leak(c[1]), leak(c[2]))),
            "binop" => binop.push((leak(c[1]), leak(c[2]))),
            "loop" => lp.push(leak(c[1])),
            "local" => local.push(leak(c[1])),
            _ => {}
        }
    }
    let mut rt = Crepe::new();
    rt.extend(call.iter().map(|&(a, b)| Call(a, b)));
    rt.extend(binop.iter().map(|&(a, b)| Binop(a, b)));
    rt.extend(lp.iter().map(|&a| HasLoop(a)));
    rt.extend(local.iter().map(|&a| Local(a)));
    let (cands,) = rt.run();
    let datalog: BTreeSet<(String, String)> =
        cands.into_iter().map(|Candidate(f, r)| (f.to_string(), r.to_string())).collect();

    // Plain fixpoint arm: the same rules as nested loops, sharing only the facts.
    let has = |f: &str, op: &str| binop.iter().any(|&(a, b)| a == f && b == op);
    let is_loop = |f: &str| lp.contains(&f);
    let xor_loop = |f: &str| is_loop(f) && has(f, "BitXor");
    let calls = |f: &str| -> Vec<&'static str> {
        call.iter().filter(|&&(a, _)| a == f).map(|&(_, b)| b).collect()
    };
    let applies = |f: &str| xor_loop(f) || calls(f).into_iter().any(xor_loop);
    let reads = |r: &str| local.contains(&r) && !xor_loop(r)
        && calls(r).into_iter().any(|c| applies(c)
            && calls(r).into_iter().any(|b| b != c && local.contains(&b)));
    let combines = |f: &str| calls(f).into_iter().any(|g| g == NE || g == EQ || xor_loop(g));
    let mut plain = BTreeSet::new();
    for &f in &local {
        if combines(f) {
            for r in calls(f).into_iter() {
                if r != f && reads(r) { plain.insert((f.to_string(), r.to_string())); }
            }
        }
    }
    println!("datalog == plain: {}", datalog == plain);
    for (f, r) in &datalog { println!("candidate: {f}  via  {r}"); }
}
