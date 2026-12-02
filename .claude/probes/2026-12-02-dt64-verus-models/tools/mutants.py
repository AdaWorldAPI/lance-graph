# /// script
# requires-python = ">=3.10"
# ///
"""Write the disable variants of verus/dt64_admit.rs into a directory.

Each variant breaks one check or drops one precondition. Every edit's anchor must occur
exactly once, so a variant whose edit no longer applies is an error, never a silent copy
of the unmodified model.

    python3 -I tools/mutants.py verus/dt64_admit.rs OUT_DIR
"""
import sys
from pathlib import Path

MUTANTS = {
    "M1_issuer_before_digest": [(
        """            } else if e.bindings[i] != r.binding {
                Admit::Refused(Refusal::BindingMismatch)
            } else if r.issuer != st.identity {
                Admit::Refused(Refusal::ForeignStore)
            } else {""",
        """            } else if r.issuer != st.identity {
                Admit::Refused(Refusal::ForeignStore)
            } else if e.bindings[i] != r.binding {
                Admit::Refused(Refusal::BindingMismatch)
            } else {""")],
    "M2_no_revision_check": [(
        "            if b.sig_rev != r.sig_rev {\n                Admit::Refused(Refusal::SignatureRevisionMismatch)",
        "            if false {\n                Admit::Refused(Refusal::SignatureRevisionMismatch)")],
    "M3_issue_wrong_digest": [(
        "                    binding: e.bindings[i],\n", "                    binding: 0,\n")],
    "M4_guard_refusals_swapped": [(
        "            None => Some(Refusal::GuardDropped),", "            None => Some(Refusal::GuardAdded),")],
    "M6_order_without_well_formed": [(
        "    requires\n        well_formed(st),\n        reaches_guard_check(st, r),",
        "    requires\n        reaches_guard_check(st, r),")],
}

def main() -> None:
    src = Path(sys.argv[1]).read_text()
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, edits in MUTANTS.items():
        text = src
        for old, new in edits:
            n = text.count(old)
            if n != 1:
                sys.exit(f"{name}: anchor occurs {n} times, expected 1")
            text = text.replace(old, new)
        (out / f"{name}.rs").write_text(text)
        print(name)

main()
