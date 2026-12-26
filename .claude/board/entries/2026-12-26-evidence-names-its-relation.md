# D-PEARL-LIFECYCLE-2: evidence can say which relation it is about

**Date:** 2026-12-26 · **Status:** TEST-PINNED. Production code: `CertificationModel::about` in `lance-graph-contract`, checked by `lance_graph_planner::pearl::{reason, revise, retract}`. Narrows the third gap of `2026-12-24-pearl-lifecycle-gaps.md`. Asked for by the operator; claimed on EXO-489.

**Before.** The trial of `A -> Y` certified any edge it was offered to.

**Now.** A model can name its relation: class, subject, predicate, object (`CertifiedRelation`; `Reading::relation(edge)` reads it off an edge). `reason` compares the three terms and reports `Ungrounded::OtherRelation`; `revise` and `retract` also compare the class, which only they know.

**The half that is easy to miss.** Refusing foreign evidence as "earned nothing" would have made `retract` lower the certificate of the wrong edge. Evidence about another relation has to move nothing in either direction.

**Evidence**

- For its own relation, named evidence gives the measurement and the writes that unnamed evidence gives: three models, all eight questions, all six certifications. For five other relations (each term, the reverse direction, the class) it moves nothing.
- `tesseract-paperless` (feature `auto-match`), the one production caller found, compiles unchanged against this and passes its 74 tests.
- Ten deliberate breaks, each red.

**OPEN**

- **Evidence that names no relation is still accepted** and certifies any edge (`open_gap_evidence_without_a_relation_certifies_any`). Requiring a name would silently drop every certification in `tesseract-paperless`, which builds against `main`. The order would be: it names its relation, then the name becomes mandatory.
- `tesseract-paperless` certifies edges whose three terms are all 0, so a name made of those terms would prove nothing there. Its rules need terms, or an identity beside the edge.
- The terms are palette codes. Two relations that share all three codes in one class are not told apart.
- A changed question still costs a standing certificate (the second gap of that entry).
