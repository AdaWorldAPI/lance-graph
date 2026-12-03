# /// script
# requires-python = ">=3.10"
# ///
"""Apply one arm of the KAF-1 diff equivalence experiment to a checkout of lance-graph-thought-git.

    python3 -I arms.py <crate dir> A0|M1|M2|M3|M4      (base 18cdd8c70)
    python3 -I arms.py <crate dir> B0|B2|B4|B5|B6      (main after #2268, paged deltas)

A0 changes nothing. Every edit's anchor must occur exactly once, so an arm whose edit no longer
applies is an error, never a silent copy of the unmodified crate. See PREREGISTRATION.md.
"""
import sys
from pathlib import Path

M2_FN = '''
    /// KAF-1 probe arm M2: store a caller-supplied delta for `addr` in `table`, unchecked.
    pub fn set_delta_for_probe(
        &mut self,
        table: TableId,
        addr: AlphaAddr,
        d: RowDelta,
    ) -> Result<(), Refusal> {
        let ord = self.ordinal(addr)?;
        self.tables[table.0 as usize].deltas.insert(ord, d);
        Ok(())
    }
'''

M3_FN = '''
    /// KAF-1 probe arm M3: keep only the slots in `mask` of the delta stored for `addr`.
    pub fn keep_slots_for_probe(
        &mut self,
        table: TableId,
        addr: AlphaAddr,
        mask: u32,
    ) -> Result<(), Refusal> {
        let ord = self.ordinal(addr)?;
        let t = &mut self.tables[table.0 as usize];
        match t.deltas.get(&ord).and_then(|d| d.restrict(mask)) {
            Some(d) => {
                t.deltas.insert(ord, d);
            }
            None => {
                t.deltas.remove(&ord);
            }
        }
        Ok(())
    }
'''

M4_FN = '''
    /// KAF-1 probe arm M4: store a caller-supplied delta after passing it through `restrict`.
    pub fn set_restricted_for_probe(
        &mut self,
        table: TableId,
        addr: AlphaAddr,
        d: &RowDelta,
    ) -> Result<(), Refusal> {
        let ord = self.ordinal(addr)?;
        if let Some(r) = d.restrict(u32::MAX) {
            self.tables[table.0 as usize].deltas.insert(ord, r);
        }
        Ok(())
    }
'''

# The anchor for new methods: the start of ThoughtTables::stored_bytes (the second
# `stored_bytes`; the first belongs to RowDelta and is indented the same way, so the
# anchor carries its doc line).
TABLES_ANCHOR = "    /// Bytes stored across all tables.\n    #[must_use]\n    pub fn stored_bytes(&self) -> usize {"

ARMS = {
    "A0": [],
    "M1": [("src/spaces.rs", "            if any != 0 {", "            if any != 0 || s == 5 {")],
    "M2": [
        ("src/spaces.rs", TABLES_ANCHOR, M2_FN.lstrip("\n") + "\n" + TABLES_ANCHOR),
        ("Cargo.toml", "[features]\ndefault = []\n", "[features]\ndefault = []\nkaf1_m2 = []\n"),
    ],
    "M3": [
        ("src/spaces.rs", TABLES_ANCHOR, M3_FN.lstrip("\n") + "\n" + TABLES_ANCHOR),
        ("Cargo.toml", "[features]\ndefault = []\n", "[features]\ndefault = []\nkaf1_m3 = []\n"),
    ],
    "M4": [
        ("src/spaces.rs", TABLES_ANCHOR, M4_FN.lstrip("\n") + "\n" + TABLES_ANCHOR),
        ("Cargo.toml", "[features]\ndefault = []\n", "[features]\ndefault = []\nkaf1_m4 = []\n"),
    ],
}


# B5: PagedDeltas::remove leaves a tombstone with an all-zero word instead of releasing.
B5_OLD = """        let Some(tile) = self.tiles.get_mut(t) else {
            return;
        };
        tile.release(r);"""
B5_NEW = """        let Some(tile) = self.tiles.get_mut(t) else {
            return;
        };
        if let Some(slot) = tile.get_mut(r) {
            *slot = RowDelta {
                slots: 1 << 5,
                words: vec![[0; 16]],
            };
            return;
        }
        tile.release(r);"""

ARMS["B0"] = []
ARMS["B2"] = ARMS["M2"]
ARMS["B4"] = ARMS["M4"]
ARMS["B5"] = [("src/spaces/paged.rs", B5_OLD, B5_NEW)]

# B6 (added after the Codex review of #2272, not preregistered): `remove` releases the row, then
# claims it again with a placeholder whose empty `words` vector is pushed a zero word afterwards.
B6_NEW = """        let Some(tile) = self.tiles.get_mut(t) else {
            return;
        };
        tile.release(r);
        tile.claim(r, || {
            let mut words = Vec::new();
            words.push([0; 16]);
            RowDelta {
                slots: 1 << 5,
                words,
            }
        });"""
ARMS["B6"] = [("src/spaces/paged.rs", B5_OLD, B6_NEW)]


def main() -> None:
    crate, arm = Path(sys.argv[1]), sys.argv[2]
    for rel, old, new in ARMS[arm]:
        p = crate / rel
        text = p.read_text()
        n = text.count(old)
        if n != 1:
            sys.exit(f"{arm}: anchor in {rel} occurs {n} times, expected 1")
        p.write_text(text.replace(old, new))
    print(arm)


main()
