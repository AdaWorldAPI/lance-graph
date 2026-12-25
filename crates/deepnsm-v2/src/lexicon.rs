//! One POS lexicon, loaded from the COCA tables — replacing three hand-copied
//! taggers.
//!
//! # Why this module exists
//!
//! `bible_wave`, `genre_shapes` and `toc_hydrate` each carried their own
//! `coca_pos` + `archaic_pos` + `pos_of` map, hand-copied between them. That
//! has already cost real yield twice:
//!
//! 1. A paraphrase of `archaic_pos` in one copy dropped the explicit KJV word
//!    list and silently lost ~6.5k triples (34,277 vs 40,767) before the corpus
//!    caught it.
//! 2. **All three copies read `lemmas_5k.csv` only.** That table is keyed by
//!    LEMMA (`create`, `make`, `call`) while the KJV text is INFLECTED
//!    (`created`, `made`, `called`), so every ordinary past-tense verb fell to
//!    [`Pos::Other`] and the FSM skipped it. `word_forms.csv` — the COCA
//!    form→lemma+PoS table, 11,460 rows, sitting in the same directory —
//!    answers exactly that and was never opened.
//!
//! Measured on the 31,102-verse KJV: consulting the forms table takes verses
//! that yield no triple from **11,080 (35.6%) to 3,803 (12.2%)**. Genesis 1:1
//! — *"In the beginning God created the heaven and the earth"*, every word in
//! vocabulary — was one of the barren ones, because `created` had no tag.
//!
//! # Resolution order, and why it is monotone
//!
//! `lemma table → forms table → archaic → Other`.
//!
//! Lemma-first is deliberate: it means **no word that already had a tag gets a
//! different one**. The forms table can only fill silence, never overrule. So
//! adding it is strictly additive against every prior measurement, which is
//! what makes the 11,080 → 3,803 delta attributable to coverage rather than to
//! a re-tagging. [`tests::adding_forms_never_retags_a_word_the_lemmas_knew`]
//! pins that property.

use crate::fsm::Pos;
use std::collections::HashMap;

/// Map a COCA part-of-speech letter to a [`Pos`], through the crate's one
/// fold ([`crate::coca::fsm_pos_tag`]): `n`/`p` noun, `v` verb, `j`
/// adjective, `a`/`d` determiner, `r` adverb, everything else
/// [`Pos::Other`]. A separate mapping here had drifted (it read `r` as
/// `Other`; PR #1321 review).
#[must_use]
pub fn coca_pos(letter: &str) -> Pos {
    crate::coca::fsm_pos_tag(letter)
}

/// Early-modern personal pronouns. COCA tags pronouns `p` but carries none of
/// these, so they are named ONCE here and read by both [`archaic_pos`] (which
/// gives them a noun slot) and [`Lexicon::is_pronoun`] (which remembers the
/// slot holds a POINTER, not a referent).
pub const ARCHAIC_PRONOUNS: [&str; 3] = ["thou", "thee", "ye"];

/// Early-modern English forms COCA does not carry.
///
/// The explicit word list is load-bearing and must not be paraphrased down to
/// the `-eth`/`-est` rule: `thou`/`hath`/`shall`/`saith` are among the most
/// frequent tokens in the corpus and none of them matches that suffix.
#[must_use]
pub fn archaic_pos(w: &str) -> Option<Pos> {
    if ARCHAIC_PRONOUNS.contains(&w) {
        return Some(Pos::Noun);
    }
    match w {
        "thy" | "thine" => Some(Pos::Det),
        "shalt" | "hath" | "doth" | "saith" | "spake" | "begat" | "art" | "wilt" | "hast"
        | "shall" | "cometh" | "wast" => Some(Pos::Verb),
        "unto" | "thereof" | "wherefore" | "verily" | "yea" | "lo" => Some(Pos::Other),
        _ => {
            if w.ends_with("eth") || w.ends_with("est") {
                Some(Pos::Verb)
            } else {
                None
            }
        }
    }
}

/// A word → [`Pos`] lexicon over the COCA lemma and form tables.
#[derive(Debug, Clone, Default)]
pub struct Lexicon {
    lemmas: HashMap<String, Pos>,
    forms: HashMap<String, Pos>,
    /// Words COCA tags `p`. [`coca_pos`] maps `p` to [`Pos::Noun`] — correct, a
    /// pronoun fills a noun slot — which discards the fact that the slot holds
    /// a POINTER. Keeping the set is what lets `loci` bind an antecedent
    /// instead of committing `(he, said, them)` as though `he` named someone.
    pronouns: std::collections::HashSet<String>,
}

impl Lexicon {
    /// Build from the two COCA CSVs, passed as file CONTENTS.
    ///
    /// Contents rather than paths so the crate stays free of I/O and a test can
    /// hand it three lines. Both tables take the FIRST row for a given key —
    /// they are frequency-ranked, so the first is the dominant reading.
    ///
    /// * `lemmas_csv` — `rank,lemma,PoS,…` (`lemmas_5k.csv`)
    /// * `forms_csv` — `lemRank,lemma,PoS,lemFreq,wordFreq,word` (`word_forms.csv`)
    #[must_use]
    pub fn from_coca(lemmas_csv: &str, forms_csv: &str) -> Self {
        Self::from_columns(lemmas_csv, 1, 2).with_forms(forms_csv)
    }

    /// Build the base (lemma-keyed) table from `academic_20k.csv`.
    ///
    /// A different vocabulary, the SAME defect: its `word` column is lemmas
    /// (`be,v`), so it needs [`Self::with_forms`] layered under it exactly as
    /// `lemmas_5k.csv` does.
    #[must_use]
    pub fn from_academic_20k(csv: &str) -> Self {
        // header: ID,band,status,word,Pos,...
        Self::from_columns(csv, 3, 4)
    }

    /// The base table from any frequency-ranked CSV, given the column indices
    /// of the word and its PoS letter. First row per key wins.
    #[must_use]
    pub fn from_columns(csv: &str, word_col: usize, pos_col: usize) -> Self {
        let mut lemmas = HashMap::new();
        let mut pronouns: std::collections::HashSet<String> =
            ARCHAIC_PRONOUNS.iter().map(|s| (*s).to_string()).collect();
        for line in csv.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            let (Some(word), Some(pos)) = (f.get(word_col), f.get(pos_col)) else {
                continue;
            };
            if word.is_empty() {
                continue;
            }
            let w = word.to_lowercase();
            if *pos == "p" {
                pronouns.insert(w.clone());
            }
            lemmas.entry(w).or_insert_with(|| coca_pos(pos));
        }
        Self {
            lemmas,
            forms: HashMap::new(),
            pronouns,
        }
    }

    /// Layer the COCA form table (`word_forms.csv`) UNDER the base table.
    ///
    /// `lemRank,lemma,PoS,lemFreq,wordFreq,word` — the PoS is the lemma's, at
    /// column 2; the surface form is column 5.
    #[must_use]
    pub fn with_forms(mut self, forms_csv: &str) -> Self {
        for line in forms_csv.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            let (Some(pos), Some(word)) = (f.get(2), f.get(5)) else {
                continue;
            };
            let w = word.to_lowercase();
            if *pos == "p" {
                self.pronouns.insert(w.clone());
            }
            self.forms.entry(w).or_insert_with(|| coca_pos(pos));
        }
        self
    }

    /// The part of speech for `w`, which must already be lowercased and
    /// stripped to ascii letters.
    ///
    /// See the module doc for why the order is lemma → form → archaic.
    #[must_use]
    pub fn pos(&self, w: &str) -> Pos {
        self.lemmas
            .get(w)
            .or_else(|| self.forms.get(w))
            .copied()
            .or_else(|| archaic_pos(w))
            .unwrap_or(Pos::Other)
    }

    /// Did the lemma table alone know `w`? Used by the monotonicity test and
    /// by any caller reporting where its coverage comes from.
    #[must_use]
    pub fn lemma_knows(&self, w: &str) -> bool {
        self.lemmas.contains_key(w)
    }

    /// Is `w` a pronoun — a word whose noun slot holds a POINTER, not a
    /// referent? Derived from COCA's `p` tag plus [`ARCHAIC_PRONOUNS`]; there
    /// is no hand-written list.
    #[must_use]
    pub fn is_pronoun(&self, w: &str) -> bool {
        self.pronouns.contains(w)
    }

    /// How many pronouns the tables yielded.
    #[must_use]
    pub fn pronoun_count(&self) -> usize {
        self.pronouns.len()
    }

    /// `(lemma rows, form rows)`.
    #[must_use]
    pub fn sizes(&self) -> (usize, usize) {
        (self.lemmas.len(), self.forms.len())
    }
}

/// Normalise one raw token: ascii letters only, lowercased. `None` for
/// anything under two letters, which the taggers all skipped.
#[must_use]
pub fn normalise(tok: &str) -> Option<String> {
    let mut w = String::new();
    normalise_into(tok, &mut w)?;
    Some(w)
}

/// [`normalise`] into a buffer the caller keeps: the word is left in `buf`,
/// replacing what it held, and lent back. A corpus loop reuses one buffer
/// for every token, so a token costs no allocation once the buffer has grown
/// to the longest word. `None` leaves no usable word in `buf`.
pub fn normalise_into<'b>(tok: &str, buf: &'b mut String) -> Option<&'b str> {
    buf.clear();
    buf.extend(
        tok.chars()
            .filter(char::is_ascii_alphabetic)
            .map(|c| c.to_ascii_lowercase()),
    );
    (buf.len() >= 2).then_some(buf.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEMMAS: &str = "rank,lemma,PoS,freq\n1,create,v,9\n2,god,n,8\n3,light,n,7\n";
    const FORMS: &str =
        "lemRank,lemma,PoS,lemFreq,wordFreq,word\n1,create,v,9,4,created\n2,be,v,9,4,is\n\
         3,god,n,8,2,god\n4,he,p,9,9,he\n";

    #[test]
    fn the_forms_table_tags_what_the_lemma_table_cannot() {
        let lx = Lexicon::from_coca(LEMMAS, FORMS);
        // The measured defect, in miniature: `create` is a lemma, `created` is
        // not, and before the forms table `created` was Pos::Other.
        assert_eq!(lx.pos("create"), Pos::Verb);
        assert!(!lx.lemma_knows("created"));
        assert_eq!(lx.pos("created"), Pos::Verb);
        // Anti-vacuity: without the forms table the same word is untagged, so
        // the assertion above is discriminating.
        let lemmas_only = Lexicon::from_coca(LEMMAS, "");
        assert_eq!(lemmas_only.pos("created"), Pos::Other);
    }

    #[test]
    fn adding_forms_never_retags_a_word_the_lemmas_knew() {
        // The monotonicity property the module doc claims. A forms row that
        // disagrees with the lemma table must lose.
        let conflicting = "lemRank,lemma,PoS,lemFreq,wordFreq,word\n1,x,n,9,4,create\n";
        let lemmas_only = Lexicon::from_coca(LEMMAS, "");
        let both = Lexicon::from_coca(LEMMAS, conflicting);
        assert_eq!(lemmas_only.pos("create"), Pos::Verb);
        assert_eq!(both.pos("create"), Pos::Verb, "the lemma table must win");
        // ...and the conflicting row IS loaded, so the test is not passing
        // merely because the parse dropped it.
        assert_eq!(both.sizes().1, 1);
    }

    #[test]
    fn archaic_still_fires_below_both_tables() {
        let lx = Lexicon::from_coca(LEMMAS, FORMS);
        assert_eq!(lx.pos("hath"), Pos::Verb);
        assert_eq!(lx.pos("thou"), Pos::Noun);
        assert_eq!(lx.pos("thy"), Pos::Det);
        assert_eq!(lx.pos("walketh"), Pos::Verb);
        // ...and it can stay silent: an unknown word is not smuggled to Verb.
        assert_eq!(lx.pos("zzzz"), Pos::Other);
    }

    #[test]
    fn the_academic_table_is_lemma_keyed_too_and_takes_the_same_forms() {
        // ID,band,status,word,Pos,...
        let acad = "ID,band,status,word,Pos,x\n1,1,c,be,v,0\n2,1,c,god,n,0\n";
        let bare = Lexicon::from_academic_20k(acad);
        assert_eq!(bare.pos("be"), Pos::Verb);
        assert_eq!(bare.pos("is"), Pos::Other, "the lemma table alone is blind");
        let layered = Lexicon::from_academic_20k(acad).with_forms(FORMS);
        assert_eq!(layered.pos("is"), Pos::Verb);
    }

    #[test]
    fn pronoun_hood_comes_from_the_table_not_a_hand_list() {
        let lx = Lexicon::from_coca(LEMMAS, FORMS);
        assert!(lx.is_pronoun("he"), "COCA tags `he` as p");
        assert!(
            lx.is_pronoun("thou"),
            "archaic, named once in ARCHAIC_PRONOUNS"
        );
        // Stays silent on nouns and verbs — a set that flags everything carries
        // as much information as one that flags nothing.
        assert!(!lx.is_pronoun("god"));
        assert!(!lx.is_pronoun("create"));
        // A pronoun still fills a NOUN slot; the two facts coexist.
        assert_eq!(lx.pos("he"), Pos::Noun);
        assert_eq!(lx.pos("thou"), Pos::Noun);
    }

    #[test]
    fn normalise_strips_and_drops_the_short() {
        assert_eq!(normalise("God,").as_deref(), Some("god"));
        assert_eq!(normalise("(LORD)").as_deref(), Some("lord"));
        assert_eq!(normalise("a"), None, "one letter was always skipped");
        assert_eq!(normalise("1:1"), None);
    }

    /// The word a reused buffer lends is the word a fresh one holds, whatever
    /// the buffer held before: a longer word, a refused token, or letters
    /// outside ASCII. Dropping the `clear` turns this red.
    #[test]
    fn a_reused_buffer_reads_like_a_fresh_one() {
        // The rule, spelled independently of the code under test.
        let rule = |t: &str| {
            let w: Vec<u8> = t
                .bytes()
                .filter(u8::is_ascii_alphabetic)
                .map(|b| b | 0x20)
                .collect();
            (w.len() >= 2).then(|| String::from_utf8(w).unwrap())
        };
        let toks = [
            "Nebuchadnezzar's",
            "God,",
            "a",
            "(LORD)",
            "",
            "1:1",
            "Ægypt",
            "İs",
            "of",
        ];
        let mut buf = String::new();
        for t in toks {
            assert_eq!(normalise_into(t, &mut buf), rule(t).as_deref(), "{t:?}");
            assert_eq!(normalise(t), rule(t), "{t:?}");
        }
        // Non-trivial: the list holds refused tokens (`a`, empty, `1:1`, and
        // `İs`, which keeps one ASCII letter) and accepted ones.
        assert_eq!(toks.iter().filter(|t| rule(t).is_none()).count(), 4);
    }

    /// Once the buffer has grown to the longest word it never moves again:
    /// later tokens allocate nothing.
    #[test]
    fn a_reused_buffer_does_not_grow_per_token() {
        let mut buf = String::new();
        normalise_into("Mahershalalhashbaz", &mut buf).expect("a word");
        let (cap, at) = (buf.capacity(), buf.as_ptr());
        for t in ["In", "the", "beginning", "God", "created", "x", "heaven"] {
            let _ = normalise_into(t, &mut buf);
            assert_eq!((buf.capacity(), buf.as_ptr()), (cap, at), "{t:?}");
        }
    }
}
