// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Source-qualified authority inheritance harvested into AriGraph.
//!
//! This is the native realization of the bounded, stratified Mistaber holding
//! algorithm. Mistaber and Clingo are differential test oracles only; this
//! module has no dependency on either and is not an ASP runtime.
//!
//! The cold intake owns names. Solving uses ordinal populations and DR64-shaped
//! relation rows (`[u64; 64]`). The result keeps Set holdings, holding modes,
//! source-rule lineage and origin lineage as separate relations. In particular,
//! derivation multiplicity is not independent evidence.

use std::collections::{BTreeMap, BTreeSet};

const SLOTS: usize = 64;
const INHERIT_RULE: &str = "r_kripke_inherit";
type Rows = [u64; SLOTS];

/// One cold input fact. Stable-model ASP, choice, optimisation and
/// non-stratified negation deliberately have no variant here.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AuthorityFact {
    World(String),
    Accessible {
        child: String,
        parent: String,
    },
    Asserts {
        world: String,
        proposition: String,
    },
    Endorses {
        world: String,
        proposition: String,
    },
    Override {
        world: String,
        proposition: String,
        replacement: String,
    },
    AssertsRule {
        world: String,
        proposition: String,
        rule: String,
    },
    EndorsesRule {
        world: String,
        proposition: String,
        rule: String,
    },
}

/// Cold authority-inheritance intake. The replacement field of an override is
/// retained as source data, but never asserted: override blocks only.
#[derive(Clone, Debug, Default)]
pub struct AuthorityFacts {
    facts: BTreeSet<AuthorityFact>,
}

impl AuthorityFacts {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert(&mut self, fact: AuthorityFact) {
        self.facts.insert(fact);
    }
    pub fn extend(&mut self, facts: impl IntoIterator<Item = AuthorityFact>) {
        self.facts.extend(facts);
    }
    /// Realize the native least fixpoint. No donor engine is called.
    pub fn solve(&self) -> Result<AuthorityHoldings, AuthorityRefusal> {
        Native::assemble(&self.facts).map(Native::solve)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthorityRefusal {
    TooMany(&'static str),
}

/// One Set holding. Absence is unknown, not explicit false.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Holding {
    pub proposition: String,
    pub world: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HoldingMode {
    Asserted,
    Endorsed,
    Inherited { parent: String },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ModeHolding {
    pub holding: Holding,
    pub mode: HoldingMode,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RuleHolding {
    pub mode: ModeHolding,
    pub immediate_rule: String,
    pub source_rule: String,
}

/// A marginal origin relation, not a joint rule x origin proof forest.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OriginHolding {
    pub holding: Holding,
    pub origin: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HoldingStrength {
    Strong,
    Moderate,
    Weak,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StrengthHolding {
    pub holding: Holding,
    pub strength: HoldingStrength,
}

/// Native solved relations. All projections are materialized at the membrane.
#[derive(Clone, Debug)]
pub struct AuthorityHoldings {
    holdings: BTreeSet<Holding>,
    modes: BTreeSet<ModeHolding>,
    rules: BTreeSet<RuleHolding>,
    origins: BTreeSet<OriginHolding>,
    strengths: BTreeSet<StrengthHolding>,
    overridden: BTreeSet<Holding>,
}

impl AuthorityHoldings {
    #[must_use]
    pub fn holdings(&self) -> &BTreeSet<Holding> {
        &self.holdings
    }
    #[must_use]
    pub fn modes(&self) -> &BTreeSet<ModeHolding> {
        &self.modes
    }
    #[must_use]
    pub fn rules(&self) -> &BTreeSet<RuleHolding> {
        &self.rules
    }
    #[must_use]
    pub fn origins(&self) -> &BTreeSet<OriginHolding> {
        &self.origins
    }
    #[must_use]
    pub fn strengths(&self) -> &BTreeSet<StrengthHolding> {
        &self.strengths
    }
    #[must_use]
    pub fn overridden(&self) -> &BTreeSet<Holding> {
        &self.overridden
    }
    #[must_use]
    pub fn holds(&self, proposition: &str, world: &str) -> bool {
        self.holdings.contains(&Holding {
            proposition: proposition.into(),
            world: world.into(),
        })
    }
    /// Distinct origin authorities, not modes or derivation multiplicity.
    #[must_use]
    pub fn evidence_origins(&self, proposition: &str, world: &str) -> usize {
        self.origins
            .iter()
            .filter(|o| o.holding.proposition == proposition && o.holding.world == world)
            .count()
    }
}

#[derive(Default)]
struct Names {
    worlds: BTreeMap<String, usize>,
    props: BTreeMap<String, usize>,
    rules: BTreeMap<String, usize>,
    world_names: Vec<String>,
    prop_names: Vec<String>,
    rule_names: Vec<String>,
}

impl Names {
    fn intern(&mut self, kind: &'static str, name: &str) -> Result<usize, AuthorityRefusal> {
        let (map, names) = match kind {
            "world" => (&mut self.worlds, &mut self.world_names),
            "proposition" => (&mut self.props, &mut self.prop_names),
            _ => (&mut self.rules, &mut self.rule_names),
        };
        if let Some(&i) = map.get(name) {
            return Ok(i);
        }
        if names.len() == SLOTS {
            return Err(AuthorityRefusal::TooMany(kind));
        }
        let i = names.len();
        names.push(name.to_owned());
        map.insert(name.to_owned(), i);
        Ok(i)
    }
}

struct Native {
    names: Names,
    declared: u64,
    children: Rows,
    asserts: Rows,
    endorses: Rows,
    overridden: Rows,
    asserts_rule: Vec<Rows>,
    endorses_rule: Vec<Rows>,
}

fn or(a: &Rows, b: &Rows) -> Rows {
    std::array::from_fn(|i| a[i] | b[i])
}
fn and(a: &Rows, b: &Rows) -> Rows {
    std::array::from_fn(|i| a[i] & b[i])
}
fn bits(mut x: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            return None;
        }
        let b = x.trailing_zeros() as usize;
        x &= x - 1;
        Some(b)
    })
}

impl Native {
    fn assemble(facts: &BTreeSet<AuthorityFact>) -> Result<Self, AuthorityRefusal> {
        let mut names = Names::default();
        for fact in facts {
            match fact {
                AuthorityFact::World(w) => {
                    names.intern("world", w)?;
                }
                AuthorityFact::Accessible { child, parent } => {
                    names.intern("world", child)?;
                    names.intern("world", parent)?;
                }
                AuthorityFact::Asserts { world, proposition }
                | AuthorityFact::Endorses { world, proposition }
                | AuthorityFact::Override {
                    world, proposition, ..
                } => {
                    names.intern("world", world)?;
                    names.intern("proposition", proposition)?;
                }
                AuthorityFact::AssertsRule {
                    world,
                    proposition,
                    rule,
                }
                | AuthorityFact::EndorsesRule {
                    world,
                    proposition,
                    rule,
                } => {
                    names.intern("world", world)?;
                    names.intern("proposition", proposition)?;
                    names.intern("rule", rule)?;
                }
            }
        }
        let mut native = Native {
            declared: 0,
            children: [0; SLOTS],
            asserts: [0; SLOTS],
            endorses: [0; SLOTS],
            overridden: [0; SLOTS],
            asserts_rule: vec![[0; SLOTS]; names.rule_names.len()],
            endorses_rule: vec![[0; SLOTS]; names.rule_names.len()],
            names,
        };
        let w = |names: &Names, name: &str| names.worlds[name];
        let p = |names: &Names, name: &str| names.props[name];
        let r = |names: &Names, name: &str| names.rules[name];
        for fact in facts {
            match fact {
                AuthorityFact::World(world) => native.declared |= 1 << w(&native.names, world),
                AuthorityFact::Accessible { child, parent } => {
                    let (child, parent) = (w(&native.names, child), w(&native.names, parent));
                    native.children[parent] |= 1 << child;
                }
                AuthorityFact::Asserts { world, proposition } => {
                    native.asserts[p(&native.names, proposition)] |= 1 << w(&native.names, world);
                }
                AuthorityFact::Endorses { world, proposition } => {
                    native.endorses[p(&native.names, proposition)] |= 1 << w(&native.names, world);
                }
                AuthorityFact::Override {
                    world, proposition, ..
                } => {
                    native.overridden[p(&native.names, proposition)] |=
                        1 << w(&native.names, world);
                }
                AuthorityFact::AssertsRule {
                    world,
                    proposition,
                    rule,
                } => {
                    let rule = r(&native.names, rule);
                    native.asserts_rule[rule][p(&native.names, proposition)] |=
                        1 << w(&native.names, world);
                }
                AuthorityFact::EndorsesRule {
                    world,
                    proposition,
                    rule,
                } => {
                    let rule = r(&native.names, rule);
                    native.endorses_rule[rule][p(&native.names, proposition)] |=
                        1 << w(&native.names, world);
                }
            }
        }
        Ok(native)
    }

    fn declared(&self, rows: &Rows) -> Rows {
        std::array::from_fn(|p| rows[p] & self.declared)
    }
    fn direct(&self) -> Rows {
        self.declared(&or(&self.asserts, &self.endorses))
    }
    fn block(&self) -> Rows {
        or(&or(&self.asserts, &self.endorses), &self.overridden)
    }
    fn hop(&self, from: &Rows, block: &Rows) -> Rows {
        let mut out = [0; SLOTS];
        for p in 0..SLOTS {
            for parent in bits(from[p]) {
                out[p] |= self.children[parent] & !block[p];
            }
        }
        out
    }
    fn closure(&self, base: &Rows, gate: Option<&Rows>, block: &Rows) -> Rows {
        let mut cur = *base;
        for _ in 0..=SLOTS {
            let from = gate.map_or(cur, |held| and(&cur, held));
            let next = or(base, &self.hop(&from, block));
            if next == cur {
                return cur;
            }
            cur = next;
        }
        unreachable!("a 64-scope least fixpoint has no path longer than 63 hops")
    }
    fn inherited_from(&self, holds: &Rows, block: &Rows, parent: usize, p: usize) -> u64 {
        if holds[p] >> parent & 1 == 0 {
            0
        } else {
            self.children[parent] & !block[p]
        }
    }
    fn holding(&self, p: usize, w: usize) -> Holding {
        Holding {
            proposition: self.names.prop_names[p].clone(),
            world: self.names.world_names[w].clone(),
        }
    }
    fn mode(&self, tag: usize, parent: Option<usize>) -> HoldingMode {
        match (tag, parent) {
            (0, _) => HoldingMode::Asserted,
            (1, _) => HoldingMode::Endorsed,
            (_, Some(parent)) => HoldingMode::Inherited {
                parent: self.names.world_names[parent].clone(),
            },
            _ => unreachable!(),
        }
    }

    fn solve(self) -> AuthorityHoldings {
        let direct = self.direct();
        let block = self.block();
        let holds = self.closure(&direct, None, &block);
        let mut sources = Vec::with_capacity(self.names.rule_names.len());
        for r in 0..self.names.rule_names.len() {
            let base = self.declared(&or(&self.asserts_rule[r], &self.endorses_rule[r]));
            sources.push(self.closure(&base, Some(&holds), &block));
        }
        let mut origin_rows = Vec::with_capacity(self.names.world_names.len());
        for origin in 0..self.names.world_names.len() {
            let base: Rows = std::array::from_fn(|p| direct[p] & (1 << origin));
            origin_rows.push(self.closure(&base, Some(&holds), &block));
        }
        let mut holdings = BTreeSet::new();
        let mut modes = BTreeSet::new();
        let mut rules = BTreeSet::new();
        let mut origins = BTreeSet::new();
        let mut strengths = BTreeSet::new();
        let mut overridden = BTreeSet::new();
        for p in 0..self.names.prop_names.len() {
            for w in bits(holds[p]) {
                let holding = self.holding(p, w);
                holdings.insert(holding.clone());
                for (tag, table) in [(0, &self.asserts), (1, &self.endorses)] {
                    if (table[p] & self.declared) >> w & 1 == 1 {
                        modes.insert(ModeHolding {
                            holding: holding.clone(),
                            mode: self.mode(tag, None),
                        });
                    }
                }
                for parent in 0..self.names.world_names.len() {
                    if self.inherited_from(&holds, &block, parent, p) >> w & 1 == 1 {
                        modes.insert(ModeHolding {
                            holding: holding.clone(),
                            mode: self.mode(2, Some(parent)),
                        });
                    }
                }
            }
            // Direct companions remain visible even when orphaned; they never
            // mint a holding. A direct holding without one has no rule row.
            for r in 0..self.names.rule_names.len() {
                for (tag, table) in [(0, &self.asserts_rule[r]), (1, &self.endorses_rule[r])] {
                    for w in bits(table[p] & self.declared) {
                        rules.insert(RuleHolding {
                            mode: ModeHolding {
                                holding: self.holding(p, w),
                                mode: self.mode(tag, None),
                            },
                            immediate_rule: self.names.rule_names[r].clone(),
                            source_rule: self.names.rule_names[r].clone(),
                        });
                    }
                }
                for parent in 0..self.names.world_names.len() {
                    if sources[r][p] >> parent & 1 == 0 {
                        continue;
                    }
                    for w in bits(self.inherited_from(&holds, &block, parent, p)) {
                        rules.insert(RuleHolding {
                            mode: ModeHolding {
                                holding: self.holding(p, w),
                                mode: self.mode(2, Some(parent)),
                            },
                            immediate_rule: INHERIT_RULE.to_owned(),
                            source_rule: self.names.rule_names[r].clone(),
                        });
                    }
                }
            }
            for (origin, rows) in origin_rows.iter().enumerate() {
                for w in bits(rows[p]) {
                    origins.insert(OriginHolding {
                        holding: self.holding(p, w),
                        origin: self.names.world_names[origin].clone(),
                    });
                }
            }
            let strong = direct[p];
            let mut moderate = 0;
            let mut inherited = 0;
            for parent in 0..self.names.world_names.len() {
                inherited |= self.inherited_from(&holds, &block, parent, p);
                if direct[p] >> parent & 1 == 1 {
                    moderate |= self.children[parent] & !block[p];
                }
            }
            let weak = inherited & !strong & !moderate;
            for (strength, cells) in [
                (HoldingStrength::Strong, strong),
                (HoldingStrength::Moderate, moderate),
                (HoldingStrength::Weak, weak),
            ] {
                for w in bits(cells) {
                    strengths.insert(StrengthHolding {
                        holding: self.holding(p, w),
                        strength,
                    });
                }
            }
            for w in bits(self.overridden[p]) {
                overridden.insert(self.holding(p, w));
            }
        }
        AuthorityHoldings {
            holdings,
            modes,
            rules,
            origins,
            strengths,
            overridden,
        }
    }
}
