//! The semantic layer: a node table, an edge table, and a name binder.

use lance_graph_mask_risc::{words_for, LaneRef, Planes};
use lance_graph_quack::bind::{Binder, BoundField, FieldKind, TableId};
use lance_graph_quack::{Col, Mask};

/// Node lanes.
pub const NODE_TYPE: Col = Col(0);
/// Node name code.
pub const NODE_NAME: Col = Col(1);
/// Edge source node.
pub const EDGE_SRC: Col = Col(0);
/// Edge predicate code.
pub const EDGE_PRED: Col = Col(1);
/// Edge target node.
pub const EDGE_DST: Col = Col(2);
/// The live plane of either table.
pub const LIVE: Mask = Mask(0);

const NODES: TableId = TableId(0);

/// Node kinds, by code.
pub const TYPES: [&str; 2] = ["BiddingZone", "TimeSeries"];
/// Edge kinds, by code.
pub const PREDS: [&str; 2] = ["generates", "interconnector"];

/// Nodes and edges as lanes, plus the name codebook.
#[derive(Default)]
pub struct Graph {
    /// Codebook: `names[code]`.
    pub names: Vec<String>,
    /// Node type codes.
    pub ntype: Vec<u32>,
    /// Node name codes.
    pub nname: Vec<u32>,
    /// Edge sources.
    pub src: Vec<u32>,
    /// Edge predicates.
    pub pred: Vec<u32>,
    /// Edge targets.
    pub dst: Vec<u32>,
    live_n: Vec<u64>,
    live_e: Vec<u64>,
}

/// `n` set bits.
pub fn full_mask(n: usize) -> Vec<u64> {
    let mut m = vec![u64::MAX; words_for(n)];
    if !n.is_multiple_of(64) {
        if let Some(w) = m.last_mut() {
            *w = (1u64 << (n % 64)) - 1;
        }
    }
    m
}

impl Graph {
    /// Append a node and return its row.
    pub fn node(&mut self, kind: u32, name: &str) -> u32 {
        let code = match self.names.iter().position(|n| n == name) {
            Some(c) => c,
            None => {
                self.names.push(name.to_string());
                self.names.len() - 1
            }
        };
        self.ntype.push(kind);
        self.nname.push(code as u32);
        self.live_n = full_mask(self.ntype.len());
        self.ntype.len() as u32 - 1
    }
    /// Append an edge.
    pub fn edge(&mut self, src: u32, pred: u32, dst: u32) {
        self.src.push(src);
        self.pred.push(pred);
        self.dst.push(dst);
        self.live_e = full_mask(self.src.len());
    }
    /// The name of a node.
    pub fn name(&self, node: usize) -> &str {
        &self.names[self.nname[node] as usize]
    }
    /// Run `f` over the node table's planes.
    pub fn with_nodes<R>(&self, f: impl FnOnce(&Planes<'_>) -> R) -> R {
        f(&Planes {
            n_rows: self.ntype.len(),
            masks: &[&self.live_n],
            lanes: &[LaneRef::U32(&self.ntype), LaneRef::U32(&self.nname)],
        })
    }
    /// Run `f` over the edge table's planes.
    pub fn with_edges<R>(&self, f: impl FnOnce(&Planes<'_>) -> R) -> R {
        f(&Planes {
            n_rows: self.src.len(),
            masks: &[&self.live_e],
            lanes: &[
                LaneRef::U32(&self.src),
                LaneRef::U32(&self.pred),
                LaneRef::U32(&self.dst),
            ],
        })
    }
}

impl Binder for Graph {
    fn table(&self, name: &str) -> Option<TableId> {
        (name == "node").then_some(NODES)
    }
    fn live(&self, _: TableId) -> Mask {
        LIVE
    }
    fn field(&self, _: TableId, name: &str) -> Option<BoundField> {
        let col = match name {
            "type" => NODE_TYPE,
            "name" => NODE_NAME,
            _ => return None,
        };
        Some(BoundField {
            col,
            kind: FieldKind::Code,
            validity: None,
        })
    }
    fn code(&self, _: TableId, field: Col, literal: &str) -> Option<u32> {
        let at = if field == NODE_TYPE {
            TYPES.iter().position(|t| *t == literal)
        } else {
            self.names.iter().position(|n| n == literal)
        };
        at.map(|c| c as u32)
    }
}
