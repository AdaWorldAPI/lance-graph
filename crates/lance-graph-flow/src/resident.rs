//! W0 kept in memory between two replays.
//!
//! A landing changes a few rows of W0. The rows are already in memory when they
//! are published, so [`ResidentW0`] writes them into the W0 it holds and reads
//! nothing back. The [`W0Log`] (the store itself) is read only for what the
//! board did not publish: everything at the start, the landings of somebody
//! else, and an attempt whose acknowledgement was lost.

use std::sync::Arc;

use lance_graph_contract::canonical_node::{EdgeFacet, NodeRow};
use lance_graph_contract::scheduler::DatasetVersion;

use crate::cycle::{Landing, W0Source};

/// The landings a store holds.
#[allow(async_fn_in_trait)]
pub trait W0Log {
    type Error;

    /// Give `each` every row image published after version `after` up to and
    /// including `at`: the row of W0 and its bytes, a later image of a row
    /// after an earlier one. Images from before `after` may be among them as
    /// long as the last image of every row is the one of `at`.
    async fn landed(
        &mut self,
        after: DatasetVersion,
        at: DatasetVersion,
        each: &mut dyn FnMut(u64, &[u8]),
    ) -> Result<(), Self::Error>;
}

/// Why [`ResidentW0`] has no rows to give.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidentError<E> {
    /// The log could not be read. Asking again reads it again.
    Log(E),
    /// W0 was asked for at a version that is already overwritten. It only moves
    /// forward.
    Behind {
        asked: DatasetVersion,
        held: DatasetVersion,
    },
    /// The image of `row` is not 512 bytes, or W0 has no such row, or has it
    /// under another key: this is not the W0 the landings belong to.
    Image { row: u64 },
}

/// A [`W0Source`] that holds one W0 and moves it forward in place.
pub struct ResidentW0<L> {
    rows: Arc<[NodeRow]>,
    /// `rows` hold every landing up to here.
    at: DatasetVersion,
    /// `rows` may hold a landing up to here. Above `at` only after an error.
    reached: DatasetVersion,
    /// Published by the board and not yet written into `rows`.
    landed: Vec<Landing>,
    log: L,
}

impl<L: W0Log> ResidentW0<L> {
    /// `rows` are W0 as of version `at`. Version 0 is the W0 nothing has landed
    /// on, which the store does not hold.
    pub fn new(rows: impl Into<Arc<[NodeRow]>>, at: DatasetVersion, log: L) -> Self {
        ResidentW0 {
            rows: rows.into(),
            at,
            reached: at,
            landed: Vec::new(),
            log,
        }
    }

    /// The version the rows are at.
    #[must_use]
    pub fn at(&self) -> DatasetVersion {
        self.at
    }

    /// The log, for reading.
    pub fn log(&self) -> &L {
        &self.log
    }
}

/// Write one image into its row. The key is the address, so it never changes.
fn put(rows: &mut [NodeRow], row: u64, image: &[u8]) -> Result<(), u64> {
    let slot = usize::try_from(row).ok().and_then(|i| rows.get_mut(i));
    let (Some(slot), Ok(image)) = (slot, <&[u8; 512]>::try_from(image)) else {
        return Err(row);
    };
    let (key, rest) = image.split_at(16);
    let (edges, value) = rest.split_at(16);
    if key != slot.key.as_bytes() {
        return Err(row);
    }
    slot.edges = EdgeFacet::from_bytes(edges.try_into().map_err(|_| row)?);
    slot.value.copy_from_slice(value);
    Ok(())
}

impl<L: W0Log> W0Source for ResidentW0<L> {
    type Rows = Arc<[NodeRow]>;
    type Error = ResidentError<L::Error>;

    /// An image that names another key is refused.
    const KEEPS_KEYS: bool = true;

    /// The rows are changed in place if nobody holds the ones given out before;
    /// [`ParkedBoard::run`](crate::cycle::ParkedBoard::run) does not.
    async fn rows(&mut self, at: DatasetVersion) -> Result<Self::Rows, Self::Error> {
        let landed = std::mem::take(&mut self.landed);
        if at < self.reached {
            return Err(ResidentError::Behind {
                asked: at,
                held: self.reached,
            });
        }
        if at == self.at {
            return Ok(self.rows.clone());
        }
        self.reached = at;
        let rows = Arc::make_mut(&mut self.rows);
        for l in landed {
            // A version in between is somebody else's and only in the log.
            if l.version.0 != self.at.0 + 1 || l.version > at {
                break;
            }
            for (row, image) in &l.rows {
                put(rows, *row, image).map_err(|row| ResidentError::Image { row })?;
            }
            self.at = l.version;
        }
        if self.at < at {
            let mut bad = None;
            let mut each = |row, image: &[u8]| {
                if let Err(row) = put(rows, row, image) {
                    bad.get_or_insert(row);
                }
            };
            let read = self.log.landed(self.at, at, &mut each).await;
            read.map_err(ResidentError::Log)?;
            if let Some(row) = bad {
                return Err(ResidentError::Image { row });
            }
            self.at = at;
        }
        Ok(self.rows.clone())
    }

    fn landed(&mut self, landing: Landing) {
        self.landed.push(landing);
    }
}

#[cfg(feature = "lance")]
impl W0Log for lance_graph::graph::cycle_sink::LandedImages {
    type Error = lance_graph_planner::persist_sink::WriteFailed;

    async fn landed(
        &mut self,
        after: DatasetVersion,
        at: DatasetVersion,
        each: &mut dyn FnMut(u64, &[u8]),
    ) -> Result<(), Self::Error> {
        self.read(after, at, each).await
    }
}
