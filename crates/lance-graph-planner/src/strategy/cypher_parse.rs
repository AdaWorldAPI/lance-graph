//! Strategy #1: CypherParse — query features via the shared Cypher parser
//! (`lance-graph-cypher`); see [`super::cypher_features`].

use super::cypher_features::detect;
use crate::ir::{Arena, LogicalOp};
use crate::traits::*;
use crate::PlanError;

#[derive(Debug)]
pub struct CypherParse;

impl PlanStrategy for CypherParse {
    fn name(&self) -> &str {
        "cypher_parse"
    }
    fn capability(&self) -> PlanCapability {
        PlanCapability::Parse
    }

    fn affinity(&self, context: &PlanContext) -> f32 {
        // Always high affinity — every query needs parsing
        if context.query.to_uppercase().contains("MATCH")
            || context.query.to_uppercase().contains("CREATE")
            || context.query.to_uppercase().contains("RETURN")
        {
            0.95
        } else {
            0.5
        }
    }

    fn plan(
        &self,
        mut input: PlanInput,
        _arena: &mut Arena<LogicalOp>,
    ) -> Result<PlanInput, PlanError> {
        input.context.features = detect(&input.context.query);
        Ok(input)
    }
}
