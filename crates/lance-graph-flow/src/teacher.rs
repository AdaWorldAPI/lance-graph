//! The Claude teacher over Rig (feature `rig`): a cold transport. It sends
//! [`crate::question`] and returns the model's text unchanged; nothing it
//! returns is trusted until [`crate::parse_candidate`] has read it.
//!
//! The key is read from `ANTHROPIC_API_KEY` by Rig's own `from_env`, and the
//! base URL is Rig's default (`https://api.anthropic.com`). No key is ever
//! taken from a file, an argument or the question.

use rig::client::{CompletionClient, ProviderClient};
use rig::completion::Prompt;
use rig::providers::anthropic;

/// The preamble: the teacher answers in the one-line form and nothing else.
pub const PREAMBLE: &str = "You are a teacher for a typed reasoning substrate. Answer with \
exactly the one CANDIDATE line the question asks for, with no other text.";

/// Ask `model` the question; return its text.
pub async fn ask(model: &str, question: &str) -> Result<String, String> {
    let client = anthropic::Client::from_env().map_err(|e| e.to_string())?;
    let agent = client.agent(model).preamble(PREAMBLE).build();
    agent.prompt(question).await.map_err(|e| e.to_string())
}
