//! The Claude teacher over Rig (feature `rig`): a cold transport. It sends
//! [`crate::question`] and returns the model's text unchanged; nothing it
//! returns is trusted until [`crate::parse_candidate`] has read it.
//!
//! The key is read from the environment: `ANTHROPIC_API_KEY`, else
//! `CLAUDE_API_KEY` (the name the owner's HIVE environment uses). The base URL
//! is Rig's default (`https://api.anthropic.com`). No key is ever taken from a
//! file, an argument or the question, and none is printed.

use rig::client::{CompletionClient, ProviderClient};
use rig::completion::Prompt;
use rig::providers::anthropic;

/// The preamble: the teacher answers in the one-line form and nothing else.
pub const PREAMBLE: &str = "You are a teacher for a typed reasoning substrate. Answer with \
exactly the one CANDIDATE line the question asks for, with no other text.";

/// The environment variables a key is read from, in order.
pub const KEY_VARS: [&str; 2] = ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"];

/// The first of [`KEY_VARS`] that is set and non-empty, read through `get`.
/// Returns the key, never logs it.
pub fn key_from(get: impl Fn(&str) -> Option<String>) -> Result<String, String> {
    KEY_VARS
        .iter()
        .find_map(|v| get(v).filter(|k| !k.trim().is_empty()))
        .ok_or_else(|| format!("no API key: set one of {KEY_VARS:?}"))
}

/// Ask `model` the question; return its text.
pub async fn ask(model: &str, question: &str) -> Result<String, String> {
    let key = key_from(|v| std::env::var(v).ok())?;
    let client = anthropic::Client::from_val(key).map_err(|e| e.to_string())?;
    let agent = client.agent(model).preamble(PREAMBLE).build();
    agent.prompt(question).await.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::key_from;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |v| {
            pairs
                .iter()
                .find(|(k, _)| *k == v)
                .map(|(_, x)| x.to_string())
        }
    }

    #[test]
    fn the_anthropic_name_wins_then_the_claude_name_is_the_fallback() {
        let both = [("ANTHROPIC_API_KEY", "a"), ("CLAUDE_API_KEY", "c")];
        assert_eq!(key_from(env(&both)), Ok("a".to_string()));
        assert_eq!(
            key_from(env(&[("CLAUDE_API_KEY", "c")])),
            Ok("c".to_string())
        );
        // An empty primary does not shadow a set fallback.
        let empty = [("ANTHROPIC_API_KEY", " "), ("CLAUDE_API_KEY", "c")];
        assert_eq!(key_from(env(&empty)), Ok("c".to_string()));
    }

    #[test]
    fn no_key_is_a_named_refusal() {
        let e = key_from(env(&[("OTHER", "x")])).unwrap_err();
        assert!(e.contains("CLAUDE_API_KEY") && e.contains("ANTHROPIC_API_KEY"));
    }
}
