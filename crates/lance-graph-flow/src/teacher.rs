//! The Claude teacher over Rig (feature `rig`): a cold transport. It sends
//! [`crate::question`] and returns the model's text unchanged; nothing it
//! returns is trusted until [`crate::parse_candidate`] has read it.
//!
//! The key is read from the environment: `ANTHROPIC_API_KEY`, else
//! `CLAUDE_API_KEY` (the name the owner's HIVE environment uses). The base URL
//! is Rig's default (`https://api.anthropic.com`). No key is ever taken from a
//! file, an argument or the question, and none is printed.

use rig::completion::{CompletionRequest, ToolDefinition};
use rig::message::AssistantContent;
use rig::operation::Completion;
use rig::providers::anthropic::Anthropic;
use rig::{DynModel, ModelExt};
use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};

use crate::{validate_microcode, ColdArtifact, MicrocodeRefusal, TeacherTurn};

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
    let agent = Anthropic::new(key).completion(model).instruct(PREAMBLE);
    let answer = agent.prompt(question).await.map_err(|e| e.to_string())?;
    Ok(answer.output())
}

/// The microcode's wire form: the schema of Rig's `submit` tool. Cold only;
/// [`turn_from`] turns it into the typed [`crate::Microcode`] once.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WireMicrocode {
    /// The registered methods proposed, in order of preference. Empty when
    /// abstaining.
    pub plans: Vec<WirePlan>,
    /// True when no registered method answers the question.
    pub abstain: bool,
}

/// One proposed method: its class as `0x…` hex and its method id.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WirePlan {
    pub class: String,
    pub method: u32,
}

/// The preamble of the tool-use mode: answer by calling `submit`.
pub const MICROCODE_PREAMBLE: &str = "You are a teacher for a typed reasoning substrate. \
Answer by calling the submit tool exactly once: list the registered methods that answer the \
question, or set abstain when none does. Any text you write besides the tool call is kept as a \
note and never read by the substrate.";

/// Split one response into its parts: every text part joins the cold
/// artifact, every `submit` call's arguments are microcode candidates.
pub fn turn_from(texts: Vec<String>, submits: Vec<serde_json::Value>) -> TeacherTurn {
    let cold = ColdArtifact {
        prose: texts.join("\n"),
    };
    let microcode = match submits.as_slice() {
        [] => Err(MicrocodeRefusal::NoSubmit),
        [one] => match serde_json::from_value::<WireMicrocode>(one.clone()) {
            Err(e) => Err(MicrocodeRefusal::Schema(e.to_string())),
            Ok(w) => {
                let plans: Vec<(&str, u32)> = w
                    .plans
                    .iter()
                    .map(|p| (p.class.as_str(), p.method))
                    .collect();
                validate_microcode(&plans, w.abstain)
            }
        },
        _ => Err(MicrocodeRefusal::SeveralSubmits),
    };
    TeacherTurn { microcode, cold }
}

/// Ask `model` the question in the tool-use mode: one completion with the
/// `submit` tool, read raw so the prose is kept beside the microcode rather
/// than dropped.
pub async fn ask_microcode(model: &str, question: &str) -> Result<TeacherTurn, String> {
    let key = key_from(|v| std::env::var(v).ok())?;
    submit_to(Anthropic::new(key).completion(model), question).await
}

/// [`ask_microcode`] of any model there is. The tool is offered and asked for
/// in the preamble, not forced: the newer Claude models refuse a forced tool
/// choice, and a turn without a call is [`MicrocodeRefusal::NoSubmit`].
pub async fn submit_to(
    model: impl Into<DynModel<Completion>>,
    question: &str,
) -> Result<TeacherTurn, String> {
    let submit = ToolDefinition::new(
        "submit".try_into().map_err(|e| format!("{e}"))?,
        "Submit the registered methods that answer the question, or abstain.",
        schema_for!(WireMicrocode).to_value(),
    );
    let request = CompletionRequest::new(question)
        .preamble(MICROCODE_PREAMBLE)
        .tool(submit);
    let response = model.into().call(request).await;
    let response = response.map_err(|e| e.to_string())?;
    let (mut texts, mut submits) = (Vec::new(), Vec::new());
    for part in response.choice {
        match part {
            AssistantContent::Text(t) => texts.push(t.text),
            AssistantContent::ToolCall(c) if c.function.name == "submit" => {
                submits.push(c.function.arguments.into())
            }
            _ => {}
        }
    }
    Ok(turn_from(texts, submits))
}

#[cfg(test)]
mod tests {
    use super::{key_from, submit_to, turn_from, MICROCODE_PREAMBLE};
    use crate::{Microcode, MicrocodeRefusal};
    use serde_json::json;

    #[test]
    fn a_submit_becomes_microcode_and_the_prose_stays_cold() {
        let t = turn_from(
            vec!["I think it is item 2.".into()],
            vec![json!({"plans": [{"class": "0x51160001", "method": 515}], "abstain": false})],
        );
        let Ok(Microcode::Plans(p)) = t.microcode else {
            panic!("{t:?}");
        };
        assert_eq!((p[0].class, p[0].method.0), (0x5116_0001, 515));
        assert_eq!(t.cold.prose, "I think it is item 2.");
    }

    /// The prose is never parsed: a well-formed marker line in it does not
    /// stand in for a missing tool call.
    #[test]
    fn a_marker_line_in_the_prose_is_not_microcode() {
        let prose = "CANDIDATE class=0x51160001 method=515".to_string();
        let t = turn_from(vec![prose.clone()], vec![]);
        assert_eq!(t.microcode, Err(MicrocodeRefusal::NoSubmit));
        assert_eq!(t.cold.prose, prose);
    }

    #[test]
    fn tool_use_turns_are_refused_by_name() {
        let plan = json!({"plans": [{"class": "0x1", "method": 1}], "abstain": false});
        assert_eq!(
            turn_from(vec!["prose only".into()], vec![]).microcode,
            Err(MicrocodeRefusal::NoSubmit)
        );
        assert_eq!(
            turn_from(vec![], vec![plan.clone(), plan]).microcode,
            Err(MicrocodeRefusal::SeveralSubmits)
        );
        assert!(matches!(
            turn_from(vec![], vec![json!({"plans": "none"})]).microcode,
            Err(MicrocodeRefusal::Schema(_))
        ));
        assert_eq!(
            turn_from(vec![], vec![json!({"plans": [], "abstain": true})]).microcode,
            Ok(Microcode::Abstain)
        );
    }

    /// Through Rig's own request and response, with a model that is a script.
    #[tokio::test]
    async fn the_model_is_offered_submit_and_its_call_is_read() {
        use rig::test_utils::{MockRuntime, MockScript, MockTurn};
        type Mock = rig::Model<MockScript, MockRuntime>;

        let args = json!({"plans": [{"class": "0x51160001", "method": 515}], "abstain": false});
        let talks = "I think it is item 2.";
        let turns = [
            MockTurn::tool_call("a", "submit", args),
            MockTurn::text(talks),
        ];
        let model = Mock::from_turns(turns);
        let turn = submit_to(model.clone(), "Which one?").await.unwrap();
        let Ok(Microcode::Plans(p)) = turn.microcode else {
            panic!("{turn:?}");
        };
        assert_eq!((p[0].class, p[0].method.0), (0x5116_0001, 515));
        let turn = submit_to(model.clone(), "Which one?").await.unwrap();
        assert_eq!(turn.microcode, Err(MicrocodeRefusal::NoSubmit));
        assert_eq!(turn.cold.prose, talks);

        let asked = &model.requests()[0];
        assert_eq!(asked.system_instructions(), Some(MICROCODE_PREAMBLE));
        assert_eq!(asked.tools[0].name, "submit");
        let properties = &asked.tools[0].parameters["properties"];
        assert!(properties["plans"].is_object() && properties["abstain"].is_object());
    }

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
