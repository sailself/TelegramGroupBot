//! SSE parsing for the Responses API's streaming transport.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::llm::answer_preview::{self, PreviewText};
use crate::llm::transport::sse::{for_each_sse_data_payload, SseFrames};

pub(super) struct ResponsesPreview {
    frames: SseFrames,
    items: HashMap<String, bool>,
    text: PreviewText,
    has_tools: bool,
    function_call: bool,
}

impl ResponsesPreview {
    pub(super) fn begin(has_tools: bool) -> Option<Self> {
        Some(Self {
            frames: SseFrames::default(),
            items: HashMap::new(),
            text: PreviewText::begin()?,
            has_tools,
            function_call: false,
        })
    }

    pub(super) fn push(&mut self, chunk: &[u8]) {
        if self.function_call || !self.text.can_grow() {
            return;
        }
        self.frames.push(chunk, |payload| {
            let Ok(header) = serde_json::from_str::<SseEventHeader<'_>>(payload) else {
                return true;
            };
            match header.event_type.as_deref() {
                Some(
                    "response.function_call_arguments.delta"
                    | "response.function_call_arguments.done",
                ) => {
                    self.function_call = true;
                }
                Some(kind @ ("response.output_item.added" | "response.output_item.done")) => {
                    if let Ok(event) = serde_json::from_str::<PreviewItemEvent<'_>>(payload) {
                        if let Some(item) = event.item {
                            self.function_call = item.kind.as_deref() == Some("function_call");
                            if kind == "response.output_item.added" {
                                if let Some(id) = item.id {
                                    let visible = item.kind.as_deref() == Some("message")
                                        && item.role.as_deref() == Some("assistant")
                                        && preview_phase(item.phase.as_deref(), self.has_tools);
                                    self.items.insert(id.into_owned(), visible);
                                }
                            }
                        }
                    }
                }
                Some("response.output_text.delta") => {
                    if let Ok(event) = serde_json::from_str::<TextDelta<'_>>(payload) {
                        let allowed = event
                            .item_id
                            .as_deref()
                            .and_then(|id| self.items.get(id))
                            .copied()
                            .unwrap_or(!self.has_tools);
                        if let Some(delta) = event.delta.filter(|_| allowed) {
                            self.text.push(&delta);
                        }
                    }
                }
                _ => {}
            }
            if self.function_call {
                answer_preview::reset();
            }
            !self.function_call && self.text.can_grow()
        });
    }
}

fn preview_phase(phase: Option<&str>, has_tools: bool) -> bool {
    phase == Some("final_answer") || (phase.is_none() && !has_tools)
}

#[derive(Deserialize)]
struct PreviewItemEvent<'a> {
    #[serde(borrow)]
    item: Option<PreviewItem<'a>>,
}

#[derive(Deserialize)]
struct PreviewItem<'a> {
    #[serde(borrow)]
    id: Option<Cow<'a, str>>,
    #[serde(rename = "type", borrow)]
    kind: Option<Cow<'a, str>>,
    #[serde(borrow)]
    role: Option<Cow<'a, str>>,
    #[serde(borrow)]
    phase: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct TextDelta<'a> {
    #[serde(borrow)]
    item_id: Option<Cow<'a, str>>,
    #[serde(borrow)]
    delta: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct SseEventHeader<'a> {
    #[serde(rename = "type", borrow)]
    event_type: Option<Cow<'a, str>>,
}

#[derive(Debug)]
pub(super) enum SseParseError {
    InvalidPayload {
        bytes: usize,
        source: serde_json::Error,
    },
    MissingCompletion,
    Incomplete(String),
    Failed(String),
}

impl SseParseError {
    pub(super) fn is_retryable(&self) -> bool {
        matches!(self, Self::InvalidPayload { .. } | Self::MissingCompletion)
    }
}

impl fmt::Display for SseParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPayload { bytes, source } => {
                write!(
                    formatter,
                    "invalid {bytes}-byte SSE event payload: {source}"
                )
            }
            Self::MissingCompletion => {
                formatter.write_str("SSE stream ended before response.completed")
            }
            Self::Incomplete(detail) => write!(formatter, "SSE response incomplete: {detail}"),
            Self::Failed(detail) => write!(formatter, "SSE response failed: {detail}"),
        }
    }
}

impl std::error::Error for SseParseError {}

// Only report known codes. Provider messages and arbitrary code values can
// contain private input, including fragments of the recording.
fn audio_error_detail(event: &Value) -> &'static str {
    let code = event
        .pointer("/response/error/code")
        .or_else(|| event.pointer("/error/code"))
        .or_else(|| event.get("code"))
        .and_then(Value::as_str);
    match code {
        Some("audio_too_large") => ", code=audio_too_large",
        Some("audio_too_long") => ", code=audio_too_long",
        Some("invalid_audio") => ", code=invalid_audio",
        Some("unsupported_audio_format") => ", code=unsupported_audio_format",
        _ => "",
    }
}

fn classify_incomplete_reason(value: Option<&str>) -> &'static str {
    match value {
        Some("max_output_tokens") => "max_output_tokens",
        Some("content_filter") => "content_filter",
        _ => "other",
    }
}

/// A chunked SSE stream whose terminator was cut after a full
/// `response.completed` event is semantically complete; retrying it would
/// only repeat the turn.
pub(super) fn parse_completed_interrupted_sse(partial: &[u8]) -> Option<Value> {
    std::str::from_utf8(partial)
        .ok()
        .and_then(|body| parse_sse_responses_body(body).ok())
}

#[cfg(test)]
pub(super) fn interrupted_body_is_complete_sse(partial: &[u8]) -> bool {
    parse_completed_interrupted_sse(partial).is_some()
}

pub(super) fn parse_sse_responses_body(body: &str) -> std::result::Result<Value, SseParseError> {
    let mut output_items: Vec<Value> = Vec::new();
    let mut response_id: Option<String> = None;
    let mut usage: Option<Value> = None;
    let mut completed = false;
    let mut terminal_error: Option<SseParseError> = None;

    for_each_sse_data_payload(body, |trimmed| {
        if terminal_error.is_some() {
            return Ok(());
        }
        let header = serde_json::from_str::<SseEventHeader<'_>>(trimmed).map_err(|source| {
            crate::llm::transport::sse::SseDecodeError {
                bytes: trimmed.len(),
                source,
            }
        })?;
        let keep_event = match header.event_type.as_deref() {
            Some(
                "response.output_item.done"
                | "response.completed"
                | "response.incomplete"
                | "response.failed"
                | "error",
            ) => true,
            Some("response.created") | None => response_id.is_none(),
            Some(_) => false,
        };
        if !keep_event {
            return Ok(());
        }
        let mut value = serde_json::from_str::<Value>(trimmed).map_err(|source| {
            crate::llm::transport::sse::SseDecodeError {
                bytes: trimmed.len(),
                source,
            }
        })?;
        if response_id.is_none() {
            response_id = value
                .pointer("/response/id")
                .and_then(|value| value.as_str())
                .map(str::to_string);
        }
        match header.event_type.as_deref() {
            Some("response.output_item.done") => {
                if let Some(item) = value
                    .get_mut("item")
                    .map(Value::take)
                    .filter(|v| !v.is_null())
                {
                    output_items.push(item);
                }
            }
            Some("response.completed") => {
                completed = true;
                if usage.is_none() {
                    usage = value
                        .pointer_mut("/response/usage")
                        .map(Value::take)
                        .filter(|v| !v.is_null());
                }
                if output_items.is_empty() {
                    if let Some(Value::Array(items)) =
                        value.pointer_mut("/response/output").map(Value::take)
                    {
                        output_items = items;
                    }
                }
            }
            Some("response.incomplete") => {
                let reason = value
                    .pointer("/response/incomplete_details/reason")
                    .and_then(|value| value.as_str());
                terminal_error = Some(SseParseError::Incomplete(
                    classify_incomplete_reason(reason).to_string(),
                ));
            }
            Some("response.failed") => {
                let message_present = value
                    .pointer("/response/error/message")
                    .and_then(|value| value.as_str())
                    .or_else(|| {
                        value
                            .pointer("/error/message")
                            .and_then(|value| value.as_str())
                    })
                    .is_some();
                terminal_error = Some(SseParseError::Failed(format!(
                    "response_failed(message_present={message_present}{})",
                    audio_error_detail(&value)
                )));
            }
            Some("error") => {
                let message_present = value
                    .pointer("/error/message")
                    .and_then(|value| value.as_str())
                    .or_else(|| value.get("message").and_then(|value| value.as_str()))
                    .is_some();
                terminal_error = Some(SseParseError::Failed(format!(
                    "error_event(message_present={message_present}{})",
                    audio_error_detail(&value)
                )));
            }
            _ => {}
        }
        Ok(())
    })
    .map_err(|err| SseParseError::InvalidPayload {
        bytes: err.bytes,
        source: err.source,
    })?;

    if let Some(err) = terminal_error {
        return Err(err);
    }
    if !completed {
        return Err(SseParseError::MissingCompletion);
    }

    Ok(json!({
        "id": response_id,
        "output": output_items,
        "usage": usage,
    }))
}

pub(super) fn response_output_items_slice(response: &Value) -> &[Value] {
    response
        .get("output")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

pub(super) fn extract_response_output_items(response: &Value) -> Vec<Value> {
    response_output_items_slice(response).to_vec()
}

pub(super) fn extract_response_text(output_items: &[Value]) -> String {
    let mut text_parts = Vec::new();
    let mut reasoning_parts = Vec::new();
    let answer_only = answer_preview::requires_answer_text();
    if answer_only
        && output_items
            .iter()
            .any(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
    {
        // This turn goes back into the tool transcript. Its text is a preamble.
        answer_preview::reset();
        return String::new();
    }

    for item in output_items {
        match item.get("type").and_then(|value| value.as_str()) {
            Some("message") => {
                if answer_only && !preview_phase(item.get("phase").and_then(Value::as_str), false) {
                    continue;
                }
                if let Some(content_items) = item.get("content").and_then(|value| value.as_array())
                {
                    for content_item in content_items {
                        let item_type = content_item.get("type").and_then(|value| value.as_str());
                        if matches!(item_type, Some("output_text") | Some("text")) {
                            if let Some(text) =
                                content_item.get("text").and_then(|value| value.as_str())
                            {
                                let trimmed = text.trim();
                                if !trimmed.is_empty() {
                                    text_parts.push(trimmed.to_string());
                                }
                            }
                        }
                    }
                }
            }
            Some("reasoning") if !answer_only => {
                if let Some(summary_items) = item.get("summary").and_then(|value| value.as_array())
                {
                    for summary_item in summary_items {
                        if let Some(text) =
                            summary_item.get("text").and_then(|value| value.as_str())
                        {
                            let trimmed = text.trim();
                            if !trimmed.is_empty() {
                                reasoning_parts.push(trimmed.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if !text_parts.is_empty() {
        return text_parts.join("\n");
    }
    reasoning_parts.join("\n")
}

#[cfg(test)]
mod preview_tests {
    use super::*;
    use crate::llm::answer_preview::with_preview;
    use tokio::sync::watch;

    #[tokio::test]
    async fn tool_turn_emits_only_final_assistant_text_deltas() {
        let (tx, rx) = watch::channel(String::new());
        with_preview(tx, async {
            let mut preview = ResponsesPreview::begin(true).unwrap();
            for event in [
                json!({"type": "response.output_text.delta", "item_id": "unknown", "delta": "unclassified"}),
                json!({"type": "response.output_item.added", "item": {
                    "id": "intro", "type": "message", "role": "assistant", "phase": "commentary"
                }}),
                json!({"type": "response.output_text.delta", "item_id": "intro", "delta": "preamble"}),
                json!({"type": "response.reasoning_summary_text.delta", "delta": "private"}),
                json!({"type": "response.output_item.added", "item": {
                    "id": "answer", "type": "message", "role": "assistant", "phase": "final_answer"
                }}),
                json!({"type": "response.output_text.delta", "item_id": "answer", "delta": "Visible"}),
                json!({"type": "response.output_text.delta", "item_id": "answer", "delta": " answer"}),
            ] {
                preview.push(format!("data: {event}\n\n").as_bytes());
            }
            assert_eq!(&*rx.borrow(), "Visible answer");

            // Once a turn issues a function call, its preview resets and stops.
            let mut tool_preview = ResponsesPreview::begin(false).unwrap();
            for event in [
                json!({"type": "response.output_item.added", "item": {
                    "id": "pre", "type": "message", "role": "assistant"
                }}),
                json!({"type": "response.output_text.delta", "item_id": "pre", "delta": "Preamble"}),
                json!({"type": "response.function_call_arguments.delta", "delta": "tool"}),
                json!({"type": "response.output_item.added", "item": {
                    "id": "after", "type": "message", "role": "assistant", "phase": "final_answer"
                }}),
                json!({"type": "response.output_text.delta", "item_id": "after", "delta": "Suppressed"}),
            ] {
                tool_preview.push(format!("data: {event}\n\n").as_bytes());
            }
            assert_eq!(&*rx.borrow(), "");
        }).await;
    }

    #[tokio::test]
    async fn private_final_reply_cannot_use_reasoning_or_commentary_as_an_answer() {
        let (tx, _rx) = watch::channel(String::new());
        with_preview(tx, async {
            let output = [
                json!({"type":"message", "phase":"commentary", "content":[{"type":"output_text", "text":"Checking..."}]}),
                json!({"type":"reasoning", "summary":[{"text":"thinking"}]}),
            ];
            assert!(extract_response_text(&output).is_empty());
        }).await;
    }
}
