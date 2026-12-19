//! SSE parsing for the Responses API's streaming transport.

use std::borrow::Cow;
use std::fmt;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::llm::transport::sse::for_each_sse_data_payload;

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

    for item in output_items {
        match item.get("type").and_then(|value| value.as_str()) {
            Some("message") => {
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
            Some("reasoning") => {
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
