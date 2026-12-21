use std::borrow::Cow;

use reqwest::StatusCode;
use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::llm::answer_preview::{self, PreviewText};
use crate::llm::transport::body::{read_body_with_chunks, BodyRead, DEFAULT_JSON_BODY_LIMIT};
use crate::llm::transport::sse::{for_each_sse_data_payload, SseDecodeError, SseFrames};
use crate::llm::transport::ProviderError;

pub(super) async fn read_gemini_stream(
    response: reqwest::Response,
) -> Result<Value, ProviderError> {
    let mut preview = PreviewText::begin();
    let mut frames = SseFrames::default();
    let body = read_body_with_chunks(response, "gemini", DEFAULT_JSON_BODY_LIMIT, |chunk| {
        if let Some(writer) = preview.as_mut().filter(|writer| writer.can_grow()) {
            let mut blocked = false;
            frames.push(chunk, |payload| {
                if let Ok(event) = serde_json::from_str::<PreviewEvent<'_>>(payload) {
                    blocked = append_visible_parts(writer, event);
                }
                !blocked && writer.can_grow()
            });
            if blocked {
                answer_preview::reset();
                preview = None;
            }
        }
    })
    .await;
    let result = match body {
        Ok(BodyRead::Complete(bytes)) => decode_stream(&bytes),
        Ok(BodyRead::Interrupted { error, .. }) | Err(error) => Err(error),
    };
    if result.is_err() {
        answer_preview::reset();
    }
    result
}

#[derive(Deserialize)]
struct PreviewEvent<'a> {
    #[serde(borrow)]
    candidates: Option<Vec<PreviewCandidate<'a>>>,
    error: Option<IgnoredAny>,
}

#[derive(Deserialize)]
struct PreviewCandidate<'a> {
    #[serde(borrow)]
    content: Option<PreviewContent<'a>>,
}

#[derive(Deserialize)]
struct PreviewContent<'a> {
    #[serde(borrow)]
    parts: Option<Vec<PreviewPart<'a>>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PreviewPart<'a> {
    #[serde(borrow)]
    text: Option<Cow<'a, str>>,
    thought: Option<bool>,
    function_call: Option<IgnoredAny>,
}

fn append_visible_parts(preview: &mut PreviewText, event: PreviewEvent<'_>) -> bool {
    if event.error.is_some() {
        return true;
    }
    let Some(parts) = event
        .candidates
        .and_then(|candidates| candidates.into_iter().next())
        .and_then(|candidate| candidate.content)
        .and_then(|content| content.parts)
    else {
        return false;
    };
    if parts.iter().any(|part| part.function_call.is_some()) {
        return true;
    }
    for part in parts {
        if let Some(text) = part.text.filter(|_| part.thought != Some(true)) {
            preview.push(&text);
        }
    }
    false
}

fn decode_stream(bytes: &[u8]) -> Result<Value, ProviderError> {
    let body = std::str::from_utf8(bytes)
        .map_err(|_| ProviderError::decode("gemini", "invalid UTF-8 in SSE response", true))?;
    let mut response = json!({});
    let mut candidate = json!({});
    let mut role = None;
    let mut parts: Vec<Value> = Vec::new();
    let mut provider_error = None;
    for_each_sse_data_payload(body, |data| {
        if provider_error.is_some() {
            return Ok(());
        }
        let event = serde_json::from_str::<Value>(data).map_err(|source| SseDecodeError {
            bytes: data.len(),
            source,
        })?;
        if let Some(error) = event.get("error").filter(|value| !value.is_null()) {
            provider_error = Some(stream_error(error));
            return Ok(());
        }
        for field in [
            "promptFeedback",
            "usageMetadata",
            "modelVersion",
            "responseId",
        ] {
            if let Some(value) = event.get(field).filter(|value| !value.is_null()) {
                merge_non_null(&mut response[field], value);
            }
        }
        if let Some(chunk) = event.pointer("/candidates/0").and_then(Value::as_object) {
            for (field, value) in chunk {
                if field != "content" && !value.is_null() {
                    merge_non_null(&mut candidate[field], value);
                }
            }
            if let Some(content) = chunk.get("content") {
                if let Some(value) = content.get("role").filter(|value| !value.is_null()) {
                    role = Some(value.clone());
                }
                if let Some(deltas) = content.get("parts").and_then(Value::as_array) {
                    for delta in deltas {
                        append_part(&mut parts, delta);
                    }
                }
            }
        }
        Ok(())
    })
    .map_err(|err| ProviderError::decode("gemini", err.to_string(), true))?;
    if let Some(error) = provider_error {
        return Err(error);
    }
    // Prompt-level safety rejection has no candidate or finish reason.
    if candidate.get("finishReason").is_none()
        && response.pointer("/promptFeedback/blockReason").is_none()
    {
        return Err(ProviderError::decode(
            "gemini",
            "SSE response ended before a finish reason",
            true,
        ));
    }
    if !parts.is_empty() {
        candidate["content"] = json!({"parts": parts});
        if let Some(role) = role {
            candidate["content"]["role"] = role;
        }
    }
    response["candidates"] = json!([candidate]);
    Ok(response)
}

fn stream_error(error: &Value) -> ProviderError {
    let status = error
        .get("code")
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .and_then(|code| StatusCode::from_u16(code).ok())
        .filter(|status| status.is_client_error() || status.is_server_error())
        .or_else(|| match error.get("status").and_then(Value::as_str) {
            Some("RESOURCE_EXHAUSTED") => Some(StatusCode::TOO_MANY_REQUESTS),
            Some("UNAVAILABLE") => Some(StatusCode::SERVICE_UNAVAILABLE),
            Some("INTERNAL") => Some(StatusCode::INTERNAL_SERVER_ERROR),
            Some("DEADLINE_EXCEEDED") => Some(StatusCode::GATEWAY_TIMEOUT),
            _ => None,
        });
    let detail = "SSE response contained an error event";
    match status {
        Some(status) => ProviderError::http("gemini", status, None, detail.into(), None),
        None => ProviderError::decode("gemini", detail, false),
    }
}

fn merge_non_null(target: &mut Value, value: &Value) {
    if let (Some(target), Some(fields)) = (target.as_object_mut(), value.as_object()) {
        target.extend(
            fields
                .iter()
                .filter(|(_, value)| !value.is_null())
                .map(|(key, value)| (key.clone(), value.clone())),
        );
    } else {
        *target = value.clone();
    }
}

fn append_part(parts: &mut Vec<Value>, delta: &Value) {
    let text = delta.get("text").and_then(Value::as_str);
    if let (Some(last), Some(text)) = (parts.last_mut(), text) {
        let compatible = last
            .get("thought")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            == delta
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let is_text_part = |part: &Value| {
            part.as_object().is_some_and(|fields| {
                fields
                    .keys()
                    .all(|key| matches!(key.as_str(), "text" | "thought" | "thoughtSignature"))
            })
        };
        let signature = delta
            .get("thoughtSignature")
            .filter(|value| !value.is_null());
        let last_signed = last
            .get("thoughtSignature")
            .is_some_and(|value| !value.is_null());
        // Streamed text turns aren't replayed in a tool transcript. Coalesce
        // deltas across a signature boundary so tokens stay contiguous, but
        // retain separate signed parts if both carry a signature.
        if compatible
            && is_text_part(last)
            && is_text_part(delta)
            && (!last_signed || signature.is_none())
        {
            if let Some(Value::String(previous)) = last.get_mut("text") {
                previous.push_str(text);
                if let Some(signature) = signature {
                    last["thoughtSignature"] = signature.clone();
                }
                return;
            }
        }
    }
    parts.push(delta.clone());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::gemini::{extract_text_from_response_value, validate_text_response};
    use tokio::sync::watch;

    #[tokio::test]
    async fn preview_omits_thought_tool_and_code_output() {
        let (tx, rx) = watch::channel(String::new());
        answer_preview::with_preview(tx, async {
            let mut preview = PreviewText::begin().unwrap();
            let chunk = json!({"candidates":[{"content":{"parts":[
                {"thought":true, "text":"secret"}, {"codeExecutionResult":{"output":"raw"}},
                {"text":"Visible "}
            ]}}]})
            .to_string();
            let event = serde_json::from_str::<PreviewEvent<'_>>(&chunk).unwrap();
            assert!(!append_visible_parts(&mut preview, event));
            let chunk = json!({"candidates":[{"content":{"parts":[{"text":"text"}]}}]}).to_string();
            let event = serde_json::from_str::<PreviewEvent<'_>>(&chunk).unwrap();
            assert!(!append_visible_parts(&mut preview, event));
            assert_eq!(&*rx.borrow(), "Visible text");
            let chunk = json!({"candidates":[{"content":{"parts":[
                {"text":"tool preamble"}, {"functionCall":{"name":"search","args":{"query":"private"}}}
            ]}}]})
            .to_string();
            let event = serde_json::from_str::<PreviewEvent<'_>>(&chunk).unwrap();
            assert!(append_visible_parts(&mut preview, event));
            assert_eq!(&*rx.borrow(), "Visible text");
        })
        .await;
    }

    #[test]
    fn thought_signature_boundary_merges_without_newline() {
        let body = concat!(
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"The answer is 42\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\".\",\"thoughtSignature\":\"sig1\"}]},\"finishReason\":\"STOP\"}]}\n\n",
        );
        let combined = decode_stream(body.as_bytes()).unwrap();
        validate_text_response(&combined, false).unwrap();
        assert_eq!(
            extract_text_from_response_value(&combined),
            "The answer is 42."
        );
        assert_eq!(
            combined.pointer("/candidates/0/content/parts/0/thoughtSignature"),
            Some(&json!("sig1"))
        );
    }

    #[test]
    fn null_finish_reason_does_not_complete_stream() {
        let body = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"partial\"}]},\"finishReason\":null}]}\n\n";
        let err = decode_stream(body.as_bytes()).unwrap_err();
        assert!(err.is_retryable());
        assert!(err.to_string().contains("finish reason"));
    }

    #[test]
    fn sse_error_event_maps_to_retryable_http_status() {
        let body = "data: {\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"overloaded\"}}\n\n";
        let err = decode_stream(body.as_bytes()).unwrap_err();
        assert!(matches!(
            err,
            ProviderError::Http {
                status: StatusCode::SERVICE_UNAVAILABLE,
                ..
            }
        ));
        assert!(err.is_retryable());
    }

    #[test]
    fn stream_reconstructs_text_and_holds_back_incomplete_results() {
        let body = concat!(
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"ans\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"wer\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"candidatesTokenCount\":2}}\n\n",
        );
        let combined = decode_stream(body.as_bytes()).unwrap();
        validate_text_response(&combined, false).unwrap();
        assert_eq!(extract_text_from_response_value(&combined), "answer");
        assert_eq!(combined["usageMetadata"]["candidatesTokenCount"], 2);
        let first_chunk = body.split("\n\n").next().unwrap();
        assert!(decode_stream(first_chunk.as_bytes()).is_err());
    }
}
