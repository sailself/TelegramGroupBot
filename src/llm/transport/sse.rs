//! Server-sent-events decoding shared by the Responses and Codex image
//! transports: `data:` lines are joined per blank-line-separated event and
//! parsed as JSON.

use std::fmt;

#[cfg(test)]
use serde_json::Value;

pub(crate) fn content_type_is(headers: &reqwest::header::HeaderMap, expected: &str) -> bool {
    headers
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case(expected))
}

/// Frame complete events across arbitrary HTTP chunk boundaries. Buffer the
/// raw event until its delimiter so a split UTF-8 code point is safe.
#[derive(Default)]
pub(crate) struct SseFrames {
    event: Vec<u8>,
    line_len: usize,
    carriage_return_only: bool,
}

impl SseFrames {
    /// Return false from the callback to stop framing previews for this turn.
    pub(crate) fn push(&mut self, chunk: &[u8], mut on_payload: impl FnMut(&str) -> bool) {
        for part in chunk.split_inclusive(|&byte| byte == b'\n') {
            self.event.extend_from_slice(part);
            let line_ended = part.last() == Some(&b'\n');
            let content = &part[..part.len() - usize::from(line_ended)];
            if !content.is_empty() {
                self.carriage_return_only = self.line_len == 0 && content == b"\r";
                self.line_len += content.len();
            }
            if line_ended {
                if self.line_len == 0 || self.carriage_return_only {
                    let mut keep_framing = true;
                    if let Ok(event) = std::str::from_utf8(&self.event) {
                        let _ = for_each_sse_data_payload(event, |payload| {
                            keep_framing = on_payload(payload);
                            Ok(())
                        });
                    }
                    self.event.clear();
                    if !keep_framing {
                        return;
                    }
                }
                self.line_len = 0;
                self.carriage_return_only = false;
            }
        }
    }
}

#[derive(Debug)]
pub struct SseDecodeError {
    pub bytes: usize,
    pub source: serde_json::Error,
}

impl fmt::Display for SseDecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid {}-byte SSE event payload: {}",
            self.bytes, self.source
        )
    }
}

impl std::error::Error for SseDecodeError {}

/// Iterate every `data:` payload in `body` in order. Single-line `data:` events
/// borrow `&str` without heap allocation; `[DONE]` markers, empty events,
/// comments and non-`data` fields (`event:`, `id:`) are skipped.
pub fn for_each_sse_data_payload(
    body: &str,
    mut on_payload: impl FnMut(&str) -> Result<(), SseDecodeError>,
) -> Result<(), SseDecodeError> {
    let mut current_data_lines: Vec<&str> = Vec::new();
    let mut joined = String::new();

    fn flush(
        lines: &mut Vec<&str>,
        joined: &mut String,
        on_payload: &mut impl FnMut(&str) -> Result<(), SseDecodeError>,
    ) -> Result<(), SseDecodeError> {
        let trimmed = match lines.len() {
            0 => return Ok(()),
            1 => lines[0].trim(),
            _ => {
                joined.clear();
                for (index, part) in lines.iter().enumerate() {
                    if index > 0 {
                        joined.push('\n');
                    }
                    joined.push_str(part);
                }
                joined.trim()
            }
        };
        lines.clear();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }
        on_payload(trimmed)
    }

    for line in body.lines() {
        if line.trim().is_empty() {
            flush(&mut current_data_lines, &mut joined, &mut on_payload)?;
            continue;
        }
        if let Some(data) = line.strip_prefix("data:") {
            current_data_lines.push(data.trim_start());
        }
    }
    flush(&mut current_data_lines, &mut joined, &mut on_payload)?;

    Ok(())
}

/// Decode every `data:` event in `body` as JSON, in order. `[DONE]` markers,
/// empty events, comments and non-`data` fields (`event:`, `id:`) are skipped.
#[cfg(test)]
pub fn parse_sse_data_events(body: &str) -> Result<Vec<Value>, SseDecodeError> {
    let mut events = Vec::new();
    for_each_sse_data_payload(body, |trimmed| {
        let value = serde_json::from_str::<Value>(trimmed).map_err(|source| SseDecodeError {
            bytes: trimmed.len(),
            source,
        })?;
        events.push(value);
        Ok(())
    })?;
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn frames_crlf_multiline_and_split_utf8_across_single_byte_chunks() {
        let wire = "data: {\"delta\":\r\ndata: \"🦀\"}\r\n\r\ndata: [DONE]\n\n";
        let mut frames = SseFrames::default();
        let mut values = Vec::new();
        for byte in wire.as_bytes() {
            frames.push(std::slice::from_ref(byte), |payload| {
                values.push(serde_json::from_str::<Value>(payload).unwrap());
                true
            });
        }
        assert_eq!(values, [json!({"delta": "🦀"})]);
    }

    #[test]
    fn joins_multi_line_data_and_ignores_other_fields() {
        let body = "event: response.created\nid: 1\ndata: {\"type\":\n\
                    data:  \"response.created\"}\n\n\
                    : keepalive comment\n\n\
                    data: {\"type\":\"response.completed\"}\n";
        let events = parse_sse_data_events(body).expect("valid stream");
        assert_eq!(
            events,
            vec![
                json!({"type": "response.created"}),
                json!({"type": "response.completed"})
            ]
        );
    }

    #[test]
    fn skips_done_markers_and_empty_events() {
        let body = "data: [DONE]\n\ndata:\n\ndata: {\"a\":1}\n\n";
        let events = parse_sse_data_events(body).expect("valid stream");
        assert_eq!(events, vec![json!({"a": 1})]);
    }

    #[test]
    fn reports_invalid_json_payloads_with_their_size() {
        let err = parse_sse_data_events("data: {not json\n\n").expect_err("invalid payload");
        assert_eq!(err.bytes, "{not json".len());
        assert!(err
            .to_string()
            .starts_with("invalid 9-byte SSE event payload"));
    }
}
