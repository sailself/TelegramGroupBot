//! Building the Responses API request payload and its logging summaries.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::{engine::general_purpose, Engine as _};
use serde_json::{json, Value};
use tracing::warn;

use crate::config::{ThirdPartyModelConfig, ThirdPartyProvider, CONFIG};
use crate::llm::media::{MediaFile, MediaKind};
use crate::llm::openai_codex;
use crate::llm::runtime_models::CodexSelectedModelRecord;

use super::codex_identity::CodexRequestIdentity;

const CODEX_FREEFORM_STYLE_GUIDANCE: &str = r#"Keep the answer substantive: retain requested facts, supporting evidence, important qualifications, and next actions. If shortening, remove preambles, repetition, empty encouragement, optional background, and routine sign-offs first.
Task-specific format and length requirements take precedence."#;
pub(super) const MAX_RESPONSES_AUDIO_BYTES: usize = 50 * 1024 * 1024;
pub(super) const AUDIO_PROCESSING_ERROR_PLACEHOLDER: &str =
    "audio content omitted because it could not be processed";
pub(super) const AUDIO_TOO_LARGE_PLACEHOLDER: &str =
    "audio content omitted because it exceeded the supported size limit; use a smaller audio file";
pub(super) const UNSUPPORTED_AUDIO_FORMAT_PLACEHOLDER: &str =
    "audio content omitted because its format is not supported; use wav, mp3, m4a, webm, or ogg";
static SESSION_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(super) fn generate_session_id() -> String {
    let counter = SESSION_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = chrono::Utc::now().timestamp_millis();
    format!("tg-codex-{now}-{counter}")
}

pub(super) fn responses_payload_tools(payload: &Value) -> Option<&[Value]> {
    payload
        .get("tools")
        .and_then(Value::as_array)
        .or_else(|| {
            payload
                .pointer("/input/0")
                .filter(|item| item.get("type").and_then(Value::as_str) == Some("additional_tools"))
                .and_then(|item| item.get("tools"))
                .and_then(Value::as_array)
        })
        .map(Vec::as_slice)
}

pub(super) fn summarize_responses_payload(payload: &Value) -> String {
    let model = payload
        .get("model")
        .and_then(|value| value.as_str())
        .unwrap_or("unknown");
    let input_items = payload
        .get("input")
        .and_then(|value| value.as_array())
        .map(|items| items.len())
        .unwrap_or(0);
    let input_images = count_input_content_type(payload, "input_image");
    let input_audios = count_input_content_type(payload, "input_audio");
    let tools = responses_payload_tools(payload);
    let tool_names = tools
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| {
                    tool.get("name")
                        .and_then(|value| value.as_str())
                        .or_else(|| tool.get("type").and_then(|value| value.as_str()))
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let reasoning = payload
        .pointer("/reasoning/effort")
        .and_then(|value| value.as_str())
        .unwrap_or("default");
    let session_id = payload
        .get("prompt_cache_key")
        .and_then(|value| value.as_str())
        .unwrap_or("none");
    let stream = payload
        .get("stream")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);

    format!(
        "model={model}, session_id={session_id}, input_items={input_items}, input_images={input_images}, input_audios={input_audios}, tools={}, tool_names=[{}], stream={stream}, reasoning={reasoning}",
        tool_names.len(),
        tool_names.join(",")
    )
}

fn count_input_content_type(payload: &Value, content_type: &str) -> usize {
    payload
        .get("input")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("content").and_then(|value| value.as_array()))
                .flatten()
                .filter(|item| {
                    item.get("type").and_then(|value| value.as_str()) == Some(content_type)
                })
                .count()
        })
        .unwrap_or(0)
}

pub(super) fn summarize_output_items(output_items: &[Value]) -> String {
    let mut counts = BTreeMap::new();
    for item in output_items {
        let item_type = item
            .get("type")
            .and_then(|value| value.as_str())
            .unwrap_or("unknown");
        *counts.entry(item_type.to_string()).or_insert(0usize) += 1;
    }

    counts
        .into_iter()
        .map(|(item_type, count)| format!("{item_type}:{count}"))
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn debug_model_label(model_config: &ThirdPartyModelConfig) -> &str {
    if model_config.provider == ThirdPartyProvider::OpenAICodex {
        model_config.name.as_str()
    } else {
        model_config.id.as_str()
    }
}

pub(super) fn build_responses_system_prompt(
    system_prompt: &str,
    model_config: &ThirdPartyModelConfig,
    codex_prompt_style: crate::llm::CodexPromptStyle,
    extra_guidance: Option<&str>,
) -> String {
    let mut sections = vec![system_prompt.to_string()];

    if model_config.provider == ThirdPartyProvider::OpenAICodex
        && codex_prompt_style == crate::llm::CodexPromptStyle::FreeformAnswer
    {
        sections.push(CODEX_FREEFORM_STYLE_GUIDANCE.to_string());
    }

    if let Some(guidance) = extra_guidance
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        sections.push(guidance.to_string());
    }

    sections.join("\n\n")
}

fn strip_mime_params(mime: &str) -> &str {
    mime.split(';').next().unwrap_or("").trim()
}

pub(super) fn canonical_responses_audio_mime(mime: &str) -> Option<&'static str> {
    let base = strip_mime_params(mime);
    if base.eq_ignore_ascii_case("audio/wav")
        || base.eq_ignore_ascii_case("audio/x-wav")
        || base.eq_ignore_ascii_case("audio/wave")
        || base.eq_ignore_ascii_case("audio/vnd.wave")
    {
        Some("audio/wav")
    } else if base.eq_ignore_ascii_case("audio/mpeg") || base.eq_ignore_ascii_case("audio/mp3") {
        Some("audio/mpeg")
    } else if base.eq_ignore_ascii_case("audio/mp4")
        || base.eq_ignore_ascii_case("audio/m4a")
        || base.eq_ignore_ascii_case("audio/x-m4a")
    {
        Some("audio/mp4")
    } else if base.eq_ignore_ascii_case("audio/webm") {
        Some("audio/webm")
    } else if base.eq_ignore_ascii_case("audio/ogg")
        || base.eq_ignore_ascii_case("audio/oga")
        || base.eq_ignore_ascii_case("application/ogg")
    {
        Some("audio/ogg")
    } else {
        None
    }
}

fn canonical_responses_audio_mime_from_detected(detected: &str) -> Option<&'static str> {
    canonical_responses_audio_mime(detected).or_else(|| {
        let base = strip_mime_params(detected);
        if base.eq_ignore_ascii_case("video/mp4") {
            Some("audio/mp4")
        } else if base.eq_ignore_ascii_case("video/webm") {
            Some("audio/webm")
        } else if base.eq_ignore_ascii_case("audio/opus") {
            // `infer` 0.15 matches RFC 7845 Ogg Opus (`OggS` + `OpusHead` at
            // byte offset 28, len > 35 — used by Telegram voice notes) as
            // `"audio/opus"` before `"audio/ogg"`. `is_ogg_opus` already checks
            // the Ogg container, so mapping detected `"audio/opus"` to
            // `"audio/ogg"` is container-safe while keeping declared `"audio/opus"`
            // unmapped in `canonical_responses_audio_mime`.
            Some("audio/ogg")
        } else {
            None
        }
    })
}

fn resolve_responses_audio_mime(file: &MediaFile) -> Option<&'static str> {
    if let Some(detected) = crate::llm::media::detect_mime_type(file.bytes()) {
        return canonical_responses_audio_mime_from_detected(&detected);
    }
    canonical_responses_audio_mime(&file.mime_type)
}

fn encode_data_url(mime_type: &str, bytes: &[u8]) -> String {
    let mut url = String::with_capacity(
        "data:;base64,".len() + mime_type.len() + bytes.len().div_ceil(3) * 4,
    );
    url.push_str("data:");
    url.push_str(mime_type);
    url.push_str(";base64,");
    general_purpose::STANDARD.encode_string(bytes, &mut url);
    url
}

fn resolve_responses_image_mime(file: &MediaFile) -> String {
    if let Some(detected) = crate::llm::media::detect_mime_type(file.bytes()) {
        return detected;
    }
    let base = strip_mime_params(&file.mime_type);
    if base.len() > "image/".len()
        && base
            .get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("image/"))
    {
        base.to_string()
    } else {
        "image/png".to_string()
    }
}

pub(super) fn build_responses_user_input(
    user_content: &str,
    media_files: &[MediaFile],
    allow_audio: bool,
) -> Vec<Value> {
    build_responses_user_input_with_audio_limit(
        user_content,
        media_files,
        allow_audio,
        MAX_RESPONSES_AUDIO_BYTES,
    )
}

pub(super) fn build_responses_user_input_with_audio_limit(
    user_content: &str,
    media_files: &[MediaFile],
    allow_audio: bool,
    max_audio_bytes: usize,
) -> Vec<Value> {
    let mut content = vec![json!({
        "type": "input_text",
        "text": user_content.to_string(),
    })];

    for file in media_files {
        match file.kind {
            MediaKind::Image => {
                let mime_type = resolve_responses_image_mime(file);
                let data_url = encode_data_url(&mime_type, file.bytes());
                content.push(json!({
                    "type": "input_image",
                    "detail": "auto",
                    "image_url": data_url,
                }));
            }
            MediaKind::Audio => {
                if !allow_audio {
                    warn!(
                        display_name = ?file.display_name,
                        mime_type = %file.mime_type,
                        "Skipping audio input for a Responses model without audio support"
                    );
                    continue;
                }
                let audio_data = file.bytes();
                if audio_data.is_empty() {
                    warn!(
                        display_name = ?file.display_name,
                        mime_type = %file.mime_type,
                        "Skipping empty audio input for Responses provider"
                    );
                    content.push(json!({
                        "type": "input_text",
                        "text": AUDIO_PROCESSING_ERROR_PLACEHOLDER,
                    }));
                    continue;
                }
                if audio_data.len() > max_audio_bytes {
                    warn!(
                        display_name = ?file.display_name,
                        bytes = audio_data.len(),
                        max_bytes = max_audio_bytes,
                        "Skipping oversized audio input for Responses provider"
                    );
                    content.push(json!({
                        "type": "input_text",
                        "text": AUDIO_TOO_LARGE_PLACEHOLDER,
                    }));
                    continue;
                }
                let Some(canonical_mime) = resolve_responses_audio_mime(file) else {
                    warn!(
                        display_name = ?file.display_name,
                        mime_type = %file.mime_type,
                        "Skipping unsupported audio format for Responses provider"
                    );
                    content.push(json!({
                        "type": "input_text",
                        "text": UNSUPPORTED_AUDIO_FORMAT_PLACEHOLDER,
                    }));
                    continue;
                };
                let data_url = encode_data_url(canonical_mime, audio_data);
                content.push(json!({
                    "type": "input_audio",
                    "audio_url": data_url,
                }));
            }
            MediaKind::Video | MediaKind::Document => {}
        }
    }

    vec![json!({
        "type": "message",
        "role": "user",
        "content": content,
    })]
}

pub(super) fn build_native_codex_web_search_tool_from_record(
    model_config: &ThirdPartyModelConfig,
    record: &CodexSelectedModelRecord,
) -> Option<Value> {
    if model_config.provider != ThirdPartyProvider::OpenAICodex
        || record.slug != model_config.model
        || record.use_responses_lite
    {
        return None;
    }

    openai_codex::build_native_web_search_tool_from_record(
        record.supports_search_tool,
        record.web_search_tool_type,
        openai_codex::native_web_search_mode(),
        &CONFIG.codex.web_search_allowed_domains,
        Some(&CONFIG.codex.web_search_context_size),
    )
}

fn remove_input_image_details(value: &mut Value) {
    match value {
        Value::Array(items) => {
            for item in items {
                remove_input_image_details(item);
            }
        }
        Value::Object(object) => {
            if object.get("type").and_then(Value::as_str) == Some("input_image") {
                object.remove("detail");
            }
            for child in object.values_mut() {
                remove_input_image_details(child);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_responses_payload(
    model_config: &ThirdPartyModelConfig,
    instructions: &str,
    mut input_items: Vec<Value>,
    tools: Option<Vec<Value>>,
    session_id: &str,
    identity: Option<&CodexRequestIdentity>,
    streaming_sse: bool,
) -> (Value, bool) {
    let use_lite = identity.is_some_and(|identity| identity.use_responses_lite);
    let mut payload = if use_lite {
        for input_item in &mut input_items {
            remove_input_image_details(input_item);
        }
        let mut prefix = vec![json!({
            "type": "additional_tools",
            "role": "developer",
            "tools": tools.unwrap_or_default(),
        })];
        if !instructions.is_empty() {
            prefix.push(json!({
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": instructions}],
            }));
        }
        input_items.splice(0..0, prefix);
        json!({
            "model": model_config.model,
            "input": input_items,
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "store": false,
            "stream": streaming_sse,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": session_id,
            "text": {"verbosity": "medium"},
        })
    } else {
        let mut payload = json!({
            "model": model_config.model,
            "instructions": instructions,
            "input": input_items,
            "tool_choice": "auto",
            "parallel_tool_calls": true,
            "store": false,
            "stream": streaming_sse,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": session_id,
            "text": {"verbosity": "medium"},
        });
        if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
            payload["tools"] = Value::Array(tools);
        }
        payload
    };

    let effort = identity.and_then(|identity| identity.reasoning_effort.clone());
    if use_lite || effort.is_some() {
        let mut reasoning = json!({});
        if let Some(effort) = effort {
            reasoning["effort"] = Value::String(effort);
        }
        if use_lite {
            reasoning["context"] = Value::String("all_turns".to_string());
        }
        payload["reasoning"] = reasoning;
    }

    (payload, use_lite)
}
