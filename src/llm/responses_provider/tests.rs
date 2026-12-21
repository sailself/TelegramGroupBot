//! Unit tests for the Responses provider split (payload, sse, transport,
//! codex_identity, tool_loop).

use super::*;
use crate::config::{ThirdPartyProvider, CONFIG};
use crate::llm::media::{MediaFile, MediaKind};
use crate::llm::runtime_models::CodexSelectedModelRecord;
use crate::llm::transport::body::read_body_limited_or_partial;
use crate::llm::transport::{BodyRead, ProviderError};
use base64::{engine::general_purpose, Engine as _};
use payload::{
    build_responses_payload, build_responses_user_input,
    build_responses_user_input_with_audio_limit, summarize_responses_payload,
    AUDIO_PROCESSING_ERROR_PLACEHOLDER, AUDIO_TOO_LARGE_PLACEHOLDER,
    UNSUPPORTED_AUDIO_FORMAT_PLACEHOLDER,
};
use serde_json::{json, Value};
use sse::{
    extract_response_output_items, interrupted_body_is_complete_sse, parse_sse_responses_body,
    SseParseError,
};
use std::sync::atomic::Ordering;
use tool_loop::extract_response_tool_calls;
use transport::{
    add_codex_responses_lite_header, call_provider_api_with_auth_hooks, capture_response_metadata,
    merge_request_headers_for_attempt, responses_base_url, responses_request_timeout_secs,
    summarize_error_body, ResponsesRequestDetails, CODEX_RESPONSES_LITE_HEADER,
    CODEX_TURN_STATE_HEADER, MODELS_ETAG_HEADER, REQUEST_ID_HEADER, RESPONSES_MAX_BODY_BYTES,
};

fn read_http_request_headers(stream: &mut std::net::TcpStream) -> String {
    use std::io::Read;

    let mut request = Vec::new();
    let mut chunk = [0u8; 1024];
    while !request.windows(4).any(|window| window == b"\r\n\r\n") {
        let bytes_read = stream.read(&mut chunk).expect("read HTTP request");
        if bytes_read == 0 {
            break;
        }
        request.extend_from_slice(&chunk[..bytes_read]);
    }
    String::from_utf8_lossy(&request).into_owned()
}

fn model_config(provider: ThirdPartyProvider, model: &str) -> ThirdPartyModelConfig {
    ThirdPartyModelConfig {
        id: format!("{}:{}", provider.as_str(), model),
        provider,
        name: model.to_string(),
        model: model.to_string(),
        image: false,
        video: false,
        audio: false,
        tools: true,
    }
}

/// Identity for the fixture account, binding `record` (if any) to it.
fn test_identity(
    config: &ThirdPartyModelConfig,
    record: Option<&CodexSelectedModelRecord>,
    reasoning_override: Option<&str>,
) -> CodexRequestIdentity {
    let record = record.cloned().map(|mut record| {
        record.account_id = Some("acct-1".to_string());
        record
    });
    CodexRequestIdentity::resolve_with(config, None, record.as_ref(), "acct-1", reasoning_override)
        .expect("the test identity resolves")
}

fn codex_record(
    slug: &str,
    supported: &[&str],
    selected: Option<&str>,
    use_responses_lite: bool,
) -> CodexSelectedModelRecord {
    CodexSelectedModelRecord {
        metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
        account_id: None,
        slug: slug.to_string(),
        display_name: slug.to_string(),
        description: None,
        input_modalities: vec!["text".to_string()],
        priority: 0,
        etag: None,
        default_reasoning_level: None,
        multi_agent_reasoning_effort: None,
        supported_reasoning_levels: supported
            .iter()
            .map(
                |effort| crate::llm::openai_codex::CodexReasoningEffortOption {
                    effort: effort.to_string(),
                    description: effort.to_string(),
                },
            )
            .collect(),
        selected_reasoning_level: selected.map(str::to_string),
        web_search_tool_type: Default::default(),
        supports_search_tool: false,
        use_responses_lite,
        fetched_at: chrono::Utc::now(),
    }
}

#[test]
fn responses_lite_payload_uses_developer_input_contract() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-luna");
    let record = codex_record("gpt-5.6-luna", &["medium", "max"], Some("max"), true);
    let tools = vec![json!({
        "type": "function",
        "name": "web_search",
        "parameters": {"type": "object"}
    })];

    let (payload, use_lite) = build_responses_payload(
        &config,
        "System instructions",
        vec![json!({"type": "message", "role": "user", "content": []})],
        Some(tools.clone()),
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    assert!(use_lite);
    assert!(payload.get("instructions").is_none());
    assert!(payload.get("tools").is_none());
    assert_eq!(payload["parallel_tool_calls"], false);
    assert_eq!(payload["reasoning"]["effort"], "max");
    assert_eq!(payload["reasoning"]["context"], "all_turns");
    assert_eq!(payload["input"][0]["type"], "additional_tools");
    assert_eq!(payload["input"][0]["tools"], Value::Array(tools));
    assert_eq!(payload["input"][1]["role"], "developer");
    assert_eq!(payload["input"][2]["role"], "user");
}

#[test]
fn responses_payloads_apply_supported_internal_reasoning_override() {
    for use_lite in [false, true] {
        let config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-luna");
        let record = codex_record(
            "gpt-5.6-luna",
            &["low", "medium", "max"],
            Some("max"),
            use_lite,
        );

        let (payload, actual_use_lite) = build_responses_payload(
            &config,
            "System instructions",
            vec![json!({"type": "message", "role": "user", "content": []})],
            None,
            "session-internal",
            Some(&test_identity(&config, Some(&record), Some("low"))),
            false,
        );

        assert_eq!(actual_use_lite, use_lite);
        assert_eq!(payload["reasoning"]["effort"], "low");
    }
}

#[test]
fn explicit_codex_metadata_controls_responses_lite() {
    let selected_luna_config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-luna");
    let selected_luna_record = codex_record("gpt-5.6-luna", &[], None, false);
    let mut explicit_terra_config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-terra");
    explicit_terra_config.id = "openai-codex:gpt-5.6-terra".to_string();
    let explicit_terra_record = codex_record("gpt-5.6-terra", &[], None, true);

    let (_, selected_actual_use_lite) = build_responses_payload(
        &selected_luna_config,
        "",
        vec![],
        None,
        "session-selected",
        Some(&test_identity(
            &selected_luna_config,
            Some(&selected_luna_record),
            None,
        )),
        true,
    );
    let (_, explicit_actual_use_lite) = build_responses_payload(
        &explicit_terra_config,
        "",
        vec![],
        None,
        "session-explicit",
        Some(&test_identity(
            &explicit_terra_config,
            Some(&explicit_terra_record),
            None,
        )),
        true,
    );

    assert!(!selected_actual_use_lite);
    assert!(explicit_actual_use_lite);
}

#[test]
fn request_identity_rejects_fresh_account_mismatch_from_validated_metadata() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-terra");
    let mut record = codex_record("gpt-5.6-terra", &[], None, true);
    record.account_id = Some("acct-1".to_string());

    assert!(
        CodexRequestIdentity::resolve_with(&config, None, Some(&record), "acct-2", None).is_err()
    );
    assert!(
        CodexRequestIdentity::resolve_with(&config, None, Some(&record), "  ", None).is_err(),
        "an empty account id never resolves"
    );
    assert_eq!(
        CodexRequestIdentity::resolve_pinned(
            &model_config(ThirdPartyProvider::OpenAI, "gpt-5.4"),
            None,
            None
        )
        .expect("public OpenAI should not require Codex metadata"),
        None
    );
}

#[test]
fn an_explicit_quick_identity_is_resolved_once_and_reused_by_every_iteration() {
    let mut config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-terra");
    config.id = "openai-codex:gpt-5.6-terra".to_string();
    let mut record = codex_record("gpt-5.6-terra", &["medium"], None, true);
    record.account_id = Some("acct-1".to_string());
    record.default_reasoning_level = Some("medium".to_string());

    let identity =
        CodexRequestIdentity::resolve_with(&config, Some(&record), None, "acct-1", Some("low"))
            .expect("the explicit record resolves for its account");
    assert_eq!(identity.account_id, "acct-1");
    assert_eq!(
        identity.reasoning_effort.as_deref(),
        Some("medium"),
        "an unsupported override falls back to the catalog level"
    );
    assert!(identity.use_responses_lite);

    for session_id in ["iteration-1", "iteration-2"] {
        let details = build_request_details(
            &config,
            "instructions",
            vec![json!({"type": "message", "role": "user", "content": []})],
            Some(vec![json!({"type": "function", "name": "web_search"})]),
            session_id,
            Some(&identity),
        )
        .expect("details build from the identity alone");

        assert_eq!(details.codex_account_id.as_deref(), Some("acct-1"));
        assert_eq!(details.payload["model"], "gpt-5.6-terra");
        assert_eq!(details.payload["reasoning"]["effort"], "medium");
        assert!(details
            .headers
            .iter()
            .any(|(name, value)| { name == CODEX_RESPONSES_LITE_HEADER && value == "true" }));
    }

    assert!(
        CodexRequestIdentity::resolve_with(&config, Some(&record), None, "acct-2", Some("low"))
            .is_err(),
        "another account cannot use the record"
    );
    let mut other_model = config.clone();
    other_model.model = "gpt-5.6-luna".to_string();
    assert!(
        CodexRequestIdentity::resolve_with(&other_model, Some(&record), None, "acct-1", None)
            .is_err(),
        "the record must name the requested model"
    );
    assert!(
        build_request_details(&config, "", vec![], None, "no-identity", None).is_err(),
        "Codex requests need an identity"
    );
}

#[test]
fn an_empty_quick_override_uses_the_catalog_level() {
    let mut config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-terra");
    config.id = "openai-codex:gpt-5.6-terra".to_string();
    let mut record = codex_record("gpt-5.6-terra", &["medium"], None, true);
    record.account_id = Some("acct-1".to_string());
    record.default_reasoning_level = Some("medium".to_string());
    let identity =
        CodexRequestIdentity::resolve_with(&config, Some(&record), None, "acct-1", Some("  "))
            .expect("the catalog default resolves");

    let details =
        build_request_details(&config, "", vec![], None, "empty-override", Some(&identity))
            .expect("details build");

    assert_eq!(details.payload["reasoning"]["effort"], "medium");
}

#[test]
fn synthesized_and_configured_foreign_codex_requests_use_current_account_without_catalog_metadata()
{
    let mut synthesized_agent_step = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.4-mini");
    synthesized_agent_step.tools = false;
    let configured_q_model = model_config(ThirdPartyProvider::OpenAICodex, "configured-q-model");

    for config in [&synthesized_agent_step, &configured_q_model] {
        let identity =
            CodexRequestIdentity::resolve_with(config, None, None, "acct-1", Some("low"))
                .expect("foreign Codex requests use the active account");
        assert_eq!(identity.account_id, "acct-1");
        assert!(identity.record.is_none());
        assert!(!identity.use_responses_lite);

        let (payload, use_lite) = build_responses_payload(
            config,
            "",
            vec![],
            None,
            "foreign-session",
            Some(&identity),
            true,
        );
        assert_eq!(payload["model"], config.model);
        assert_eq!(payload["reasoning"]["effort"], "low");
        assert!(!use_lite);
    }
}

#[test]
fn responses_lite_empty_tools_and_instructions_keep_one_empty_prefix() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "lite-model");
    let record = codex_record("lite-model", &[], None, true);

    let (payload, use_lite) = build_responses_payload(
        &config,
        "",
        vec![json!({"type": "message", "role": "user", "content": []})],
        Some(Vec::new()),
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    let input = payload["input"].as_array().expect("input array");
    assert!(use_lite);
    assert_eq!(
        input
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("additional_tools"))
            .count(),
        1
    );
    assert_eq!(input[0]["tools"], json!([]));
    assert!(!input.iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("message")
            && item.get("role").and_then(Value::as_str) == Some("developer")
    }));
}

#[test]
fn responses_lite_requires_codex_provider_and_matching_slug() {
    let mut record = codex_record("selected-model", &[], None, true);
    record.account_id = Some("acct-1".to_string());
    let mismatched = model_config(ThirdPartyProvider::OpenAICodex, "other-model");
    let public = model_config(ThirdPartyProvider::OpenAI, "selected-model");

    assert!(
        CodexRequestIdentity::resolve_with(&mismatched, None, Some(&record), "acct-1", None)
            .is_err(),
        "a record for another slug cannot shape this request"
    );
    assert_eq!(
        CodexRequestIdentity::resolve_pinned(&public, None, None).expect("non-Codex resolves"),
        None,
        "non-Codex providers carry no Codex identity"
    );
    let (_, use_lite) = build_responses_payload(&public, "", vec![], None, "s", None, false);
    assert!(!use_lite);
}

#[test]
fn responses_lite_rebuild_from_iteration_history_does_not_accumulate_prefixes() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "lite-model");
    let record = codex_record("lite-model", &[], None, true);
    let mut history = vec![json!({"type": "message", "role": "user", "content": []})];

    let (first, _) = build_responses_payload(
        &config,
        "instructions",
        history.clone(),
        Some(Vec::new()),
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );
    history.push(json!({
        "type": "function_call_output",
        "call_id": "call-1",
        "output": "result"
    }));
    let (second, _) = build_responses_payload(
        &config,
        "instructions",
        history,
        Some(Vec::new()),
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    for payload in [&first, &second] {
        assert_eq!(
            payload["input"]
                .as_array()
                .expect("input array")
                .iter()
                .filter(|item| item.get("type").and_then(Value::as_str) == Some("additional_tools"))
                .count(),
            1
        );
    }
}

#[test]
fn responses_lite_removes_detail_from_initial_input_images() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "lite-model");
    let record = codex_record("lite-model", &[], None, true);
    let input = build_responses_user_input(
        "describe",
        &[MediaFile::new(
            vec![1, 2, 3],
            "image/png".to_string(),
            MediaKind::Image,
            None,
        )],
        false,
    );

    let (payload, use_lite) = build_responses_payload(
        &config,
        "instructions",
        input,
        None,
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    assert!(use_lite);
    assert_eq!(payload["input"][2]["content"][1]["type"], "input_image");
    assert!(payload["input"][2]["content"][1].get("detail").is_none());
}

#[test]
fn responses_lite_removes_detail_from_nested_input_images() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "lite-model");
    let record = codex_record("lite-model", &[], None, true);
    let input = vec![json!({
        "type": "function_call_output",
        "call_id": "call-1",
        "output": {
            "structured": [{
                "type": "input_image",
                "detail": "high",
                "image_url": "data:image/png;base64,AA=="
            }]
        }
    })];

    let (payload, _) = build_responses_payload(
        &config,
        "",
        input,
        None,
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    let image = &payload["input"][1]["output"]["structured"][0];
    assert_eq!(image["type"], "input_image");
    assert!(image.get("detail").is_none());
}

#[test]
fn normal_responses_preserve_input_image_detail() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "normal-model");
    let record = codex_record("normal-model", &[], None, false);
    let input = build_responses_user_input(
        "describe",
        &[MediaFile::new(
            vec![1, 2, 3],
            "image/png".to_string(),
            MediaKind::Image,
            None,
        )],
        false,
    );

    let (payload, use_lite) = build_responses_payload(
        &config,
        "instructions",
        input,
        None,
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    assert!(!use_lite);
    assert_eq!(payload["input"][0]["content"][1]["detail"], "auto");
}

#[test]
fn normal_responses_payload_keeps_top_level_contract() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.5");
    let record = codex_record("gpt-5.5", &["medium"], Some("medium"), false);
    let tools = vec![json!({"type": "web_search"})];

    let (payload, use_lite) = build_responses_payload(
        &config,
        "System instructions",
        vec![json!({"type": "message", "role": "user", "content": []})],
        Some(tools.clone()),
        "session-1",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    assert!(!use_lite);
    assert_eq!(payload["instructions"], "System instructions");
    assert_eq!(payload["tools"], Value::Array(tools));
    assert_eq!(payload["parallel_tool_calls"], true);
    assert!(payload["reasoning"].get("context").is_none());
    assert_eq!(payload["input"][0]["role"], "user");
}

#[test]
fn responses_lite_header_is_added_only_for_lite_requests() {
    let mut lite_headers = Vec::new();
    add_codex_responses_lite_header(&mut lite_headers, true);
    assert_eq!(
        lite_headers,
        vec![(CODEX_RESPONSES_LITE_HEADER.to_string(), "true".to_string())]
    );

    let mut normal_headers = Vec::new();
    add_codex_responses_lite_header(&mut normal_headers, false);
    assert!(normal_headers.is_empty());
}

#[test]
fn responses_lite_header_is_carried_by_every_retry_header_assembly() {
    let mut request_headers = Vec::new();
    add_codex_responses_lite_header(&mut request_headers, true);

    for token in ["token-a", "token-b"] {
        let headers = merge_request_headers_for_attempt(
            vec![("Authorization".to_string(), format!("Bearer {token}"))],
            &request_headers,
        );
        assert!(headers
            .iter()
            .any(|(name, value)| { name == CODEX_RESPONSES_LITE_HEADER && value == "true" }));
    }
}

#[test]
fn responses_lite_summary_reads_redacted_tool_names_from_leading_input_item() {
    let payload = json!({
        "model": "lite-model",
        "input": [{
            "type": "additional_tools",
            "role": "developer",
            "tools": [
                {
                    "type": "function",
                    "name": "web_search",
                    "description": "secret-description",
                    "parameters": {"secret-schema": true}
                },
                {"type": "computer"}
            ]
        }],
        "stream": true
    });

    let summary = summarize_responses_payload(&payload);

    assert!(summary.contains("tools=2, tool_names=[web_search,computer]"));
    assert!(!summary.contains("secret-description"));
    assert!(!summary.contains("secret-schema"));
}

#[test]
fn normal_responses_summary_keeps_top_level_tool_names() {
    let payload = json!({
        "model": "normal-model",
        "input": [],
        "tools": [{"type": "function", "name": "lookup"}],
        "stream": false
    });

    let summary = summarize_responses_payload(&payload);

    assert!(summary.contains("tools=1, tool_names=[lookup]"));
}

#[test]
fn responses_lite_does_not_use_native_hosted_web_search() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.6-luna");
    let mut record = codex_record("gpt-5.6-luna", &["medium"], Some("medium"), true);
    record.supports_search_tool = true;

    assert!(build_native_codex_web_search_tool_from_record(&config, &record).is_none());
}

#[tokio::test]
async fn selected_metadata_guard_leaves_public_openai_requests_unchanged() {
    let config = model_config(ThirdPartyProvider::OpenAI, "public-model");

    crate::llm::runtime_models::ensure_selected_codex_model_metadata_current(&config)
        .await
        .expect("public OpenAI must not require Codex selected-model metadata");
}

#[test]
fn reasoning_without_override_uses_selected_record_level() {
    let record = codex_record("gpt-5.5", &["low", "xhigh"], Some("xhigh"), false);
    assert_eq!(
        effective_reasoning_effort("gpt-5.5", Some(&record), None),
        Some("xhigh".to_string())
    );
    assert_eq!(effective_reasoning_effort("gpt-5.5", None, None), None);
}

#[test]
fn reasoning_without_override_or_selection_uses_the_catalog_default() {
    let mut record = codex_record("gpt-5.5", &["medium"], None, false);
    record.default_reasoning_level = Some("Medium".to_string());
    assert_eq!(
        effective_reasoning_effort("gpt-5.5", Some(&record), None),
        Some("medium".to_string())
    );
}

#[test]
fn reasoning_override_applies_when_supported() {
    let record = codex_record("gpt-5.5", &["low", "medium", "xhigh"], Some("xhigh"), false);
    assert_eq!(
        effective_reasoning_effort("gpt-5.5", Some(&record), Some("Low")),
        Some("low".to_string())
    );
}

#[test]
fn unsupported_reasoning_override_falls_back_to_selected_level() {
    let record = codex_record("gpt-5.5", &["medium", "xhigh"], Some("xhigh"), false);
    assert_eq!(
        effective_reasoning_effort("gpt-5.5", Some(&record), Some("low")),
        Some("xhigh".to_string())
    );
}

#[test]
fn unsupported_reasoning_override_falls_back_to_catalog_default_when_selection_is_empty() {
    let mut record = codex_record("gpt-5.5", &["medium"], None, false);
    record.default_reasoning_level = Some("medium".to_string());

    assert_eq!(
        effective_reasoning_effort("gpt-5.5", Some(&record), Some("low")),
        Some("medium".to_string())
    );
}

#[test]
fn reasoning_translates_persistent_and_ultra_aliases_for_wire() {
    let mut astra = codex_record(
        "gpt-6.3-astra",
        &[
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
            "ultra",
            "persistent",
        ],
        Some("persistent"),
        true,
    );
    astra.multi_agent_reasoning_effort = Some("xhigh".to_string());
    assert_eq!(
        effective_reasoning_effort("gpt-6.3-astra", Some(&astra), None),
        Some("disabled".to_string())
    );
    assert_eq!(
        effective_reasoning_effort("gpt-6.3-astra", Some(&astra), Some("ultra")),
        Some("xhigh".to_string())
    );

    astra.multi_agent_reasoning_effort = None;
    assert_eq!(
        effective_reasoning_effort("gpt-6.3-astra", Some(&astra), Some("ultra")),
        Some("max".to_string())
    );

    let no_max = codex_record(
        "gpt-6.3-astra",
        &["low", "high", "ultra"],
        Some("ultra"),
        true,
    );
    assert_eq!(
        effective_reasoning_effort("gpt-6.3-astra", Some(&no_max), None),
        Some("high".to_string())
    );

    let empty = codex_record("gpt-6.3-astra", &[], Some("ultra"), true);
    assert_eq!(
        effective_reasoning_effort("gpt-6.3-astra", Some(&empty), None),
        Some("medium".to_string())
    );
}

#[test]
fn reasoning_override_passes_through_for_foreign_slugs() {
    let record = codex_record("gpt-5.5", &["medium"], Some("medium"), false);
    assert_eq!(
        effective_reasoning_effort("gpt-5.4-mini", Some(&record), Some("low")),
        Some("low".to_string())
    );
    assert_eq!(
        effective_reasoning_effort("gpt-5.4-mini", Some(&record), Some("  ")),
        None
    );
}

#[test]
fn extract_response_text_reads_output_text_blocks() {
    let output = vec![json!({
        "type": "message",
        "role": "assistant",
        "content": [
            { "type": "output_text", "text": "hello" },
            { "type": "output_text", "text": "world" }
        ]
    })];

    assert_eq!(extract_response_text(&output), "hello\nworld");
}

#[test]
fn extract_response_tool_calls_reads_function_calls() {
    let output = vec![json!({
        "type": "function_call",
        "call_id": "call_123",
        "name": "web_search",
        "arguments": "{\"query\":\"rust\"}"
    })];

    let calls = extract_response_tool_calls(&output);

    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].call_id, "call_123");
    assert_eq!(calls[0].name, "web_search");
}

#[test]
fn responses_base_url_appends_suffix_once() {
    assert_eq!(
        responses_base_url("https://api.openai.com/v1"),
        "https://api.openai.com/v1/responses"
    );
    assert_eq!(
        responses_base_url("https://chatgpt.com/backend-api/codex/responses"),
        "https://chatgpt.com/backend-api/codex/responses"
    );
}

#[test]
fn codex_freeform_system_prompt_appends_compact_style_guidance_once() {
    let instructions = build_responses_system_prompt(
        "Base prompt",
        &model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.4"),
        crate::llm::CodexPromptStyle::FreeformAnswer,
        Some("Tool guidance"),
    );

    assert_eq!(
        instructions.matches("Keep the answer substantive").count(),
        1
    );
    assert_eq!(instructions.matches("Tool guidance").count(), 1);
}

#[test]
fn codex_task_specific_system_prompt_skips_style_guidance() {
    let instructions = build_responses_system_prompt(
        "Base prompt",
        &model_config(ThirdPartyProvider::OpenAICodex, "gpt-5.4"),
        crate::llm::CodexPromptStyle::TaskSpecific,
        Some("Tool guidance"),
    );

    assert_eq!(instructions, "Base prompt\n\nTool guidance");
}

#[test]
fn public_openai_system_prompt_skips_codex_style_guidance() {
    let instructions = build_responses_system_prompt(
        "Base prompt",
        &model_config(ThirdPartyProvider::OpenAI, "gpt-5.4"),
        crate::llm::CodexPromptStyle::FreeformAnswer,
        None,
    );

    assert_eq!(instructions, "Base prompt");
}

#[test]
fn responses_request_timeout_uses_provider_config() {
    assert_eq!(
        responses_request_timeout_secs(ThirdPartyProvider::OpenAI),
        CONFIG.openai.request_timeout_secs
    );
    assert_eq!(
        responses_request_timeout_secs(ThirdPartyProvider::OpenAICodex),
        CONFIG.codex.request_timeout_secs
    );
}

#[test]
fn parse_sse_responses_body_collects_output_items() {
    let body = r#"event: response.created
data: {"type":"response.created","response":{"id":"resp1"}}

event: response.output_item.done
data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}}

event: response.output_item.done
data: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_1","name":"web_search","arguments":"{}"}}

event: response.completed
data: {"type":"response.completed","response":{"id":"resp1","output":[],"usage":{"input_tokens":12,"output_tokens":8}}}
"#;

    let parsed = parse_sse_responses_body(body).expect("SSE body should parse");
    let output = parsed
        .get("output")
        .and_then(|value| value.as_array())
        .expect("output array");

    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["type"], "message");
    assert_eq!(output[1]["type"], "function_call");
    assert_eq!(
        parsed.get("id").and_then(|value| value.as_str()),
        Some("resp1")
    );
    assert_eq!(
        parsed
            .pointer("/usage/input_tokens")
            .and_then(|value| value.as_i64()),
        Some(12)
    );
}

#[test]
fn parse_sse_responses_body_rejects_clean_eof_without_completion() {
    let body = r#"event: response.output_item.done
data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"partial"}]}}

"#;

    let err = parse_sse_responses_body(body).expect_err("completion is mandatory");
    assert!(matches!(err, SseParseError::MissingCompletion));
}

#[test]
fn parse_sse_responses_body_reports_incomplete_terminal_event() {
    let body = r#"event: response.incomplete
data: {"type":"response.incomplete","response":{"id":"resp1","incomplete_details":{"reason":"max_output_tokens"}}}

"#;

    let err = parse_sse_responses_body(body).expect_err("incomplete is not success");
    assert!(matches!(
        err,
        SseParseError::Incomplete(detail) if detail == "max_output_tokens"
    ));
}

#[test]
fn incomplete_sse_does_not_retain_remote_error_message() {
    let body = r#"event: response.incomplete
data: {"type":"response.incomplete","response":{"id":"resp1","error":{"message":"secret APIKEY123"}}}

"#;

    let err = parse_sse_responses_body(body).expect_err("incomplete is not success");
    assert!(matches!(
        err,
        SseParseError::Incomplete(detail) if detail == "other"
    ));
}

#[test]
fn parse_sse_responses_body_reports_failed_terminal_event() {
    let body = r#"event: response.failed
data: {"type":"response.failed","response":{"id":"resp1","error":{"message":"backend rejected request"}}}

"#;

    let err = parse_sse_responses_body(body).expect_err("failed is not success");
    assert!(matches!(
        err,
        SseParseError::Failed(detail) if detail == "response_failed(message_present=true)"
    ));
}

#[test]
fn audio_sse_errors_keep_only_recognized_codes() {
    for (event, expected) in [
        (
            json!({"type":"error","code":"audio_too_large","message":"private"}),
            "audio_too_large",
        ),
        (
            json!({"type":"response.failed","response":{"error":{"code":"audio_too_long","message":"private"}}}),
            "audio_too_long",
        ),
        (
            json!({"type":"error","error":{"code":"private","message":"private"}}),
            "message_present=true",
        ),
    ] {
        let error = parse_sse_responses_body(&format!("data: {event}\n\n"))
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected));
        assert!(!error.contains("private"));
    }
}

#[test]
fn provider_error_summary_does_not_retain_remote_message_or_body() {
    let secret = "user prompt and bearer token";
    let json_body = format!(
        r#"{{"error":{{"code":"rate_limit","type":"request_error","message":"{secret}"}}}}"#
    );
    let json_summary = summarize_error_body(&json_body);
    let text_summary = summarize_error_body(secret);

    assert_eq!(
        json_summary,
        format!(
            "json_error(code_present=true, type_present=true, bytes={})",
            json_body.len()
        )
    );
    assert_eq!(
        text_summary,
        format!("non_json_error(bytes={})", secret.len())
    );
    assert!(!json_summary.contains(secret));
    assert!(!text_summary.contains(secret));
}

#[test]
fn response_metadata_captures_observability_headers_without_turn_state() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(REQUEST_ID_HEADER, "req-123".parse().unwrap());
    headers.insert(MODELS_ETAG_HEADER, "models-v2".parse().unwrap());
    headers.insert(CODEX_TURN_STATE_HEADER, "sticky-secret".parse().unwrap());
    headers.insert("x-codex-primary-used-percent", "41.5".parse().unwrap());

    let metadata = capture_response_metadata(&headers, Some("acct-1"));

    assert_eq!(metadata.request_id.as_deref(), Some("req-123"));
    assert_eq!(metadata.models_etag.as_deref(), Some("models-v2"));
    assert_eq!(metadata.codex_account_id.as_deref(), Some("acct-1"));
    assert_eq!(
        metadata
            .rate_limit_headers
            .get("x-codex-primary-used-percent")
            .map(String::as_str),
        Some("41.5")
    );
    assert!(!metadata
        .rate_limit_headers
        .contains_key(CODEX_TURN_STATE_HEADER));
}

#[test]
fn codex_turn_state_is_first_value_wins_and_fresh_state_is_empty() {
    let mut first_headers = reqwest::header::HeaderMap::new();
    first_headers.insert(CODEX_TURN_STATE_HEADER, "sticky-1".parse().unwrap());
    let mut later_headers = reqwest::header::HeaderMap::new();
    later_headers.insert(CODEX_TURN_STATE_HEADER, "sticky-2".parse().unwrap());

    let mut turn_state = CodexTurnState::default();
    turn_state.capture(&first_headers);
    turn_state.capture(&later_headers);
    let mut replay_headers = Vec::new();
    turn_state.apply(&mut replay_headers);
    assert_eq!(
        replay_headers,
        vec![(CODEX_TURN_STATE_HEADER.to_string(), "sticky-1".to_string())]
    );

    let mut next_turn_headers = Vec::new();
    CodexTurnState::default().apply(&mut next_turn_headers);
    assert!(next_turn_headers.is_empty());
}

#[tokio::test]
async fn read_response_body_bytes_errors_on_truncated_chunked_stream() {
    use std::io::{Read, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 2048];
        let _ = stream.read(&mut buf);
        // A valid first chunk, then the socket is dropped without the terminating
        // `0\r\n\r\n` chunk — the exact "truncated mid-stream" shape from production.
        let partial = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n";
        let _ = stream.write_all(partial.as_bytes());
        let _ = stream.flush();
    });

    let client = reqwest::Client::builder().build().unwrap();
    let response = client
        .get(format!("http://{addr}/"))
        .send()
        .await
        .expect("request headers should arrive");
    let read = read_body_limited_or_partial(response, "Test", RESPONSES_MAX_BODY_BYTES)
        .await
        .expect("only the size limit is a hard error");
    let BodyRead::Interrupted { partial, error } = read else {
        panic!("a truncated chunked body must surface as interrupted so the loop can retry");
    };
    assert_eq!(partial, b"hello");
    assert!(error.is_retryable());
    assert!(!interrupted_body_is_complete_sse(&partial));
    handle.join().unwrap();
}

#[tokio::test]
async fn read_response_body_bytes_reads_complete_chunked_stream() {
    use std::io::{Read, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 2048];
        let _ = stream.read(&mut buf);
        let full = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n";
        let _ = stream.write_all(full.as_bytes());
        let _ = stream.flush();
    });

    let client = reqwest::Client::builder().build().unwrap();
    let response = client
        .get(format!("http://{addr}/"))
        .send()
        .await
        .expect("request headers should arrive");
    let read = read_body_limited_or_partial(response, "Test", RESPONSES_MAX_BODY_BYTES)
        .await
        .expect("a complete chunked body should read cleanly");
    let BodyRead::Complete(body) = read else {
        panic!("a complete chunked body must not be reported as interrupted");
    };
    assert_eq!(String::from_utf8(body).unwrap(), "hello");
    handle.join().unwrap();
}

#[tokio::test]
async fn read_response_body_accepts_completed_sse_before_truncated_chunk_terminator() {
    use std::io::{Read, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 2048];
        let _ = stream.read(&mut buf);
        let body = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-complete\",\"output\":[]}}\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:X}\r\n{}\r\n",
            body.len(),
            body
        );
        stream.write_all(response.as_bytes()).unwrap();
        stream.flush().unwrap();
    });

    let response = reqwest::Client::new()
        .get(format!("http://{addr}/"))
        .send()
        .await
        .expect("request headers should arrive");
    let read = read_body_limited_or_partial(response, "Test", RESPONSES_MAX_BODY_BYTES)
        .await
        .expect("only the size limit is a hard error");
    let BodyRead::Interrupted { partial, .. } = read else {
        panic!("the missing chunk terminator must be reported as an interruption");
    };
    assert!(
        interrupted_body_is_complete_sse(&partial),
        "a semantically complete SSE body must be accepted instead of retried"
    );
    let parsed = parse_sse_responses_body(std::str::from_utf8(&partial).unwrap())
        .expect("the buffered SSE body should be complete");
    assert_eq!(parsed["id"], "resp-complete");
    handle.join().unwrap();
}

#[tokio::test]
async fn read_response_body_bytes_rejects_body_above_limit() {
    use std::io::{Read, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 2048];
        let _ = stream.read(&mut buf);
        let response =
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\n\r\nhello";
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    });

    let response = reqwest::Client::new()
        .get(format!("http://{addr}/"))
        .send()
        .await
        .expect("request headers should arrive");
    let err = read_body_limited_or_partial(response, "Test", 4)
        .await
        .expect_err("the configured body limit must be enforced");

    assert!(matches!(err, ProviderError::BodyTooLarge { limit: 4, .. }));
    handle.join().unwrap();
}

#[tokio::test]
async fn call_provider_api_refreshes_headers_after_unauthorized() {
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_http_request_headers(&mut stream).to_ascii_lowercase();
            assert!(request.contains("authorization: bearer token-a"));
            assert!(!request.contains(CODEX_TURN_STATE_HEADER));
            let response = "HTTP/1.1 401 Unauthorized\r\nx-codex-turn-state: sticky-1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
        {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_http_request_headers(&mut stream).to_ascii_lowercase();
            assert!(request.contains("authorization: bearer token-b"));
            assert!(request.contains("x-codex-turn-state: sticky-1"));
            let body = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-auth\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"authenticated\"}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nx-request-id: req-auth\r\nx-models-etag: models-v2\r\nx-codex-primary-used-percent: 12.5\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    let details = ResponsesRequestDetails {
        provider: ThirdPartyProvider::OpenAICodex,
        display_name: "OpenAI Codex",
        url: format!("http://{addr}/responses"),
        headers: Vec::new(),
        session_id: "test-session".to_string(),
        codex_account_id: None,
        payload: json!({ "model": "gpt-5.5", "stream": true }),
        streaming_sse: true,
        request_timeout_secs: 30,
    };
    let tokens = Arc::new(Mutex::new(std::collections::VecDeque::from([
        "token-a", "token-b",
    ])));
    let resolve_tokens = Arc::clone(&tokens);
    let refresh_calls = Arc::new(AtomicUsize::new(0));
    let refresh_counter = Arc::clone(&refresh_calls);
    let mut turn_state = CodexTurnState::default();

    let result = call_provider_api_with_auth_hooks(
        &details,
        None,
        "test:auth-refresh",
        &mut turn_state,
        move || {
            let token = resolve_tokens
                .lock()
                .unwrap()
                .pop_front()
                .expect("one token per attempt");
            std::future::ready(Ok(vec![(
                "Authorization".to_string(),
                format!("Bearer {token}"),
            )]))
        },
        move || {
            refresh_counter.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok(()))
        },
    )
    .await
    .expect("the second attempt should use refreshed headers");

    assert_eq!(refresh_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        extract_response_text(&extract_response_output_items(&result.response)),
        "authenticated"
    );
    assert_eq!(result.metadata.request_id.as_deref(), Some("req-auth"));
    assert_eq!(result.metadata.models_etag.as_deref(), Some("models-v2"));
    assert_eq!(
        result
            .metadata
            .rate_limit_headers
            .get("x-codex-primary-used-percent")
            .map(String::as_str),
        Some("12.5")
    );
    handle.join().unwrap();
}

#[tokio::test]
async fn call_provider_api_retries_clean_eof_and_replays_turn_state() {
    use std::io::Write;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_http_request_headers(&mut stream).to_ascii_lowercase();
            assert!(!request.contains(CODEX_TURN_STATE_HEADER));
            let body = "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"partial\"}]}}\n\n";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nx-codex-turn-state: sticky-eof\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
        {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_http_request_headers(&mut stream).to_ascii_lowercase();
            assert!(request.contains("x-codex-turn-state: sticky-eof"));
            let body = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-retry\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"complete\"}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    let details = ResponsesRequestDetails {
        provider: ThirdPartyProvider::OpenAICodex,
        display_name: "OpenAI Codex",
        url: format!("http://{addr}/responses"),
        headers: Vec::new(),
        session_id: "test-session".to_string(),
        codex_account_id: None,
        payload: json!({ "model": "gpt-5.5", "stream": true }),
        streaming_sse: true,
        request_timeout_secs: 30,
    };
    let mut turn_state = CodexTurnState::default();
    let result = call_provider_api_with_auth_hooks(
        &details,
        None,
        "test:semantic-retry",
        &mut turn_state,
        || {
            std::future::ready(Ok(vec![(
                "Authorization".to_string(),
                "Bearer test-token".to_string(),
            )]))
        },
        || std::future::ready(Ok(())),
    )
    .await
    .expect("a clean EOF without response.completed should retry");

    assert_eq!(
        extract_response_text(&extract_response_output_items(&result.response)),
        "complete"
    );
    handle.join().unwrap();
}

#[tokio::test]
async fn call_provider_api_retries_after_truncated_stream() {
    use std::io::{Read, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        // Attempt 1: a truncated chunked SSE stream (connection drops mid-stream).
        {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let partial = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n";
            let _ = stream.write_all(partial.as_bytes());
            let _ = stream.flush();
        }
        // Attempt 2: a complete SSE response the parser can consume.
        {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let body = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp1\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"recovered\"}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });

    let details = ResponsesRequestDetails {
        provider: ThirdPartyProvider::OpenAI,
        display_name: "OpenAI",
        url: format!("http://{addr}/responses"),
        headers: Vec::new(),
        session_id: "test-session".to_string(),
        codex_account_id: None,
        payload: json!({ "model": "gpt-5.5", "stream": true }),
        streaming_sse: true,
        request_timeout_secs: 30,
    };

    let mut turn_state = CodexTurnState::default();
    let result = call_provider_api(&details, None, "test:qa", &mut turn_state)
        .await
        .expect("the loop should recover from a single truncated stream by retrying");
    let output = extract_response_output_items(&result.response);
    assert_eq!(extract_response_text(&output), "recovered");
    handle.join().unwrap();
}

#[test]
fn pinned_model_metadata_drives_payload_after_catalog_replacement() {
    use crate::llm::resolved_model::{ModelCatalogSnapshot, ResolvedTextModel};
    let mut config = model_config(ThirdPartyProvider::OpenAICodex, "pinned-model");
    config.id = crate::llm::runtime_models::OPENAI_CODEX_SELECTED_MODEL_ID.into();
    let record = codex_record("pinned-model", &["low", "high"], Some("low"), true);
    let mut snapshot = ModelCatalogSnapshot {
        models: vec![config.clone()],
        ready_providers: vec![ThirdPartyProvider::OpenAICodex],
        codex_record: Some(record),
        codex_quota_until: None,
    };
    let pinned = ResolvedTextModel::from_snapshot(&config.id, &snapshot, None).unwrap();
    snapshot.models[0].model = "replacement".into();
    snapshot.codex_record = None;
    let record = &pinned.explicit_codex().unwrap().record;
    let identity = test_identity(pinned.config().unwrap(), Some(record), Some("high"));
    let (payload, lite) = build_responses_payload(
        pinned.config().unwrap(),
        "instructions",
        vec![],
        None,
        "session",
        Some(&identity),
        true,
    );
    assert_eq!(payload["model"], "pinned-model");
    assert_eq!(payload["reasoning"]["effort"], "high");
    assert!(lite);
}

#[tokio::test]
async fn codex_usage_limit_sets_the_quota_hold_and_is_not_retried() {
    use crate::llm::codex_quota::{self, CodexUsageLimitError};
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
    use crate::utils::timing::now_unix_seconds;

    // One expected request: a retry would be answered with a 500 and lose the
    // typed error asserted below.
    let server = TestServer::new(vec![ExpectedRequest::new(
        "POST",
        "/responses",
        response_with_status(
            429,
            br#"{"error":{"limit_window_minutes":300,"message":"The usage limit has been reached","plan_type":"plus","resets_at":1794726809,"resets_in_seconds":13974,"type":"usage_limit_reached"}}"#.to_vec(),
        ),
    )]);
    let details = ResponsesRequestDetails {
        provider: ThirdPartyProvider::OpenAICodex,
        display_name: "OpenAI Codex",
        url: server.url("/responses").to_string(),
        headers: Vec::new(),
        session_id: "test-session".to_string(),
        codex_account_id: Some("acct-quota".to_string()),
        payload: json!({ "model": "gpt-5.5", "stream": true }),
        streaming_sse: true,
        request_timeout_secs: 30,
    };
    let started = now_unix_seconds();
    let mut turn_state = CodexTurnState::default();

    let err = call_provider_api_with_auth_hooks(
        &details,
        None,
        "test:usage-limit",
        &mut turn_state,
        || std::future::ready(Ok(Vec::new())),
        || std::future::ready(Ok(())),
    )
    .await
    .expect_err("a spent usage window fails the request");

    let limit = err
        .downcast_ref::<CodexUsageLimitError>()
        .copied()
        .unwrap_or_else(|| panic!("expected a usage-limit error, got: {err:#}"));
    assert!(
        (started + 13_974..=started + 13_974 + 120).contains(&limit.until),
        "{limit:?}"
    );
    let hold = codex_quota::stored_hold_for_test().expect("the hold is recorded");
    assert_eq!(hold.until, limit.until);
    assert_eq!(hold.account_id.as_deref(), Some("acct-quota"));
    server.join().expect("exactly one request was served");
}

#[test]
fn codex_duration_limit_is_per_clip_and_allows_unknown_durations() {
    let mut config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-6.3-astra");
    config.audio = true;
    let mut file = MediaFile::new(vec![1], "audio/mp4".into(), MediaKind::Audio, None);
    validate_audio_duration(&config, std::slice::from_ref(&file)).unwrap();
    file.audio_duration = Some(std::time::Duration::from_secs(1200));
    validate_audio_duration(&config, &[file.clone(), file.clone()]).unwrap();
    for seconds in [1201, 1560] {
        file.audio_duration = Some(std::time::Duration::from_secs(seconds));
        let error = validate_audio_duration(&config, std::slice::from_ref(&file)).unwrap_err();
        assert!(error.is::<crate::llm::media::AudioInputError>());
    }
}

#[test]
fn responses_user_input_emits_canonical_input_audio_for_all_supported_formats() {
    let cases = [
        ("audio/x-wav", b"wav-fallback".as_slice(), "audio/wav"),
        ("audio/mp3", b"mp3-fallback".as_slice(), "audio/mpeg"),
        ("audio/x-m4a", b"m4a-fallback".as_slice(), "audio/mp4"),
        ("audio/webm", b"webm-fallback".as_slice(), "audio/webm"),
        (
            "audio/ogg; codecs=opus",
            b"ogg-fallback".as_slice(),
            "audio/ogg",
        ),
        (
            "application/octet-stream",
            b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00".as_slice(),
            "audio/ogg",
        ),
        (
            "application/octet-stream",
            b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00".as_slice(),
            "audio/wav",
        ),
        (
            "audio/m4a",
            b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2".as_slice(),
            "audio/mp4",
        ),
        (
            "audio/webm",
            b"\x1A\x45\xDF\xA3\x93\x42\x82\x84webm\x42\x87\x81\x02".as_slice(),
            "audio/webm",
        ),
    ];

    for (declared_mime, bytes, expected_mime) in cases {
        let input = build_responses_user_input(
            "listen",
            &[MediaFile::new(
                bytes.to_vec(),
                declared_mime.to_string(),
                MediaKind::Audio,
                None,
            )],
            true,
        );
        let content = input[0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2, "case {declared_mime}");
        assert_eq!(content[1]["type"], "input_audio", "case {declared_mime}");
        assert_eq!(
            content[1]["audio_url"],
            format!(
                "data:{expected_mime};base64,{}",
                general_purpose::STANDARD.encode(bytes)
            ),
            "case {declared_mime}"
        );
    }
}

#[test]
fn responses_user_input_rejects_unsupported_empty_and_oversized_audio() {
    // Even if Telegram's fallback guessed audio/mpeg, real FLAC magic bytes must be rejected.
    let flac = MediaFile::new(
        b"fLaC\x00\x00\x00\x22".to_vec(),
        "audio/mpeg".to_string(),
        MediaKind::Audio,
        Some("clip.flac".to_string()),
    );
    let empty = MediaFile::new(Vec::new(), "audio/ogg".to_string(), MediaKind::Audio, None);
    let oversized = MediaFile::new(
        vec![0xFF; 16],
        "audio/mpeg".to_string(),
        MediaKind::Audio,
        None,
    );

    let input =
        build_responses_user_input_with_audio_limit("check", &[flac, empty, oversized], true, 8);
    let content = input[0]["content"].as_array().unwrap();
    assert_eq!(content.len(), 4);
    assert_eq!(content[1]["type"], "input_text");
    assert_eq!(content[1]["text"], UNSUPPORTED_AUDIO_FORMAT_PLACEHOLDER);
    assert_eq!(content[2]["type"], "input_text");
    assert_eq!(content[2]["text"], AUDIO_PROCESSING_ERROR_PLACEHOLDER);
    assert_eq!(content[3]["type"], "input_text");
    assert_eq!(content[3]["text"], AUDIO_TOO_LARGE_PLACEHOLDER);
}

#[test]
fn responses_user_input_skips_audio_when_disallowed_and_preserves_order_when_allowed() {
    let image = MediaFile::new(
        vec![1, 2, 3],
        "image/png".to_string(),
        MediaKind::Image,
        None,
    );
    let audio = MediaFile::new(
        b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
        "audio/ogg".to_string(),
        MediaKind::Audio,
        None,
    );

    let without_audio =
        build_responses_user_input("describe", &[image.clone(), audio.clone()], false);
    let content_without = without_audio[0]["content"].as_array().unwrap();
    assert_eq!(content_without.len(), 2);
    assert_eq!(content_without[1]["type"], "input_image");

    let with_audio = build_responses_user_input("describe", &[image, audio], true);
    let content_with = with_audio[0]["content"].as_array().unwrap();
    assert_eq!(content_with.len(), 3);
    assert_eq!(content_with[0]["type"], "input_text");
    assert_eq!(content_with[1]["type"], "input_image");
    assert_eq!(content_with[2]["type"], "input_audio");
}

#[test]
fn responses_lite_preserves_input_audio_and_summary_counts_it_without_leaking_base64() {
    let config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-6.3-astra");
    let record = codex_record("gpt-6.3-astra", &["medium"], Some("medium"), true);
    let input = build_responses_user_input(
        "listen and look",
        &[
            MediaFile::new(
                vec![1, 2, 3],
                "image/png".to_string(),
                MediaKind::Image,
                None,
            ),
            MediaFile::new(
                b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
                "audio/ogg".to_string(),
                MediaKind::Audio,
                None,
            ),
        ],
        true,
    );

    let (payload, use_lite) = build_responses_payload(
        &config,
        "instructions",
        input,
        None,
        "session-audio",
        Some(&test_identity(&config, Some(&record), None)),
        true,
    );

    assert!(use_lite);
    let user_content = payload["input"][2]["content"].as_array().unwrap();
    assert_eq!(user_content[1]["type"], "input_image");
    assert!(user_content[1].get("detail").is_none());
    assert_eq!(user_content[2]["type"], "input_audio");
    assert!(user_content[2]["audio_url"]
        .as_str()
        .unwrap()
        .starts_with("data:audio/ogg;base64,"));

    let summary = summarize_responses_payload(&payload);
    assert!(summary.contains("input_images=1, input_audios=1"));
    assert!(!summary.contains("data:audio/ogg;base64,"));
}

fn realistic_ogg_opus_voice_note() -> Vec<u8> {
    // Minimal 36-byte RFC 7845 Ogg Opus page header (`OggS` + 24 bytes + `OpusHead`).
    let mut bytes = b"OggS".to_vec();
    bytes.resize(28, 0);
    bytes.extend_from_slice(b"OpusHead");
    bytes
}

#[test]
fn responses_user_input_maps_ogg_opus_voice_notes_to_audio_ogg() {
    let voice_bytes = realistic_ogg_opus_voice_note();
    assert_eq!(
        crate::llm::media::detect_mime_type(&voice_bytes).as_deref(),
        Some("audio/opus")
    );

    let input = build_responses_user_input(
        "transcribe",
        &[MediaFile::new(
            voice_bytes.clone(),
            "audio/ogg".to_string(),
            MediaKind::Audio,
            None,
        )],
        true,
    );
    let content = input[0]["content"].as_array().unwrap();
    assert_eq!(content.len(), 2);
    assert_eq!(content[1]["type"], "input_audio");
    assert_eq!(
        content[1]["audio_url"],
        format!(
            "data:audio/ogg;base64,{}",
            general_purpose::STANDARD.encode(&voice_bytes)
        )
    );
}

#[test]
fn responses_user_input_sanitizes_image_mime_fallback() {
    let octet_image = MediaFile::new(
        vec![1, 2, 3],
        "application/octet-stream".to_string(),
        MediaKind::Image,
        None,
    );
    let parameterized_image = MediaFile::new(
        vec![1, 2, 3],
        "image/webp; charset=binary".to_string(),
        MediaKind::Image,
        None,
    );

    let input = build_responses_user_input("look", &[octet_image, parameterized_image], false);
    let content = input[0]["content"].as_array().unwrap();
    assert_eq!(content.len(), 3);
    assert_eq!(
        content[1]["image_url"],
        format!(
            "data:image/png;base64,{}",
            general_purpose::STANDARD.encode([1, 2, 3])
        )
    );
    assert_eq!(
        content[2]["image_url"],
        format!(
            "data:image/webp;base64,{}",
            general_purpose::STANDARD.encode([1, 2, 3])
        )
    );
}

#[tokio::test]
async fn responses_transport_sends_input_audio_over_the_wire() {
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

    let voice_bytes = realistic_ogg_opus_voice_note();
    let expected_data_url = format!(
        "data:audio/ogg;base64,{}",
        general_purpose::STANDARD.encode(&voice_bytes)
    );
    let sse_body = concat!(
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-audio\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"heard it\"}]}],\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}}\n\n"
    );

    let server = TestServer::new(vec![ExpectedRequest::new(
        "POST",
        "/responses",
        response_with_status(200, sse_body.as_bytes().to_vec()),
    )
    .with_body_fragment(b"\"type\":\"input_audio\"")
    .with_body_fragment(expected_data_url.as_bytes())]);

    let mut config = model_config(ThirdPartyProvider::OpenAICodex, "gpt-6.3-astra");
    config.audio = true;
    let record = codex_record("gpt-6.3-astra", &["medium"], Some("medium"), true);
    let identity = test_identity(&config, Some(&record), None);
    let input_items = build_responses_user_input(
        "transcribe",
        &[MediaFile::new(
            voice_bytes,
            "audio/ogg".to_string(),
            MediaKind::Audio,
            None,
        )],
        config.audio,
    );
    let mut details = transport::build_request_details(
        &config,
        "instructions",
        input_items,
        None,
        "session-audio-wire",
        Some(&identity),
    )
    .expect("request details should build");
    details.url = server.url("/responses").to_string();

    let mut turn_state = CodexTurnState::default();
    let api_result = call_provider_api_with_auth_hooks(
        &details,
        None,
        "test:input-audio-wire",
        &mut turn_state,
        || {
            std::future::ready(Ok(vec![(
                "Authorization".to_string(),
                "Bearer test-token".to_string(),
            )]))
        },
        || std::future::ready(Ok(())),
    )
    .await
    .expect("mock Codex responses request should succeed");

    assert_eq!(
        extract_response_text(response_output_items_slice(&api_result.response)),
        "heard it"
    );
    server.join().expect("one request was served");
}
