use anyhow::Result;
use tracing::debug;

use crate::config::ThirdPartyModelConfig;
use crate::llm::audit::LlmAuditContext;
use crate::llm::media::{MediaFile, MediaKind};
use crate::llm::runtime_models::ResolvedExplicitCodexModel;
use crate::llm::tool_runtime::ToolRuntime;

mod codex_identity;
mod payload;
mod sse;
mod tool_loop;
mod transport;

pub(crate) use codex_identity::{effective_reasoning_effort, CodexRequestIdentity};
use payload::{
    build_native_codex_web_search_tool_from_record, build_responses_system_prompt,
    build_responses_user_input, debug_model_label, generate_session_id,
};
use sse::{extract_response_text, response_output_items_slice};
use tool_loop::responses_completion_with_tool_runtime;
use transport::{build_request_details, call_provider_api, CodexTurnState, ResponsesApiResult};

fn validate_audio_duration(config: &ThirdPartyModelConfig, files: &[MediaFile]) -> Result<()> {
    // The Responses limit applies to each recording, not their combined length.
    const MAX_DURATION: std::time::Duration = std::time::Duration::from_secs(20 * 60);
    if config.provider == crate::config::ThirdPartyProvider::OpenAICodex
        && config.audio
        && files.iter().any(|file| {
            file.kind == MediaKind::Audio
                && file
                    .audio_duration
                    .is_some_and(|duration| duration > MAX_DURATION)
        })
    {
        return Err(crate::llm::media::AudioInputError::CodexDuration.into());
    }
    Ok(())
}

/// Answer with an OpenAI Responses provider. `tools` runs the shared tool
/// loop over that runtime's budget, letting Codex use its native web search
/// where the profile allows; `None` is a single request without tools.
#[allow(clippy::too_many_arguments)]
pub async fn call_responses_provider(
    system_prompt: &str,
    user_content: &str,
    model_config: &ThirdPartyModelConfig,
    response_title: &str,
    media_files: &[MediaFile],
    tools: Option<&mut ToolRuntime>,
    audit_context: Option<&LlmAuditContext>,
    reasoning_override: Option<&str>,
    explicit_codex: Option<&ResolvedExplicitCodexModel>,
    codex_prompt_style: crate::llm::CodexPromptStyle,
) -> Result<String> {
    validate_audio_duration(model_config, media_files)?;
    let identity = CodexRequestIdentity::resolve_pinned(
        model_config,
        explicit_codex.map(|explicit| &explicit.record),
        reasoning_override,
    )?;
    let model_label = debug_model_label(model_config);
    let image_count = media_files
        .iter()
        .filter(|file| file.kind == MediaKind::Image)
        .count();
    let audio_count = if model_config.audio {
        media_files
            .iter()
            .filter(|file| file.kind == MediaKind::Audio)
            .count()
    } else {
        0
    };
    let input_items = build_responses_user_input(user_content, media_files, model_config.audio);
    let operation = format!("{}:{}", model_config.provider.as_str(), response_title);

    let Some(runtime) = tools else {
        debug!(
            "Responses provider selected: provider={}, model={}, response_title={}, tools=false, image_count={}, audio_count={}",
            model_config.provider.as_str(),
            model_label,
            response_title,
            image_count,
            audio_count
        );
        let instructions =
            build_responses_system_prompt(system_prompt, model_config, codex_prompt_style, None);
        let session_id = generate_session_id();
        let mut turn_state = CodexTurnState::default();
        let details = build_request_details(
            model_config,
            &instructions,
            input_items,
            None,
            &session_id,
            identity.as_ref(),
        )?;
        let ResponsesApiResult {
            response,
            metadata: _,
        } = call_provider_api(&details, audit_context, &operation, &mut turn_state).await?;
        return Ok(extract_response_text(response_output_items_slice(
            &response,
        )));
    };

    let native_codex_web_search_tool = if runtime.allows_native_web_search() {
        identity
            .as_ref()
            .and_then(|identity| identity.record.as_ref())
            .and_then(|record| build_native_codex_web_search_tool_from_record(model_config, record))
    } else {
        None
    };
    if native_codex_web_search_tool.is_some() {
        // Decided before the guidance is rendered, so the prompt describes
        // web_search while the function-call variant stays undeclared.
        runtime.use_native_web_search();
    }
    let runtime_guidance = runtime.tool_limit_guidance();
    let instructions = build_responses_system_prompt(
        system_prompt,
        model_config,
        codex_prompt_style,
        Some(&runtime_guidance),
    );
    debug!(
        "Responses provider selected: provider={}, model={}, response_title={}, tools=true, native_codex_web_search={}, image_count={}, audio_count={}",
        model_config.provider.as_str(),
        model_label,
        response_title,
        native_codex_web_search_tool.is_some(),
        image_count,
        audio_count
    );
    responses_completion_with_tool_runtime(
        &instructions,
        input_items,
        model_config,
        runtime,
        native_codex_web_search_tool,
        audit_context,
        &operation,
        identity,
    )
    .await
}

#[cfg(test)]
mod tests;
