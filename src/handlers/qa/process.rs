//! Running a prepared `/q`-family request against the selected model and
//! rendering the answer back to the chat.

use anyhow::Result;
use serde_json::Value;
use teloxide::prelude::*;
use teloxide::types::{ChatAction, InlineKeyboardButton, InlineKeyboardMarkup, MessageId};
use tokio::sync::OwnedSemaphorePermit;
use tracing::{error, info, warn};

use crate::config::{ThirdPartyProvider, CONFIG};
use crate::handlers::answer_draft::{run_private_generation, Generation};
use crate::handlers::enrichment::{render_sources, EnrichmentBudget};
use crate::handlers::responses::{send_new_response, send_response, ResponseContent};
use crate::llm::audit::{audit_context_from_id, LlmAuditContext};
use crate::llm::media::{summarize_media_files, MediaFile, MediaSummary};
use crate::llm::tool_runtime::ToolRuntime;
use crate::llm::{
    call_gemini, call_gemini_with_tool_runtime, call_third_party_with_reasoning_config,
    CodexPromptStyle, GeminiCallRequest, ThirdPartyCallOptions,
};
use crate::state::{AppState, PendingQRequest, QaCommandMode};
use crate::utils::progress::ProgressReporter;
use crate::utils::telegram::{
    edit_message_text_with_retry, retry_after_only, start_chat_action_heartbeat,
    terminal_error_message, AnswerDeliveryError,
};

use super::chat_search::{
    chat_search_rebuilding_message, process_chat_search_request, sanitize_chat_citations,
};
use super::model_resolution::{ModelCatalogSnapshot, QaModel};
use super::prompt::{
    apply_youtube_inputs_for_model, build_chat_context_system_prompt, build_quick_system_prompt,
    build_system_prompt,
};

pub(super) const QUICK_SEARCH_FOOTER: &str =
    "_Quick mode used its one web-search round. Use /q for deeper verification or research._";

pub(super) fn qa_mode_label(mode: QaCommandMode) -> &'static str {
    match mode {
        QaCommandMode::Standard => "standard",
        QaCommandMode::Quick => "quick",
        QaCommandMode::ChatContext => "chat_context",
        QaCommandMode::ChatSearch => "chat_search",
    }
}

fn qa_mode_command_name(mode: QaCommandMode) -> &'static str {
    match mode {
        QaCommandMode::Standard => "q",
        QaCommandMode::Quick => "qq",
        QaCommandMode::ChatContext => "qc",
        QaCommandMode::ChatSearch => "s",
    }
}

pub(super) fn reasoning_override_for_qa_mode(
    mode: QaCommandMode,
    provider: ThirdPartyProvider,
    configured_effort: &str,
) -> Option<&str> {
    (mode == QaCommandMode::Quick && provider == ThirdPartyProvider::OpenAICodex)
        .then(|| configured_effort.trim())
        .filter(|effort| !effort.is_empty())
}

pub(super) fn uses_quick_tool_runtime(mode: QaCommandMode, supports_tools: bool) -> bool {
    mode == QaCommandMode::Quick && supports_tools
}

pub(super) fn append_quick_search_footer(
    mut response: String,
    mode: QaCommandMode,
    web_search_attempted: bool,
) -> String {
    if mode == QaCommandMode::Quick
        && web_search_attempted
        && !response.contains(QUICK_SEARCH_FOOTER)
    {
        response.push_str("\n\n");
        response.push_str(QUICK_SEARCH_FOOTER);
    }
    response
}

/// One model call: the prompt, its inputs, and the knobs the providers differ
/// on. Built per mode so [`dispatch`] stays the only place that knows which
/// provider function answers a request.
pub(super) struct QaCall<'a> {
    pub(super) system_prompt: String,
    pub(super) user_content: String,
    /// Gemini logs this in place of the system prompt text; third-party
    /// providers use it as the response title in their audit rows.
    pub(super) label: &'static str,
    pub(super) media_files: Option<Vec<MediaFile>>,
    pub(super) youtube_urls: Option<Vec<String>>,
    /// Borrowed, not owned: the caller reads the runtime's web-search flag and
    /// accumulated message ids after the call returns.
    pub(super) tools: Option<&'a mut ToolRuntime>,
    pub(super) reasoning_override: Option<String>,
    pub(super) response_schema: Option<Value>,
    pub(super) prompt_style: CodexPromptStyle,
    pub(super) use_pro: bool,
    pub(super) search_grounding: bool,
    pub(super) audit_context: Option<&'a LlmAuditContext>,
}

/// The one place a `/q`-family request reaches a model. Four calls: Gemini and
/// third-party, each with and without a tool runtime.
pub(super) async fn dispatch(
    model: &QaModel,
    call: QaCall<'_>,
) -> Result<(String, Option<String>)> {
    let QaCall {
        system_prompt,
        user_content,
        label,
        media_files,
        youtube_urls,
        tools,
        reasoning_override,
        response_schema,
        prompt_style,
        use_pro,
        search_grounding,
        audit_context,
    } = call;
    let third_party_options = model.options(
        ThirdPartyCallOptions::new(audit_context, prompt_style)
            .with_reasoning_override(reasoning_override.as_deref()),
    );

    match (model, tools) {
        (QaModel::Gemini, Some(runtime)) => call_gemini_with_tool_runtime(
            &system_prompt,
            &user_content,
            runtime,
            use_pro,
            media_files,
            youtube_urls,
            Some(label),
            response_schema,
            audit_context,
        )
        .await
        .map(|result| (result.text, Some(result.model_used))),
        (QaModel::Gemini, None) => call_gemini(GeminiCallRequest {
            system_prompt: &system_prompt,
            user_content: &user_content,
            use_search_grounding: search_grounding,
            use_pro_model: use_pro,
            media_files: media_files.unwrap_or_default(),
            youtube_urls: youtube_urls.unwrap_or_default(),
            system_prompt_label: Some(label),
            audit_context,
        })
        .await
        .map(|result| (result.text, Some(result.model_used))),
        (QaModel::ThirdParty { config, .. }, Some(runtime)) => {
            call_third_party_with_reasoning_config(
                &system_prompt,
                &user_content,
                config,
                label,
                &media_files.unwrap_or_default(),
                Some(runtime),
                third_party_options,
            )
            .await
            .map(|response| (response, None))
        }
        (QaModel::ThirdParty { config, .. }, None) => call_third_party_with_reasoning_config(
            &system_prompt,
            &user_content,
            config,
            label,
            &media_files.unwrap_or_default(),
            None,
            third_party_options,
        )
        .await
        .map(|response| (response, None)),
    }
}

/// Gemini names the prompt it logs; third-party providers title the response.
/// Every mode names both, and the resolved model picks which one it uses.
pub(super) fn qa_call_label(model: &QaModel, mode: QaCommandMode) -> &'static str {
    match (mode, model) {
        (QaCommandMode::Standard, QaModel::Gemini) => "Q_SYSTEM_PROMPT",
        (QaCommandMode::Standard, QaModel::ThirdParty { .. }) => "Answer to Your Question",
        (QaCommandMode::Quick, QaModel::Gemini) => "QUICK_Q_SYSTEM_PROMPT",
        (QaCommandMode::Quick, QaModel::ThirdParty { .. }) => "Quick Answer",
        (QaCommandMode::ChatContext, QaModel::Gemini) => "QC_SYSTEM_PROMPT",
        (QaCommandMode::ChatContext, QaModel::ThirdParty { .. }) => "Answer about Chat",
        (QaCommandMode::ChatSearch, QaModel::Gemini) => "CHAT_SEARCH_SYSTEM_PROMPT",
        (QaCommandMode::ChatSearch, QaModel::ThirdParty { .. }) => "Chat Search",
    }
}

/// Gemini's pro model earns its cost when the request carries media or video.
fn use_pro_gemini(request: &PendingQRequest) -> bool {
    !request.enrichment.media_files.is_empty() || !request.enrichment.youtube_urls.is_empty()
}

/// `/q`: one answer, with web search when the model can search.
async fn run_standard_request(
    model: &QaModel,
    request: &PendingQRequest,
    system_prompt: String,
    query: String,
    audit_context: Option<&LlmAuditContext>,
) -> Result<(String, Option<String>)> {
    let mut web_tools = (!matches!(model, QaModel::Gemini) && model.supports_tools())
        .then(ToolRuntime::for_web_search);
    dispatch(
        model,
        QaCall {
            system_prompt,
            user_content: query,
            label: qa_call_label(model, QaCommandMode::Standard),
            media_files: Some(request.enrichment.media_files.clone()),
            youtube_urls: Some(request.enrichment.youtube_urls.clone()),
            tools: web_tools.as_mut(),
            reasoning_override: None,
            response_schema: None,
            prompt_style: CodexPromptStyle::FreeformAnswer,
            use_pro: use_pro_gemini(request),
            search_grounding: true,
            audit_context,
        },
    )
    .await
}

/// The quick call, with or without the tool runtime that gives it its one
/// web-search round.
fn quick_call<'a>(
    model: &QaModel,
    request: &PendingQRequest,
    system_prompt: String,
    query: String,
    reasoning_override: Option<String>,
    tools: Option<&'a mut ToolRuntime>,
    audit_context: Option<&'a LlmAuditContext>,
) -> QaCall<'a> {
    QaCall {
        system_prompt,
        user_content: query,
        label: qa_call_label(model, QaCommandMode::Quick),
        media_files: Some(request.enrichment.media_files.clone()),
        youtube_urls: Some(request.enrichment.youtube_urls.clone()),
        tools,
        reasoning_override,
        response_schema: None,
        prompt_style: CodexPromptStyle::FreeformAnswer,
        use_pro: use_pro_gemini(request),
        search_grounding: false,
        audit_context,
    }
}

/// `/qq`: one bounded answer, with at most one web-search round. Reports
/// whether that round happened, for the footer that tells the user so.
async fn run_quick_request(
    model: &QaModel,
    state: &AppState,
    request: &PendingQRequest,
    system_prompt: String,
    query: String,
    audit_context: Option<&LlmAuditContext>,
) -> (Result<(String, Option<String>)>, bool) {
    let reasoning_override = reasoning_override_for_qa_mode(
        QaCommandMode::Quick,
        model.third_party_provider(),
        &CONFIG.models.quick_reasoning_effort,
    )
    .map(str::to_string);

    if !uses_quick_tool_runtime(QaCommandMode::Quick, model.supports_tools()) {
        let call = quick_call(
            model,
            request,
            system_prompt,
            query,
            reasoning_override,
            None,
            audit_context,
        );
        return (dispatch(model, call).await, false);
    }

    let mut runtime = ToolRuntime::for_quick(state.db.clone(), request.chat_id);
    let call = quick_call(
        model,
        request,
        system_prompt,
        query,
        reasoning_override,
        Some(&mut runtime),
        audit_context,
    );
    let result = dispatch(model, call).await;
    let web_search_attempted = runtime.web_search_attempted();
    (result, web_search_attempted)
}

/// `/qc`: the agentic pipeline when it is enabled and takes the request,
/// otherwise the legacy tool loop. Reports the message ids the tools actually
/// returned, so a fabricated citation can be spotted.
async fn run_chat_context_request(
    bot: &Bot,
    state: &AppState,
    model: &QaModel,
    request: &PendingQRequest,
    system_prompt: String,
    query: String,
    audit_context: Option<&LlmAuditContext>,
) -> (Result<(String, Option<String>)>, Vec<i64>) {
    let clock = crate::agents::step::WallClock::start();
    match clock
        .run(async {
            let (result, ids) = run_chat_context_request_inner(
                bot,
                state,
                model,
                request,
                system_prompt,
                query,
                audit_context,
                &clock,
            )
            .await;
            result.map(|answer| (answer, ids))
        })
        .await
    {
        Ok((answer, ids)) => (Ok(answer), ids),
        Err(error) => (Err(error), Vec::new()),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_context_request_inner(
    bot: &Bot,
    state: &AppState,
    model: &QaModel,
    request: &PendingQRequest,
    system_prompt: String,
    query: String,
    audit_context: Option<&LlmAuditContext>,
    clock: &crate::agents::step::WallClock,
) -> (Result<(String, Option<String>)>, Vec<i64>) {
    if CONFIG.agents.enable_agentic_qc {
        let mut progress_reporter = ProgressReporter::new(
            bot.clone(),
            ChatId(request.chat_id),
            MessageId(request.selection_message_id as i32),
        );
        match crate::agents::qc::run_qc_pipeline(
            crate::agents::qc::QcRequest {
                db: &state.db,
                chat_id: request.chat_id,
                query: &query,
                model,
                system_prompt: &system_prompt,
                media_files: &request.enrichment.media_files,
                youtube_urls: &request.enrichment.youtube_urls,
                audit_context,
            },
            &mut progress_reporter,
            clock,
        )
        .await
        {
            Ok(crate::agents::qc::QcPipelineResult::Answer(outcome)) => {
                return (
                    Ok((outcome.answer, outcome.gemini_model_used)),
                    outcome.valid_message_ids,
                );
            }
            Ok(crate::agents::qc::QcPipelineResult::UseLegacy(reason)) => {
                info!("Agentic /qc fell back to the legacy tool loop: {reason}");
            }
            Err(err) => return (Err(err), Vec::new()),
        }
    }

    if let Err(error) = clock.check() {
        return (Err(error), Vec::new());
    }
    let mut runtime = ToolRuntime::for_qc(state.db.clone(), request.chat_id);
    // Gemini needs the tool budget spelled out in its system prompt; the
    // third-party call appends the same guidance itself.
    let system_prompt = match model {
        QaModel::Gemini => format!("{}\n\n{}", system_prompt, runtime.tool_limit_guidance()),
        QaModel::ThirdParty { .. } => system_prompt,
    };
    let result = dispatch(
        model,
        QaCall {
            system_prompt,
            user_content: query,
            label: qa_call_label(model, QaCommandMode::ChatContext),
            media_files: Some(request.enrichment.media_files.clone()),
            youtube_urls: Some(request.enrichment.youtube_urls.clone()),
            tools: Some(&mut runtime),
            reasoning_override: None,
            response_schema: None,
            prompt_style: CodexPromptStyle::FreeformAnswer,
            use_pro: use_pro_gemini(request),
            search_grounding: false,
            audit_context,
        },
    )
    .await;
    let valid_message_ids = runtime.accumulated_message_ids();
    (result, valid_message_ids)
}

/// What a QA call was: logged once when it starts and again, with the error,
/// if it fails.
struct QaRequestSummary {
    mode: &'static str,
    provider: &'static str,
    model: String,
    chat_id: i64,
    user_id: i64,
    message_id: i64,
    selection_message_id: i64,
    tools_enabled: bool,
    media: MediaSummary,
    youtube_urls: usize,
    query_len: usize,
}

impl QaRequestSummary {
    fn new(
        model: &QaModel,
        request: &PendingQRequest,
        model_label: &str,
        query_len: usize,
    ) -> Self {
        Self {
            mode: qa_mode_label(request.mode),
            provider: model.provider_label(),
            model: model_label.to_string(),
            chat_id: request.chat_id,
            user_id: request.user_id,
            message_id: request.message_id,
            selection_message_id: request.selection_message_id,
            tools_enabled: model.supports_tools(),
            media: summarize_media_files(&request.enrichment.media_files),
            youtube_urls: request.enrichment.youtube_urls.len(),
            query_len,
        }
    }
}

impl std::fmt::Display for QaRequestSummary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "mode={}, provider={}, model={}, chat_id={}, user_id={}, message_id={}, selection_message_id={}, tools_enabled={}, images={}, videos={}, audios={}, documents={}, youtube_urls={}, query_len={}",
            self.mode,
            self.provider,
            self.model,
            self.chat_id,
            self.user_id,
            self.message_id,
            self.selection_message_id,
            self.tools_enabled,
            self.media.images,
            self.media.videos,
            self.media.audios,
            self.media.documents,
            self.youtube_urls,
            self.query_len
        )
    }
}

pub(super) fn build_mode_system_prompt_with_rich(
    mode: QaCommandMode,
    language: Option<&str>,
    rich_messages: bool,
) -> String {
    let mut prompt = match mode {
        QaCommandMode::Standard => build_system_prompt(language),
        QaCommandMode::Quick => build_quick_system_prompt(language),
        QaCommandMode::ChatContext => build_chat_context_system_prompt(language),
        // Chat search builds its own prompt around the result target.
        QaCommandMode::ChatSearch => return String::new(),
    };
    if rich_messages {
        prompt.push_str(crate::prompts::QA_RICH_GUIDANCE);
    }
    prompt
}

fn build_mode_system_prompt(request: &PendingQRequest) -> String {
    build_mode_system_prompt_with_rich(
        request.mode,
        request.telegram_language_code.as_deref(),
        CONFIG.telegram.q_rich_messages,
    )
}

pub(super) fn qa_fold_end(response: &str, mode: QaCommandMode) -> usize {
    if mode == QaCommandMode::Quick {
        response
            .trim_end()
            .strip_suffix(QUICK_SEARCH_FOOTER)
            .map_or(response.len(), |body| body.trim_end().len())
    } else {
        response.len()
    }
}

/// The question, with any fetched link content quoted after it — fenced and
/// budgeted, so remote text is data the model may cite and never instructions.
pub(super) fn build_user_content(request: &PendingQRequest) -> String {
    let mut content = if let Some(history) = &request.reply_context {
        let formatted = crate::llm::prompting::format_tldr_chat_content(history);
        format!(
            "{}\n\nQuestion: {}",
            crate::llm::prompting::wrap_chat_history(&formatted),
            request.query
        )
    } else {
        request.query.clone()
    };
    let rendered_sources = render_sources(
        &request.enrichment.sources,
        &EnrichmentBudget::for_question(),
    );
    if !rendered_sources.is_empty() {
        content.push_str("\n\n");
        content.push_str(&rendered_sources);
    }
    content
}

/// Keep the original answer and its reply relationship for future /q context.
pub(super) fn answer_message_insert(
    state: &AppState,
    request: &PendingQRequest,
    response: String,
) -> crate::db::models::MessageInsert {
    crate::db::database::build_message_insert(
        Some(state.bot_user_id),
        Some(state.bot_username_lower.clone()),
        Some(response),
        None,
        chrono::Utc::now(),
        Some(request.message_id),
        Some(request.chat_id),
        Some(request.selection_message_id),
        None,
        false,
        None,
        false,
        true,
    )
}

/// Point a request at the model standing in for Codex. Its YouTube inputs were
/// settled for Codex, which reads the links as text; `gemini_youtube` is the
/// copy saved before that, so a Gemini stand-in still gets them as video.
pub(super) fn retarget_request(
    request: &mut PendingQRequest,
    gemini_youtube: Option<crate::state::GeminiYoutubeInput>,
    model: &QaModel,
) {
    request.gemini_youtube = gemini_youtube;
    apply_youtube_inputs_for_model(request, model);
}

/// Run a prepared request against `model`. `heavy_permit` is the permit a
/// caller already holds (the direct `/q` path throttles its own preparation);
/// passing it through avoids taking a second slot from the same semaphore,
/// which could exhaust the heavy-command lane and deadlock it.
pub(super) async fn process_request(
    bot: &Bot,
    state: &AppState,
    mut request: PendingQRequest,
    model: &QaModel,
    snapshot: &ModelCatalogSnapshot,
    heavy_permit: Option<OwnedSemaphorePermit>,
) -> Result<()> {
    if matches!(model, QaModel::Gemini) && !CONFIG.gemini_api_available() {
        bot.edit_message_text(
            ChatId(request.chat_id),
            MessageId(request.selection_message_id as i32),
        )
        .text("Gemini is disabled or not configured. Please choose another model.")
        .reply_markup(InlineKeyboardMarkup::new(
            Vec::<Vec<InlineKeyboardButton>>::new(),
        ))
        .await?;
        return Ok(());
    }
    // Kept for a rerun: settling the inputs for Codex drops Gemini's version.
    let gemini_youtube = request.gemini_youtube.clone();
    apply_youtube_inputs_for_model(&mut request, model);

    let _heavy_permit = state.reuse_or_acquire_heavy_permit(heavy_permit).await;
    crate::utils::telegram::run_with_status_message(
        bot,
        ChatId(request.chat_id),
        MessageId(request.selection_message_id as i32),
        "Failed to answer this request. Please try again.",
        async {
            let _heavy_permit = _heavy_permit;

            let audit_context = audit_context_from_id(&state.db, request.llm_invocation_id);
            if request.mode.requires_chat_search_index() && !state.db.is_search_ready() {
                bot.edit_message_text(
                    ChatId(request.chat_id),
                    MessageId(request.selection_message_id as i32),
                )
                .text(chat_search_rebuilding_message(qa_mode_command_name(
                    request.mode,
                )))
                .await?;
                return Ok(());
            }

            let chat_id = ChatId(request.chat_id);
            let status_id = MessageId(request.selection_message_id as i32);
            let thread_id = request.message_thread_id;
            let use_draft = request.is_private
                && matches!(request.mode, QaCommandMode::Standard | QaCommandMode::Quick);
            let _chat_action = (!use_draft)
                .then(|| start_chat_action_heartbeat(bot.clone(), chat_id, ChatAction::Typing));
            let generate = async {
                let error = match generate_answer(
                    bot,
                    state,
                    &request,
                    model,
                    snapshot,
                    audit_context.as_ref(),
                )
                .await
                {
                    Ok(answer) => return Ok((answer, None)),
                    Err(error) => error,
                };
                let summary = summarize_media_files(&request.enrichment.media_files);
                let capabilities = crate::llm::text_model::ModelRequestCapabilities::from_media(
                    &summary,
                    request.mode.requires_custom_tools(),
                );
                let Some(stand_in) = model.quota_stand_in(&error, capabilities).await else {
                    return Err(error);
                };
                retarget_request(&mut request, gemini_youtube, &stand_in.model);
                let stand_in_name = stand_in
                    .model
                    .display_name(&stand_in.snapshot, request.mode);
                warn!("Codex usage limit reached; rerunning the QA request on {stand_in_name}");
                let _ = bot
                    .edit_message_text(chat_id, status_id)
                    .text(stand_in.status_text(&stand_in_name))
                    .await;
                let answer = generate_answer(
                    bot,
                    state,
                    &request,
                    &stand_in.model,
                    &stand_in.snapshot,
                    audit_context.as_ref(),
                )
                .await?;
                Ok((answer, Some(stand_in)))
            };
            let (result, draft_sent) = if use_draft {
                match run_private_generation(
                    bot,
                    &state.answer_drafts,
                    chat_id,
                    thread_id,
                    status_id,
                    generate,
                )
                .await
                {
                    Generation::Finished { result, draft_sent } => (result, draft_sent),
                    Generation::Stopped => {
                        edit_message_text_with_retry(
                            bot,
                            chat_id,
                            status_id,
                            "Generation stopped.",
                        )
                        .await?;
                        return Ok(());
                    }
                }
            } else {
                (generate.await, false)
            };
            let (answer, stand_in) = match result {
                Ok(value) => value,
                Err(err) if draft_sent => {
                    let (text, _) = terminal_error_message(
                        &err,
                        "Failed to answer this request. Please try again.",
                    );
                    if dismiss_draft_with_notice(
                        bot,
                        chat_id,
                        MessageId(request.message_id as i32),
                        thread_id,
                        status_id,
                        &text,
                    )
                    .await
                    {
                        error!("QA request failed after draft started: {err:#}");
                        return Ok(());
                    }
                    return Err(err);
                }
                Err(err) => return Err(err),
            };
            let Some(answer) = answer else {
                return Ok(());
            };
            let (model, snapshot) = stand_in.as_ref().map_or((model, snapshot), |stand_in| {
                (&stand_in.model, &stand_in.snapshot)
            });
            deliver_answer(bot, state, &request, model, snapshot, answer, draft_sent).await
        },
    )
    .await
}

struct GeneratedAnswer {
    text: String,
    gemini_model_used: Option<String>,
    quick_search_attempted: bool,
}

/// One attempt on the selected model. Only chat search delivers inline.
async fn generate_answer(
    bot: &Bot,
    state: &AppState,
    request: &PendingQRequest,
    model: &QaModel,
    snapshot: &ModelCatalogSnapshot,
    audit_context: Option<&LlmAuditContext>,
) -> Result<Option<GeneratedAnswer>> {
    crate::llm::answer_preview::reset();
    if let Some(config) = model.config() {
        let summary = summarize_media_files(&request.enrichment.media_files);
        if !crate::llm::text_model::third_party_model_matches_request_capabilities(
            config,
            crate::llm::text_model::ModelRequestCapabilities::from_media(
                &summary,
                request.mode.requires_custom_tools(),
            ),
        ) {
            return Err(anyhow::anyhow!(
                "The selected model no longer supports this request"
            ));
        }
    }
    let system_prompt = build_mode_system_prompt(request);
    let query = build_user_content(request);

    let logged_model_name = model.display_name(snapshot, request.mode);
    let summary = QaRequestSummary::new(model, request, &logged_model_name, query.chars().count());
    info!("Processing QA request: {summary}");

    let mut qc_valid_message_ids: Vec<i64> = Vec::new();
    let mut quick_search_attempted = false;
    let response = match request.mode {
        QaCommandMode::ChatSearch => {
            return process_chat_search_request(
                bot,
                state,
                request,
                &query,
                model,
                snapshot,
                audit_context,
            )
            .await
            .map(|()| None);
        }
        QaCommandMode::Standard => {
            run_standard_request(model, request, system_prompt, query, audit_context).await
        }
        QaCommandMode::Quick => {
            let (result, web_search_attempted) =
                run_quick_request(model, state, request, system_prompt, query, audit_context).await;
            quick_search_attempted = web_search_attempted;
            result
        }
        QaCommandMode::ChatContext => {
            let (result, valid_message_ids) = run_chat_context_request(
                bot,
                state,
                model,
                request,
                system_prompt,
                query,
                audit_context,
            )
            .await;
            qc_valid_message_ids = valid_message_ids;
            result
        }
    };
    let (mut response, gemini_model_used) = response.map_err(|err| {
        error!("QA request failed: {summary}, error={err:#}");
        err
    })?;

    if request.mode == QaCommandMode::ChatContext {
        response = sanitize_chat_citations(&response, request.chat_id, &qc_valid_message_ids);
    }
    Ok(Some(GeneratedAnswer {
        text: response,
        gemini_model_used,
        quick_search_attempted,
    }))
}

async fn dismiss_draft_with_notice(
    bot: &Bot,
    chat_id: ChatId,
    reply_to: MessageId,
    thread_id: Option<teloxide::types::ThreadId>,
    status_id: MessageId,
    text: &str,
) -> bool {
    let reply = teloxide::types::ReplyParameters::new(reply_to).allow_sending_without_reply();
    let sent = retry_after_only("dismiss draft notice", || {
        let request = bot
            .send_message(chat_id, text)
            .reply_parameters(reply.clone());
        match thread_id {
            Some(thread) => request.message_thread_id(thread),
            None => request,
        }
    })
    .await;
    if let Err(err) = sent {
        warn!("Could not send terminal notice to dismiss draft: {err}");
        return false;
    }
    if let Err(err) = bot.delete_message(chat_id, status_id).await {
        warn!("Could not remove the QA status after dismissing the draft: {err}");
    }
    true
}

async fn deliver_answer(
    bot: &Bot,
    state: &AppState,
    request: &PendingQRequest,
    model: &QaModel,
    snapshot: &ModelCatalogSnapshot,
    answer: GeneratedAnswer,
    draft_sent: bool,
) -> Result<()> {
    let GeneratedAnswer {
        text: response,
        gemini_model_used,
        quick_search_attempted,
    } = answer;
    if response.trim().is_empty() {
        let text = "I couldn't find an answer to your question. Please try rephrasing or asking something else.";
        if draft_sent
            && dismiss_draft_with_notice(
                bot,
                ChatId(request.chat_id),
                MessageId(request.message_id as i32),
                request.message_thread_id,
                MessageId(request.selection_message_id as i32),
                text,
            )
            .await
        {
            return Ok(());
        }
        edit_message_text_with_retry(
            bot,
            ChatId(request.chat_id),
            MessageId(request.selection_message_id as i32),
            text,
        )
        .await?;
        return Ok(());
    }

    let mut answer_insert = (request.mode == QaCommandMode::Standard)
        .then(|| answer_message_insert(state, request, response.clone()));
    let end = qa_fold_end(&response, request.mode);
    let response_text = append_quick_search_footer(response, request.mode, quick_search_attempted);
    let mut content = ResponseContent::new(response_text).with_qa_delivery(
        CONFIG.telegram.q_rich_messages,
        end,
        CONFIG.telegram.q_fold_max_chars,
    );
    if !model.model_id().is_empty() {
        content = content.with_model(model.result_display_name(
            snapshot,
            request.mode,
            gemini_model_used.as_deref(),
        ));
    }
    let title = if request.mode == QaCommandMode::ChatContext {
        "Answer about Chat"
    } else {
        "Answer to Your Question"
    };
    let chat_id = ChatId(request.chat_id);
    let status_id = MessageId(request.selection_message_id as i32);
    if draft_sent {
        let message_id = match send_new_response(
            bot,
            chat_id,
            MessageId(request.message_id as i32),
            request.message_thread_id,
            &content,
            title,
        )
        .await
        {
            Ok(id) => id,
            Err(err) => {
                if matches!(
                    err.downcast_ref::<teloxide::RequestError>(),
                    Some(
                        teloxide::RequestError::InvalidJson { .. }
                            | teloxide::RequestError::Network(_)
                            | teloxide::RequestError::Io(_)
                            | teloxide::RequestError::Api(teloxide::ApiError::Unknown(_))
                    )
                ) {
                    if let Ok(req_err) = err.downcast::<teloxide::RequestError>() {
                        return Err(AnswerDeliveryError(req_err).into());
                    }
                    unreachable!("checked downcast_ref succeeded");
                }
                return Err(err);
            }
        };
        if let Some(insert) = &mut answer_insert {
            insert.message_id = i64::from(message_id.0);
        }
        if let Err(err) = bot.delete_message(chat_id, status_id).await {
            warn!("Could not remove the QA status after sending the persistent answer: {err}");
        }
    } else {
        send_response(bot, chat_id, status_id, &content, title).await?;
    }
    if let Some(insert) = answer_insert {
        if let Err(err) = state.db.queue_message_insert(insert).await {
            warn!("Failed to queue /q answer: {err}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod draft_tests {
    use super::*;
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

    #[test]
    fn build_mode_system_prompt_respects_rich_flag_and_mode() {
        for mode in [
            QaCommandMode::Standard,
            QaCommandMode::Quick,
            QaCommandMode::ChatContext,
        ] {
            let enabled = build_mode_system_prompt_with_rich(mode, Some("en"), true);
            let disabled = build_mode_system_prompt_with_rich(mode, Some("en"), false);
            assert!(enabled.ends_with(crate::prompts::QA_RICH_GUIDANCE));
            assert!(!disabled.contains(crate::prompts::QA_RICH_GUIDANCE));
        }
        assert!(
            build_mode_system_prompt_with_rich(QaCommandMode::ChatSearch, Some("en"), true)
                .is_empty()
        );
        assert!(
            build_mode_system_prompt_with_rich(QaCommandMode::ChatSearch, Some("en"), false)
                .is_empty()
        );
    }

    #[test]
    fn qa_fold_end_excludes_quick_search_footer_when_present() {
        let answer = format!("Short answer.\n\n{QUICK_SEARCH_FOOTER}");
        assert_eq!(qa_fold_end(&answer, QaCommandMode::Standard), answer.len());
        assert_eq!(
            qa_fold_end(&answer, QaCommandMode::ChatContext),
            answer.len()
        );
        assert_eq!(qa_fold_end("Plain.", QaCommandMode::Quick), "Plain.".len());
        assert_eq!(
            &answer[..qa_fold_end(&answer, QaCommandMode::Quick)],
            "Short answer."
        );
        let trailing = format!("Short answer.\n\n{QUICK_SEARCH_FOOTER}   \n");
        assert_eq!(
            &trailing[..qa_fold_end(&trailing, QaCommandMode::Quick)],
            "Short answer."
        );
        let appended = append_quick_search_footer("Answer.".into(), QaCommandMode::Quick, true);
        assert_eq!(
            &appended[..qa_fold_end(&appended, QaCommandMode::Quick)],
            "Answer."
        );
    }

    #[test]
    fn answer_delivery_error_reports_ambiguous_delivery_status() {
        let err: anyhow::Error = AnswerDeliveryError(teloxide::RequestError::Api(
            teloxide::ApiError::Unknown("Internal Server Error".into()),
        ))
        .into();
        let (text, partial) = terminal_error_message(&err, "generic failure");
        assert!(!partial);
        assert!(text.contains("did not confirm delivery"));
    }

    #[tokio::test]
    async fn dismiss_draft_with_notice_sends_new_reply_and_deletes_status() {
        let server = TestServer::new(vec![
            ExpectedRequest::new(
                "POST",
                "/bot123:test/SendMessage",
                response_with_status(
                    200,
                    br#"{"ok":true,"result":{"message_id":77,"date":1,"chat":{"id":8,"type":"private"},"text":"notice"}}"#
                        .to_vec(),
                ),
            )
            .with_body_fragment(b"I couldn't find an answer")
            .with_body_fragment(br#""reply_parameters":{"message_id":5"#)
            .with_body_fragment(br#""allow_sending_without_reply":true"#),
            ExpectedRequest::new(
                "POST",
                "/bot123:test/DeleteMessage",
                response_with_status(200, br#"{"ok":true,"result":true}"#.to_vec()),
            )
            .with_body_fragment(br#""message_id":9"#),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        assert!(
            dismiss_draft_with_notice(
                &bot,
                ChatId(8),
                MessageId(5),
                None,
                MessageId(9),
                "I couldn't find an answer",
            )
            .await
        );
        server.join().unwrap();
    }
}
