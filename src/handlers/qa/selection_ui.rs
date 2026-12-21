//! Inline-keyboard model picker: callback-data encoding, pending-request
//! resolution, and the `/q`-family callback-query handler.

use anyhow::Result;
use teloxide::prelude::*;
use teloxide::types::{InlineKeyboardButton, InlineKeyboardMarkup, MessageId};
use tracing::error;

use crate::config::{ThirdPartyModelConfig, CONFIG};
use crate::llm::media::{summarize_media_files, MediaSummary};
use crate::llm::text_model::{
    resolve_exact_model_identifier_with_models, ModelRequestCapabilities, MODEL_GEMINI,
};
use crate::state::{AppState, PendingEntryGuard, PendingQRequest, QaCommandMode};
use crate::utils::timing::{complete_command_timer, now_unix_seconds};

use super::model_resolution::{
    default_model_selection_key, resolve_qa_default_model,
    selectable_model_ids_for_request_with_models, ModelCatalogSnapshot, QaModel,
};
use super::process::process_request;
use super::prompt::youtube_video_count_for_model;

pub const MODEL_CALLBACK_PREFIX: &str = "model_select:";
const MODEL_CALLBACK_COMPACT_PREFIX: &str = "m:";
pub(super) const TELEGRAM_CALLBACK_DATA_LIMIT: usize = 64;

fn compact_model_callback_hash(model_identifier: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in model_identifier.trim().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn compact_model_callback_token(model_identifier: &str) -> String {
    format!(
        "{}{:016x}",
        MODEL_CALLBACK_COMPACT_PREFIX,
        compact_model_callback_hash(model_identifier)
    )
}

fn model_selection_callback_data(model_identifier: &str) -> String {
    let model_identifier = model_identifier.trim();
    let full_callback = format!("{}{}", MODEL_CALLBACK_PREFIX, model_identifier);
    if full_callback.len() <= TELEGRAM_CALLBACK_DATA_LIMIT {
        full_callback
    } else {
        format!(
            "{}{}",
            MODEL_CALLBACK_PREFIX,
            compact_model_callback_token(model_identifier)
        )
    }
}

pub(super) fn resolve_model_callback_token_with_models(
    token: &str,
    models: &[ThirdPartyModelConfig],
) -> Option<String> {
    let token = token.trim();
    if token.eq_ignore_ascii_case(MODEL_GEMINI) {
        return Some(MODEL_GEMINI.to_string());
    }

    if token.starts_with(MODEL_CALLBACK_COMPACT_PREFIX) {
        return models
            .iter()
            .find(|config| compact_model_callback_token(&config.id) == token)
            .map(|config| config.id.clone());
    }

    resolve_exact_model_identifier_with_models(token, models)
}

pub(super) enum PendingQRequestCallbackAction {
    Missing,
    Ignored,
    InvalidSelection,
    UseDefault(PendingQRequest),
    UseSelected(PendingQRequest),
}

pub(super) fn take_pending_q_request_for_callback<F>(
    pending: &mut PendingEntryGuard<'_, PendingQRequest>,
    query_user_id: i64,
    now: i64,
    timeout_secs: u64,
    selected_model_is_allowed: F,
) -> PendingQRequestCallbackAction
where
    F: FnOnce(&PendingQRequest) -> bool,
{
    let Some(request) = pending.get() else {
        return PendingQRequestCallbackAction::Missing;
    };

    if request.user_id != query_user_id {
        return PendingQRequestCallbackAction::Ignored;
    }

    let timeout_secs = i64::try_from(timeout_secs).unwrap_or(i64::MAX);
    if now.saturating_sub(request.timestamp) > timeout_secs {
        return pending
            .take()
            .map(PendingQRequestCallbackAction::UseDefault)
            .unwrap_or(PendingQRequestCallbackAction::Missing);
    }

    if !selected_model_is_allowed(request) {
        return PendingQRequestCallbackAction::InvalidSelection;
    }

    pending
        .take()
        .map(PendingQRequestCallbackAction::UseSelected)
        .unwrap_or(PendingQRequestCallbackAction::Missing)
}

fn move_model_to_front(model_ids: &mut Vec<String>, model_id: &str) {
    if let Some(index) = model_ids.iter().position(|id| id == model_id) {
        let model_id = model_ids.remove(index);
        model_ids.insert(0, model_id);
    }
}

/// The picker lists the default model first, the model an unanswered picker
/// falls back to. Gemini watches YouTube links natively, so a request that
/// carries them lists Gemini ahead of the default when Gemini is available.
pub(super) fn create_model_selection_keyboard_with_models(
    snapshot: &ModelCatalogSnapshot,
    gemini_available: bool,
    default_model: &str,
    request: ModelRequestCapabilities,
    has_youtube_urls: bool,
) -> InlineKeyboardMarkup {
    let mut model_ids =
        selectable_model_ids_for_request_with_models(snapshot, gemini_available, request);
    move_model_to_front(
        &mut model_ids,
        &default_model_selection_key(default_model, &snapshot.models),
    );
    if has_youtube_urls {
        move_model_to_front(&mut model_ids, MODEL_GEMINI);
    }

    let model_buttons = model_ids
        .iter()
        .map(|model_id| {
            InlineKeyboardButton::callback(
                snapshot.display_name(model_id),
                model_selection_callback_data(model_id),
            )
        })
        .collect::<Vec<_>>();
    let keyboard = model_buttons
        .chunks(2)
        .map(<[InlineKeyboardButton]>::to_vec)
        .collect::<Vec<_>>();

    InlineKeyboardMarkup::new(keyboard)
}

pub(super) fn create_model_selection_keyboard(
    snapshot: &ModelCatalogSnapshot,
    request: ModelRequestCapabilities,
    has_youtube_urls: bool,
) -> InlineKeyboardMarkup {
    create_model_selection_keyboard_with_models(
        snapshot,
        CONFIG.gemini_api_available(),
        &CONFIG.models.default_text_model,
        request,
        has_youtube_urls,
    )
}

pub(super) async fn process_timed_out_q_request_with_default_model(
    bot: &Bot,
    state: &AppState,
    mut request: PendingQRequest,
) {
    crate::handlers::picker::close(
        bot,
        state,
        ChatId(request.chat_id),
        MessageId(request.selection_message_id as i32),
    )
    .await;
    let mut snapshot = ModelCatalogSnapshot::load();
    let summary = summarize_media_files(&request.enrichment.media_files);
    let mode = request.mode;
    let capabilities = ModelRequestCapabilities::from_media(&summary, mode.requires_custom_tools());
    let resolved = match resolve_qa_default_model(&snapshot, capabilities) {
        Ok(model_id) => QaModel::prepare(&model_id, &mut snapshot, None).await,
        Err(error) => Err(error),
    };
    let model = match resolved {
        Ok(model) => model,
        Err(err) => {
            let _ = bot
                .edit_message_text(
                    ChatId(request.chat_id),
                    MessageId(request.selection_message_id as i32),
                )
                .text(err.to_string())
                .reply_markup(InlineKeyboardMarkup::new(
                    Vec::<Vec<InlineKeyboardButton>>::new(),
                ))
                .await;
            if let Some(mut timer) = request.command_timer.take() {
                complete_command_timer(
                    &mut timer,
                    "error",
                    Some("default_text_model_unavailable".to_string()),
                );
            }
            return;
        }
    };

    let display_name = model.display_name(&snapshot, mode);
    let _ = bot
        .edit_message_text(
            ChatId(request.chat_id),
            MessageId(request.selection_message_id as i32),
        )
        .text(format!(
            "No model selected in time. Using {display_name}..."
        ))
        .reply_markup(InlineKeyboardMarkup::new(
            Vec::<Vec<InlineKeyboardButton>>::new(),
        ))
        .await;

    let command_timer = request.command_timer.take();
    let result = process_request(bot, state, request, &model, &snapshot, None).await;
    if let Some(mut timer) = command_timer {
        let status = if result.is_ok() { "success" } else { "error" };
        complete_command_timer(
            &mut timer,
            status,
            Some("timeout_default_model".to_string()),
        );
    }
    if let Err(err) = result {
        error!(
            "Timed-out QA request failed after default-model fallback: model={}, error={:#}",
            display_name, err
        );
    }
}

pub(super) fn build_qa_processing_message(
    mode: QaCommandMode,
    display_name: &str,
    media_summary: &MediaSummary,
    twitter_source_count: usize,
    youtube_video_count: usize,
) -> String {
    if mode == QaCommandMode::ChatSearch {
        format!("Searching this chat with {display_name}...")
    } else if media_summary.videos > 0 {
        format!("Analyzing video and processing your question with {display_name}...")
    } else if media_summary.audios > 0 {
        format!("Analyzing audio and processing your question with {display_name}...")
    } else if media_summary.images > 0 {
        format!(
            "Analyzing {} image(s) and processing your question with {display_name}...",
            media_summary.images
        )
    } else if media_summary.documents > 0 {
        format!(
            "Analyzing {} document(s) and processing your question with {display_name}...",
            media_summary.documents
        )
    } else if twitter_source_count > 0 {
        format!(
            "Analyzing {} Twitter post(s) and processing your question with {display_name}...",
            twitter_source_count
        )
    } else if youtube_video_count > 0 {
        format!(
            "Analyzing {} YouTube video(s) and processing your question with {display_name}...",
            youtube_video_count
        )
    } else {
        format!("Processing your question with {display_name}...")
    }
}

pub async fn model_selection_callback(
    bot: Bot,
    state: AppState,
    query: CallbackQuery,
) -> Result<()> {
    bot.answer_callback_query(query.id.clone()).await?;

    let Some(data) = &query.data else {
        return Ok(());
    };
    if !data.starts_with(MODEL_CALLBACK_PREFIX) {
        return Ok(());
    }

    let selected_token = data.trim_start_matches(MODEL_CALLBACK_PREFIX);
    let mut snapshot = ModelCatalogSnapshot::load();
    let selected_model = resolve_model_callback_token_with_models(selected_token, &snapshot.models)
        .unwrap_or_else(|| selected_token.trim().to_string());

    let message = match query.message.clone() {
        Some(msg) => msg,
        None => return Ok(()),
    };

    let request_key = format!("{}_{}", message.chat().id.0, message.id().0);
    let query_user_id = i64::try_from(query.from.id.0).unwrap_or_default();
    let action = {
        let mut pending = state.pending_q_requests.entry(&request_key);
        take_pending_q_request_for_callback(
            &mut pending,
            query_user_id,
            now_unix_seconds(),
            CONFIG.limits.model_selection_timeout,
            |request| {
                let summary = summarize_media_files(&request.enrichment.media_files);
                snapshot.can_select(
                    &selected_model,
                    ModelRequestCapabilities::from_media(
                        &summary,
                        request.mode.requires_custom_tools(),
                    ),
                )
            },
        )
    };

    let mut request = match action {
        PendingQRequestCallbackAction::UseSelected(request) => request,
        PendingQRequestCallbackAction::UseDefault(request) => {
            process_timed_out_q_request_with_default_model(&bot, &state, request).await;
            return Ok(());
        }
        PendingQRequestCallbackAction::Missing
        | PendingQRequestCallbackAction::Ignored
        | PendingQRequestCallbackAction::InvalidSelection => return Ok(()),
    };

    crate::handlers::picker::close(&bot, &state, message.chat().id, message.id()).await;
    let model = match QaModel::prepare(&selected_model, &mut snapshot, None).await {
        Ok(model) => model,
        Err(err) => {
            if let Some(mut timer) = request.command_timer.take() {
                complete_command_timer(&mut timer, "error", None);
            }
            error!("Selected model is no longer available: {err:#}");
            bot.edit_message_text(message.chat().id, message.id())
                .text(err.to_string())
                .reply_markup(InlineKeyboardMarkup::new(
                    Vec::<Vec<InlineKeyboardButton>>::new(),
                ))
                .await?;
            return Ok(());
        }
    };
    let summary = summarize_media_files(&request.enrichment.media_files);

    let display_name = model.display_name(&snapshot, request.mode);
    let youtube_video_count =
        youtube_video_count_for_model(request.gemini_youtube.as_ref(), &model);

    let processing_text = build_qa_processing_message(
        request.mode,
        &display_name,
        &summary,
        0,
        youtube_video_count,
    );

    bot.edit_message_text(message.chat().id, message.id())
        .text(processing_text)
        .reply_markup(InlineKeyboardMarkup::new(
            Vec::<Vec<InlineKeyboardButton>>::new(),
        ))
        .await?;

    let command_timer = request.command_timer.take();
    let result = process_request(&bot, &state, request, &model, &snapshot, None).await;
    if let Some(mut timer) = command_timer {
        let status = if result.is_ok() { "success" } else { "error" };
        complete_command_timer(&mut timer, status, None);
    }

    result?;
    Ok(())
}
