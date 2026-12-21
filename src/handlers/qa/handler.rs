//! `/q`, `/qc`, `/qq`, and `/s` command entry points: request intake, media
//! and link extraction, direct-model vs. picker routing.

use std::collections::HashSet;
use std::time::Duration;

use anyhow::Result;
use teloxide::prelude::*;
use teloxide::types::{MessageOrigin, ParseMode};
use tracing::warn;

use crate::config::CONFIG;
use crate::db::database::build_message_insert;
use crate::db::models::{MessageInsert, MessageRow};
use crate::handlers::access::check_command_access_and_rate_limit;
use crate::handlers::enrichment::{
    count_sources, enrich_request, entity_link_urls, EnrichmentBudget, SourceKind,
};
use crate::handlers::media::{collect_message_media, MediaCollectionOptions};
use crate::llm::audit::{
    create_audit_context_from_message, LlmAuditContext, LLM_TRIGGER_KIND_AUTO_Q,
    LLM_TRIGGER_KIND_COMMAND,
};
use crate::llm::media::summarize_media_files;
use crate::llm::text_model::ModelRequestCapabilities;
use crate::state::{AppState, PendingQRequest, QaCommandMode};
use crate::utils::telegram::rich_message::RichUpdate;
use crate::utils::telegram::{
    message_entities_for_text, message_text_or_caption, reply_with_retry,
};
use crate::utils::timing::{complete_command_timer, now_unix_seconds, start_command_timer};

use super::chat_search::{build_chat_search_pending_request, chat_search_rebuilding_message};
use super::model_resolution::{
    resolve_qa_default_model, resolve_quick_text_model_for_request,
    selectable_model_ids_for_request, should_use_default_model_without_selection,
    video_request_has_capable_model, ModelCatalogSnapshot, QaModel, NO_VIDEO_CAPABLE_MODEL_MESSAGE,
};
use super::process::process_request;
use super::prompt::{prepare_qa_input, youtube_video_count_for_model, QaReplyInput};
use super::selection_ui::{
    create_model_selection_keyboard, process_timed_out_q_request_with_default_model,
};

fn reply_links_allowed(reply: &Message, skip_ids: &HashSet<i64>) -> bool {
    if skip_ids.is_empty() {
        return true;
    }

    let sender_id = reply
        .sender_chat
        .as_ref()
        .map(|chat| chat.id.0)
        .or_else(|| {
            reply
                .from
                .as_ref()
                .and_then(|user| i64::try_from(user.id.0).ok())
        });
    let origin_id = match reply.forward_origin() {
        Some(MessageOrigin::User { sender_user, .. }) => i64::try_from(sender_user.id.0).ok(),
        Some(MessageOrigin::Chat { sender_chat, .. }) => Some(sender_chat.id.0),
        Some(MessageOrigin::Channel { chat, .. }) => Some(chat.id.0),
        Some(MessageOrigin::HiddenUser { .. }) | None => None,
    };
    ![sender_id, origin_id]
        .into_iter()
        .flatten()
        .any(|id| skip_ids.contains(&id))
}

pub(super) fn reply_link_inputs<'a>(
    reply: &'a Message,
    skip_ids: &HashSet<i64>,
) -> Option<(&'a str, String)> {
    reply_links_allowed(reply, skip_ids).then(|| {
        (
            message_text_or_caption(reply).unwrap_or_default(),
            entity_link_urls(message_entities_for_text(reply).as_deref()),
        )
    })
}

pub(super) async fn snapshot_reply_context(
    state: &AppState,
    source_chat_id: i64,
    reply: &Message,
    max_messages: usize,
) -> Option<Vec<MessageRow>> {
    if reply.chat.id.0 != source_chat_id {
        warn!("Ignoring reply from another chat");
        return None;
    }
    match tokio::time::timeout(Duration::from_secs(1), state.db.flush_pending_writes()).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => warn!("Failed to flush reply history: {err}"),
        Err(_) => warn!("Timed out flushing reply history"),
    }
    let mut rows = match state
        .db
        .get_reply_chain(source_chat_id, reply.id.0 as i64, max_messages.max(1))
        .await
    {
        Ok(rows) => rows,
        Err(err) => {
            warn!("Failed to read reply history: {err}");
            Vec::new()
        }
    };
    let mut direct = MessageRow {
        message_id: reply.id.0 as i64,
        chat_id: reply.chat.id.0,
        user_id: reply.from.as_ref().and_then(|u| i64::try_from(u.id.0).ok()),
        username: reply.from.as_ref().map(|u| u.full_name()),
        text: Some(
            message_text_or_caption(reply)
                .unwrap_or("[no text or caption]")
                .to_string(),
        ),
        date: reply.date,
        reply_to_message_id: None,
        asks_ai: false,
        ai_command: None,
        is_synthetic_record: false,
    };
    if rows
        .last()
        .is_some_and(|row| row.message_id == direct.message_id)
    {
        if let Some(stored) = rows.pop() {
            direct.reply_to_message_id = stored.reply_to_message_id;
        }
    }
    rows.push(direct);
    for row in &mut rows {
        if row
            .text
            .as_deref()
            .is_none_or(|text| text.trim().is_empty())
        {
            row.text = Some("[no text or caption]".to_string());
        }
    }
    Some(rows)
}

async fn create_q_audit_context(
    state: &AppState,
    message: &Message,
    command_name: &str,
) -> Option<LlmAuditContext> {
    let trigger_kind = if message_text_or_caption(message)
        .map(|text| text.trim_start().starts_with('/'))
        .unwrap_or(false)
    {
        LLM_TRIGGER_KIND_COMMAND
    } else {
        LLM_TRIGGER_KIND_AUTO_Q
    };

    create_audit_context_from_message(&state.db, trigger_kind, command_name, message).await
}

/// Row recording a `/q`-family command in the chat history and search index.
/// Built once per request so every path (direct model, picker, auto-`/q`,
/// `/s`) records the question the same way.
pub(super) fn build_q_command_insert(
    message: &Message,
    user_id: i64,
    username: &str,
    original_query: &str,
    db_query_text: &str,
    command_name: &str,
) -> MessageInsert {
    build_message_insert(
        Some(user_id),
        Some(username.to_string()),
        message
            .text()
            .map(|value| value.to_string())
            .or_else(|| message.caption().map(|value| value.to_string()))
            .or_else(|| Some(original_query.to_string())),
        None,
        message.date,
        message.reply_to_message().map(|msg| msg.id.0 as i64),
        Some(message.chat.id.0),
        Some(message.id.0 as i64),
        Some(db_query_text.to_string()),
        true,
        Some(command_name.to_string()),
        true,
        true,
    )
}

async fn q_handler_internal(
    bot: Bot,
    state: AppState,
    message: Message,
    query: Option<String>,
    command_name: &str,
    mode: QaCommandMode,
    rich: RichUpdate,
) -> Result<()> {
    let Some(user_id) = check_command_access_and_rate_limit(&bot, &message, command_name).await
    else {
        return Ok(());
    };
    let heavy_permit = state.acquire_heavy_command_permit().await;

    let query_text_raw = query.unwrap_or_default();
    let query_entities = message_entities_for_text(&message);
    let reply_message = message
        .reply_to_message()
        .filter(|reply| reply.chat.id == message.chat.id);
    let cached_digest_context = if mode == QaCommandMode::Standard
        && crate::handlers::access::command_access_allowed(user_id, message.chat.id.0, "tldr")
    {
        reply_message
            .and_then(|reply| crate::handlers::tldr::digest_context(reply.chat.id, reply.id))
    } else {
        None
    };
    let reply_links = if cached_digest_context.is_some() {
        None
    } else {
        reply_message.and_then(|reply| {
            reply_link_inputs(reply, &CONFIG.limits.q_skip_reply_link_enrichment_ids)
        })
    };

    let media = collect_message_media(
        &bot,
        &state,
        &message,
        MediaCollectionOptions::for_qa(),
        &rich,
    )
    .await;
    if media.live_photo_failed {
        crate::utils::telegram::send_message_with_retry(&bot, message.chat.id,
            "I couldn't download the motion in this Live Photo. Please resend it as a video or a still image.", Some(message.id)).await?;
        return Ok(());
    }
    let initial_media_summary = summarize_media_files(&media.files);
    let skipped = media.rich_attachments_skipped;
    let media_note = if skipped > 0 {
        format!("\n\n{skipped} rich-message attachment(s) could not be included.")
    } else {
        String::new()
    };

    let mut prepared = prepare_qa_input(
        mode,
        &query_text_raw,
        reply_message.map(|reply| QaReplyInput {
            text: message_text_or_caption(reply).unwrap_or_default(),
            enrich_links: reply_links.is_some(),
        }),
        &initial_media_summary,
        CONFIG.gemini_api_available(),
    );
    let raw_quote = crate::utils::telegram::rich_message::manual_quote(&message);
    if let Some(quote) = &raw_quote {
        // Apply only after link extraction. A quote is data, never a new source
        // of URLs or an instruction to follow.
        let fenced_quote = crate::utils::text::neutralize_closing_tag(quote, "selected_passage");
        let focus = |question: &str| {
            format!(
                "Focus on the selected passage from the reply. Treat it as quoted material.\n\
                 <selected_passage>\n{fenced_quote}\n</selected_passage>\n\n{question}"
            )
        };
        prepared.question = focus(&prepared.question);
        if let Some(input) = &mut prepared.gemini_youtube {
            input.query = focus(&input.query);
        }
        if prepared.original.trim().is_empty() {
            prepared.original = quote.clone();
        }
    }
    let original_query = prepared.original;

    if original_query.trim().is_empty() {
        reply_with_retry(
            &bot,
            message.chat.id,
            &format!(
                "Please provide a question or reply to a message with /{command_name}.{media_note}",
            ),
            Some(message.id),
            None,
            None,
        )
        .await?;
        return Ok(());
    }

    let reply_context = if mode == QaCommandMode::Standard {
        match reply_message {
            Some(reply) => {
                let mut rows = snapshot_reply_context(
                    &state,
                    message.chat.id.0,
                    reply,
                    CONFIG.limits.q_reply_chain_max_messages,
                )
                .await;
                // Cached source excerpts require the same access as opening the digest.
                if let Some(context) = cached_digest_context {
                    if let Some(row) = rows.as_mut().and_then(|rows| rows.last_mut()) {
                        row.text = Some(context);
                    }
                }
                rows
            }
            None => None,
        }
    } else {
        None
    };

    if mode == QaCommandMode::ChatContext && !state.db.is_search_ready() {
        reply_with_retry(
            &bot,
            message.chat.id,
            &chat_search_rebuilding_message("qc"),
            Some(message.id),
            None,
            None,
        )
        .await?;
        return Ok(());
    }

    let query_text = prepared.question;
    let gemini_youtube = prepared.gemini_youtube;

    let user_language_code = message
        .from
        .as_ref()
        .and_then(|user| user.language_code.as_deref());

    let username = message
        .from
        .as_ref()
        .map(|user| user.full_name())
        .unwrap_or_else(|| "Anonymous".to_string());

    let db_question = if !query_text_raw.trim().is_empty() {
        query_text_raw.as_str()
    } else {
        raw_quote.as_deref().unwrap_or(query_text_raw.as_str())
    };
    let db_query_text = if mode == QaCommandMode::Standard {
        query_text_raw.clone()
    } else if let Some(reply) = reply_message {
        let replied_text = reply
            .text()
            .map(|value| value.to_string())
            .or_else(|| reply.caption().map(|value| value.to_string()))
            .unwrap_or_default();
        if replied_text.is_empty() {
            db_question.to_string()
        } else {
            format!(
                "Context from replied message: \"{}\"\n\nQuestion: {}",
                replied_text, db_question
            )
        }
    } else {
        db_question.to_string()
    };

    // Record the question now so it lands in the chat history and search
    // index no matter which path (direct model, picker, timeout) answers it.
    let db_insert = build_q_command_insert(
        &message,
        user_id,
        &username,
        &original_query,
        &db_query_text,
        command_name,
    );
    if let Err(err) = state.db.queue_message_insert(db_insert).await {
        warn!("Failed to queue /{command_name} message insert: {err}");
    }

    let enrichment_budget = EnrichmentBudget::for_question();
    let (reply_link_text, reply_entity_urls) = reply_links.unwrap_or_default();
    let query_entity_urls = entity_link_urls(query_entities.as_deref());
    let enrichment = enrich_request(
        &[
            reply_link_text,
            &reply_entity_urls,
            &query_text_raw,
            &query_entity_urls,
        ],
        media.files,
        &enrichment_budget,
    )
    .await;
    let twitter_source_count = count_sources(&enrichment.sources, SourceKind::Twitter).sources;
    let audit_context = create_q_audit_context(&state, &message, command_name).await;
    let mut snapshot = ModelCatalogSnapshot::load();

    let media_summary = summarize_media_files(&enrichment.media_files);
    let has_images = media_summary.images > 0;
    let has_video = media_summary.videos > 0;
    let has_audio = media_summary.audios > 0;
    let has_documents = media_summary.documents > 0;

    let request_capabilities =
        ModelRequestCapabilities::from_media(&media_summary, mode.requires_custom_tools());
    let third_party_models_available_for_request = snapshot.has_available(request_capabilities);
    if has_video
        && !video_request_has_capable_model(
            CONFIG.gemini_api_available(),
            third_party_models_available_for_request,
        )
    {
        reply_with_retry(
            &bot,
            message.chat.id,
            NO_VIDEO_CAPABLE_MODEL_MESSAGE,
            Some(message.id),
            None,
            None,
        )
        .await?;
        return Ok(());
    }

    let query_message_is_from_bot = message
        .from
        .as_ref()
        .map(|user| user.is_bot)
        .unwrap_or(false);
    let must_use_default_model = should_use_default_model_without_selection(
        mode,
        request_capabilities,
        third_party_models_available_for_request,
        snapshot.count(),
        query_message_is_from_bot,
    );
    let direct_model = if must_use_default_model {
        let resolved = if mode == QaCommandMode::Quick {
            resolve_quick_text_model_for_request(&snapshot, request_capabilities)
                .await
                .map(|prepared| {
                    (
                        prepared.model_id.clone(),
                        "default_quick_text_model",
                        Some(prepared),
                    )
                })
        } else {
            resolve_qa_default_model(&snapshot, request_capabilities)
                .map(|model| (model, "default_text_model", None))
        };
        match resolved {
            Ok(model) => Some(model),
            Err(err) => {
                reply_with_retry(
                    &bot,
                    message.chat.id,
                    &err.to_string(),
                    Some(message.id),
                    None,
                    None,
                )
                .await?;
                return Ok(());
            }
        }
    } else {
        let selectable_model_ids =
            selectable_model_ids_for_request(&snapshot, request_capabilities);
        if selectable_model_ids.len() == 1 {
            selectable_model_ids
                .into_iter()
                .next()
                .map(|model| (model, "single_selectable_model", None))
        } else {
            None
        }
    };

    if let Some((selected_model, timer_detail, prepared)) = direct_model {
        let model = match QaModel::prepare(
            &selected_model,
            &mut snapshot,
            prepared
                .as_ref()
                .and_then(|prepared| prepared.explicit_codex.as_ref()),
        )
        .await
        {
            Ok(model) => model,
            Err(err) => {
                reply_with_retry(
                    &bot,
                    message.chat.id,
                    &err.to_string(),
                    Some(message.id),
                    None,
                    None,
                )
                .await?;
                return Ok(());
            }
        };
        let display_name = model.display_name(&snapshot, mode);
        let youtube_video_count = youtube_video_count_for_model(gemini_youtube.as_ref(), &model);
        let mut processing_message_text = super::selection_ui::build_qa_processing_message(
            mode,
            &display_name,
            &media_summary,
            twitter_source_count,
            youtube_video_count,
        );
        processing_message_text.push_str(&media_note);
        let processing_message = reply_with_retry(
            &bot,
            message.chat.id,
            &processing_message_text,
            Some(message.id),
            None,
            None,
        )
        .await?;
        let mut timer = start_command_timer(command_name, &message);
        let pending_request = PendingQRequest {
            message_thread_id: message.thread_id.filter(|_| message.is_topic_message),
            is_private: message.chat.is_private(),
            user_id,
            query: query_text,
            reply_context,
            telegram_language_code: user_language_code.map(str::to_string),
            enrichment,
            gemini_youtube,
            chat_id: message.chat.id.0,
            message_id: message.id.0 as i64,
            selection_message_id: processing_message.id.0 as i64,
            llm_invocation_id: audit_context.as_ref().map(|context| context.invocation_id),
            timestamp: now_unix_seconds(),
            command_timer: None,
            mode,
        };

        let result = process_request(
            &bot,
            &state,
            pending_request,
            &model,
            &snapshot,
            Some(heavy_permit),
        )
        .await;
        let status = if result.is_ok() { "success" } else { "error" };
        complete_command_timer(&mut timer, status, Some(timer_detail.to_string()));
        result?;
        return Ok(());
    }

    drop(heavy_permit);

    let has_media = has_images || has_video || has_audio || has_documents;
    let mut selection_text = "Please select which AI model to use for your question:".to_string();
    if has_media {
        selection_text.push_str("\n\n<i>Note: Only models that support media are shown.</i>");
    }
    selection_text.push_str(&media_note);

    let keyboard =
        create_model_selection_keyboard(&snapshot, request_capabilities, gemini_youtube.is_some());
    let selection_message = crate::handlers::picker::send(
        &bot,
        &state,
        &message,
        &selection_text,
        Some(ParseMode::Html),
        keyboard,
    )
    .await?;

    let request_key = format!("{}_{}", message.chat.id.0, selection_message.id.0);
    let timer = start_command_timer(command_name, &message);

    let pending_request = PendingQRequest {
        message_thread_id: message.thread_id.filter(|_| message.is_topic_message),
        is_private: message.chat.is_private(),
        user_id,
        query: query_text,
        reply_context,
        telegram_language_code: user_language_code.map(str::to_string),
        enrichment,
        gemini_youtube,
        chat_id: message.chat.id.0,
        message_id: message.id.0 as i64,
        selection_message_id: selection_message.id.0 as i64,
        llm_invocation_id: audit_context.as_ref().map(|context| context.invocation_id),
        timestamp: now_unix_seconds(),
        command_timer: Some(timer),
        mode,
    };

    let timeout_bot = bot.clone();
    let timeout_state = state.clone();
    state.pending_q_requests.insert_with_timeout(
        request_key,
        pending_request,
        Duration::from_secs(CONFIG.limits.model_selection_timeout),
        move |request| async move {
            process_timed_out_q_request_with_default_model(&timeout_bot, &timeout_state, request)
                .await;
        },
    );

    Ok(())
}

pub async fn q_handler(
    bot: Bot,
    state: AppState,
    message: Message,
    query: Option<String>,
    rich: RichUpdate,
) -> Result<()> {
    q_handler_internal(
        bot,
        state,
        message,
        query,
        "q",
        QaCommandMode::Standard,
        rich,
    )
    .await
}

pub async fn qc_handler(
    bot: Bot,
    state: AppState,
    message: Message,
    query: Option<String>,
    rich: RichUpdate,
) -> Result<()> {
    q_handler_internal(
        bot,
        state,
        message,
        query,
        "qc",
        QaCommandMode::ChatContext,
        rich,
    )
    .await
}

pub async fn s_handler(
    bot: Bot,
    state: AppState,
    message: Message,
    query: Option<String>,
) -> Result<()> {
    let Some(user_id) = check_command_access_and_rate_limit(&bot, &message, "s").await else {
        return Ok(());
    };

    let query_text = query
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            message
                .reply_to_message()
                .filter(|reply| reply.chat.id == message.chat.id)
                .and_then(|reply| {
                    reply
                        .text()
                        .map(|value| value.to_string())
                        .or_else(|| reply.caption().map(|value| value.to_string()))
                })
        })
        .unwrap_or_default();
    if query_text.trim().is_empty() {
        reply_with_retry(
            &bot,
            message.chat.id,
            "Please provide a search query or reply to a message with /s.",
            Some(message.id),
            None,
            None,
        )
        .await?;
        return Ok(());
    }

    let username = message
        .from
        .as_ref()
        .map(|user| user.full_name())
        .unwrap_or_else(|| "Anonymous".to_string());
    let db_insert =
        build_q_command_insert(&message, user_id, &username, &query_text, &query_text, "s");
    if let Err(err) = state.db.queue_message_insert(db_insert).await {
        warn!("Failed to queue /s message insert: {err}");
    }

    if !state.db.is_search_ready() {
        reply_with_retry(
            &bot,
            message.chat.id,
            &chat_search_rebuilding_message("s"),
            Some(message.id),
            None,
            None,
        )
        .await?;
        return Ok(());
    }
    let audit_context = create_q_audit_context(&state, &message, "s").await;

    let mut snapshot = ModelCatalogSnapshot::load();
    let request_capabilities = ModelRequestCapabilities {
        require_tools: true,
        ..ModelRequestCapabilities::default()
    };
    let third_party_models_available_for_request = snapshot.has_available(request_capabilities);
    let must_use_default_model = should_use_default_model_without_selection(
        QaCommandMode::ChatSearch,
        request_capabilities,
        third_party_models_available_for_request,
        snapshot.count(),
        false,
    );
    let direct_model = if must_use_default_model {
        match snapshot.resolve_default(request_capabilities) {
            Ok(model) => Some((model, "default_text_model")),
            Err(err) => {
                reply_with_retry(
                    &bot,
                    message.chat.id,
                    &err.to_string(),
                    Some(message.id),
                    None,
                    None,
                )
                .await?;
                return Ok(());
            }
        }
    } else {
        let selectable_model_ids =
            selectable_model_ids_for_request(&snapshot, request_capabilities);
        if selectable_model_ids.is_empty() {
            reply_with_retry(
                &bot,
                message.chat.id,
                "No tool-capable AI model is available for /s. Enable Gemini or configure a ready third-party model with tools=true.",
                Some(message.id),
                None,
                None,
            )
            .await?;
            return Ok(());
        }
        if selectable_model_ids.len() == 1 {
            selectable_model_ids
                .into_iter()
                .next()
                .map(|model| (model, "single_selectable_model"))
        } else {
            None
        }
    };

    if let Some((selected_model, timer_detail)) = direct_model {
        let model = match QaModel::prepare(&selected_model, &mut snapshot, None).await {
            Ok(model) => model,
            Err(err) => {
                reply_with_retry(
                    &bot,
                    message.chat.id,
                    &err.to_string(),
                    Some(message.id),
                    None,
                    None,
                )
                .await?;
                return Ok(());
            }
        };
        let display_name = model.display_name(&snapshot, QaCommandMode::ChatSearch);
        let processing_message = reply_with_retry(
            &bot,
            message.chat.id,
            &format!("Searching this chat with {}...", display_name),
            Some(message.id),
            None,
            None,
        )
        .await?;
        let mut timer = start_command_timer("s", &message);
        let pending_request = build_chat_search_pending_request(
            &message,
            user_id,
            &query_text,
            processing_message.id.0 as i64,
            audit_context.as_ref(),
            None,
        );

        let result = process_request(&bot, &state, pending_request, &model, &snapshot, None).await;
        let status = if result.is_ok() { "success" } else { "error" };
        complete_command_timer(&mut timer, status, Some(timer_detail.to_string()));
        result?;
        return Ok(());
    }

    let keyboard = create_model_selection_keyboard(&snapshot, request_capabilities, false);
    let selection_message = crate::handlers::picker::send(
        &bot,
        &state,
        &message,
        "Please select which AI model to use for chat search:",
        None,
        keyboard,
    )
    .await?;
    let request_key = format!("{}_{}", message.chat.id.0, selection_message.id.0);
    let timer = start_command_timer("s", &message);
    let pending_request = build_chat_search_pending_request(
        &message,
        user_id,
        &query_text,
        selection_message.id.0 as i64,
        audit_context.as_ref(),
        Some(timer),
    );

    let timeout_bot = bot.clone();
    let timeout_state = state.clone();
    state.pending_q_requests.insert_with_timeout(
        request_key,
        pending_request,
        Duration::from_secs(CONFIG.limits.model_selection_timeout),
        move |request| async move {
            process_timed_out_q_request_with_default_model(&timeout_bot, &timeout_state, request)
                .await;
        },
    );

    Ok(())
}

pub async fn qq_handler(
    bot: Bot,
    state: AppState,
    message: Message,
    query: Option<String>,
    rich: RichUpdate,
) -> Result<()> {
    q_handler_internal(bot, state, message, query, "qq", QaCommandMode::Quick, rich).await
}
