use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Result};
use chrono::{Local, Utc};
use teloxide::prelude::*;
use teloxide::types::{InlineKeyboardButton, InlineKeyboardMarkup, MessageId, ReplyParameters};

use crate::handlers::access::check_codex_admin_access;
use crate::llm::openai_codex::{self, CodexInputModality, CodexModelVisibility, CodexRemoteModel};
use crate::llm::runtime_models;
use crate::state::{
    ActiveCodexLogin, AppState, PendingCodexModelRequest, PendingCodexReasoningRequest,
};
use crate::utils::text::truncate_with_ellipsis;
use crate::utils::timing::now_unix_seconds;
use tracing::warn;

pub const CODEX_MODEL_SELECT_CALLBACK_PREFIX: &str = "codex_model_select:";
pub const CODEX_MODEL_PAGE_CALLBACK_PREFIX: &str = "codex_model_page:";
pub const CODEX_REASONING_SELECT_CALLBACK_PREFIX: &str = "codex_reasoning_select:";
const CODEX_MODEL_PAGE_SIZE: usize = 8;
const CODEX_CALLBACK_INDEX_PREFIX: &str = "i:";
const TELEGRAM_CALLBACK_DATA_LIMIT: usize = 64;

fn request_key(chat_id: ChatId, message_id: MessageId) -> String {
    format!("{}_{}", chat_id.0, message_id.0)
}

fn format_login_message(verification_url: &str, user_code: &str) -> String {
    format!(
        "Open this URL in your browser and complete ChatGPT sign-in:\n{}\n\nEnter this one-time code (expires in 15 minutes):\n{}\n\nContinue only if you started this login in Codex. If a website or another person gave you this code, cancel.\n\nThe bot will keep polling in the background. When login finishes, it will send a follow-up message here.",
        verification_url, user_code
    )
}

fn login_request_matches_owner(login: &ActiveCodexLogin, admin_user_id: i64, chat_id: i64) -> bool {
    login.admin_user_id == admin_user_id && login.chat_id == chat_id
}

fn clear_matching_active_login(
    active: &mut Option<ActiveCodexLogin>,
    cancel_flag: &Arc<AtomicBool>,
) -> bool {
    if active
        .as_ref()
        .is_some_and(|entry| Arc::ptr_eq(&entry.cancel_flag, cancel_flag))
    {
        *active = None;
        true
    } else {
        false
    }
}

fn indexed_callback_data(prefix: &str, index: usize) -> String {
    let callback = format!("{prefix}{CODEX_CALLBACK_INDEX_PREFIX}{index}");
    debug_assert!(callback.len() <= TELEGRAM_CALLBACK_DATA_LIMIT);
    callback
}

fn model_selection_callback_data(index: usize) -> String {
    indexed_callback_data(CODEX_MODEL_SELECT_CALLBACK_PREFIX, index)
}

fn resolve_model_callback_token<'a>(
    token: &str,
    models: &'a [CodexRemoteModel],
) -> Option<&'a CodexRemoteModel> {
    let index = token
        .trim()
        .strip_prefix(CODEX_CALLBACK_INDEX_PREFIX)?
        .parse::<usize>()
        .ok()?;
    models.get(index)
}

fn reasoning_selection_callback_data(index: usize) -> String {
    indexed_callback_data(CODEX_REASONING_SELECT_CALLBACK_PREFIX, index)
}

fn current_account_id() -> Result<String> {
    runtime_models::current_codex_account_id()
        .ok_or_else(|| anyhow!("Codex auth token does not include a ChatGPT account id"))
}

async fn report_admin_failure(
    bot: &Bot,
    message: &Message,
    action: &str,
    error: &anyhow::Error,
) -> Result<()> {
    warn!("Codex admin action '{}' failed: {:#}", action, error);
    bot.send_message(
        message.chat.id,
        format!("Codex {action} failed. Check the bot logs and try again."),
    )
    .reply_parameters(ReplyParameters::new(message.id))
    .await?;
    Ok(())
}

fn filter_picker_models(mut models: Vec<CodexRemoteModel>) -> Vec<CodexRemoteModel> {
    models.retain(|model| model.visibility == CodexModelVisibility::List);
    models.sort_by_key(|model| model.priority);
    models
}

fn keyboard_model_label(model: &CodexRemoteModel) -> String {
    truncate_with_ellipsis(model.display_name.trim(), 28)
}

fn format_model_selection_confirmation(model: &CodexRemoteModel, runtime_alias: &str) -> String {
    let mut inputs = vec!["text"];
    if model.input_modalities.contains(&CodexInputModality::Image) {
        inputs.push("image");
    }
    if model.input_modalities.contains(&CodexInputModality::Audio) {
        inputs.push("audio");
    }
    let telegram_inputs = inputs.join(", ");
    format!(
        "Active Codex model updated.\n\nName: {}\nSlug: {}\nTelegram inputs: {telegram_inputs}\nRuntime alias: {runtime_alias}",
        model.display_name, model.slug,
    )
}

fn build_model_selection_text(models: &[CodexRemoteModel], page: usize) -> String {
    let total_pages = models.len().div_ceil(CODEX_MODEL_PAGE_SIZE).max(1);
    format!(
        "Select the active Codex model for the bot.\n\nVisible models: {}\nPage {}/{}",
        models.len(),
        page + 1,
        total_pages
    )
}

fn build_model_selection_keyboard(
    models: &[CodexRemoteModel],
    page: usize,
) -> InlineKeyboardMarkup {
    let total_pages = models.len().div_ceil(CODEX_MODEL_PAGE_SIZE).max(1);
    let start = page.saturating_mul(CODEX_MODEL_PAGE_SIZE);
    let end = (start + CODEX_MODEL_PAGE_SIZE).min(models.len());
    let page_models = &models[start..end];

    let mut rows = Vec::new();
    for (chunk_index, chunk) in page_models.chunks(2).enumerate() {
        let mut row = Vec::new();
        for (offset, model) in chunk.iter().enumerate() {
            let model_index = start + chunk_index * 2 + offset;
            row.push(InlineKeyboardButton::callback(
                keyboard_model_label(model),
                model_selection_callback_data(model_index),
            ));
        }
        rows.push(row);
    }

    if total_pages > 1 {
        let mut nav = Vec::new();
        if page > 0 {
            nav.push(InlineKeyboardButton::callback(
                "Prev",
                format!("{}{}", CODEX_MODEL_PAGE_CALLBACK_PREFIX, page - 1),
            ));
        }
        if page + 1 < total_pages {
            nav.push(InlineKeyboardButton::callback(
                "Next",
                format!("{}{}", CODEX_MODEL_PAGE_CALLBACK_PREFIX, page + 1),
            ));
        }
        if !nav.is_empty() {
            rows.push(nav);
        }
    }

    InlineKeyboardMarkup::new(rows)
}

fn build_reasoning_selection_text(
    display_name: &str,
    selected_level: Option<&str>,
    default_level: Option<&str>,
) -> String {
    let selected = selected_level.unwrap_or("backend default");
    let default = default_level.unwrap_or("unknown");
    format!(
        "Select the active Codex reasoning level.\n\nModel: {}\nSelected: {}\nModel default: {}",
        display_name, selected, default
    )
}

fn selectable_reasoning_levels(
    levels: &[openai_codex::CodexReasoningEffortOption],
) -> Vec<openai_codex::CodexReasoningEffortOption> {
    levels
        .iter()
        .filter(|option| !openai_codex::is_codex_ui_only_reasoning_effort(&option.effort))
        .cloned()
        .collect()
}

fn build_reasoning_selection_keyboard(
    supported_levels: &[openai_codex::CodexReasoningEffortOption],
    selected_level: Option<&str>,
    default_level: Option<&str>,
) -> InlineKeyboardMarkup {
    let mut rows = Vec::new();
    for (chunk_index, chunk) in supported_levels.chunks(2).enumerate() {
        let mut row = Vec::new();
        for (offset, level) in chunk.iter().enumerate() {
            let mut label = level.effort.clone();
            if selected_level == Some(level.effort.as_str()) {
                label.push_str(" *");
            } else if selected_level.is_none() && default_level == Some(level.effort.as_str()) {
                label.push_str(" (default)");
            }
            row.push(InlineKeyboardButton::callback(
                label,
                reasoning_selection_callback_data(chunk_index * 2 + offset),
            ));
        }
        rows.push(row);
    }
    rows.push(vec![InlineKeyboardButton::callback(
        "Use model default",
        format!("{}default", CODEX_REASONING_SELECT_CALLBACK_PREFIX),
    )]);
    InlineKeyboardMarkup::new(rows)
}

fn format_usage_percent(value: f64) -> String {
    let rounded = value.round();
    if (value - rounded).abs() < 0.05 {
        format!("{rounded:.0}%")
    } else {
        format!("{value:.1}%")
    }
}

fn format_usage_window_duration(limit_window_seconds: Option<i64>, fallback: &str) -> String {
    let Some(seconds) = limit_window_seconds else {
        return fallback.to_string();
    };
    if seconds % 86_400 == 0 {
        return format!("{}d", seconds / 86_400);
    }
    if seconds % 3_600 == 0 {
        return format!("{}h", seconds / 3_600);
    }
    if seconds % 60 == 0 {
        return format!("{}m", seconds / 60);
    }
    format!("{seconds}s")
}

fn format_usage_reset_at(reset_at: Option<i64>) -> String {
    reset_at
        .and_then(|timestamp| chrono::DateTime::<Utc>::from_timestamp(timestamp, 0))
        .map(|timestamp| {
            timestamp
                .with_timezone(&Local)
                .format("%Y-%m-%d %H:%M:%S %Z")
                .to_string()
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn append_usage_window(
    lines: &mut Vec<String>,
    label: &str,
    window: &openai_codex::CodexUsageWindow,
    fallback_duration: &str,
) {
    lines.push(format!(
        "{} ({}): {} used, resets {}",
        label,
        format_usage_window_duration(window.limit_window_seconds, fallback_duration),
        format_usage_percent(window.used_percent),
        format_usage_reset_at(window.reset_at)
    ));
}

fn build_usage_report(snapshot: &openai_codex::CodexUsageSnapshot) -> String {
    let mut lines = vec!["Codex usage".to_string()];

    if let Some(plan_type) = snapshot.plan_type.as_deref() {
        lines.push(format!("Plan: {plan_type}"));
    }

    if let Some(primary) = snapshot.primary.as_ref() {
        append_usage_window(&mut lines, "Primary window", primary, "5h");
    }
    if let Some(secondary) = snapshot.secondary.as_ref() {
        append_usage_window(&mut lines, "Secondary window", secondary, "weekly");
    }

    if let Some(credits) = snapshot.credits.as_ref() {
        let balance = credits.balance.as_deref().unwrap_or("unknown");
        lines.push(format!(
            "Credits: enabled={}, unlimited={}, balance={}",
            credits.has_credits, credits.unlimited, balance
        ));
    }

    if !snapshot.additional_limits.is_empty() {
        lines.push(String::new());
        lines.push("Additional limits:".to_string());
        for limit in &snapshot.additional_limits {
            lines.push(format!(
                "- {} ({})",
                limit.limit_name, limit.metered_feature
            ));
            if let Some(primary) = limit.primary.as_ref() {
                append_usage_window(&mut lines, "  primary", primary, "5h");
            }
            if let Some(secondary) = limit.secondary.as_ref() {
                append_usage_window(&mut lines, "  secondary", secondary, "weekly");
            }
        }
    }

    if lines.len() == 1 {
        lines.push("No Codex usage details were returned.".to_string());
    }

    lines.push(String::new());
    lines.push("Reference: https://chatgpt.com/codex/settings/usage".to_string());
    lines.join("\n")
}

/// Timeout fallback shared by the Codex model and reasoning pickers: clear
/// the keyboard and tell the admin to start over.
async fn expire_codex_selection_message(
    bot: Bot,
    chat_id: i64,
    selection_message_id: i64,
    text: &'static str,
) {
    let _ = bot
        .edit_message_text(ChatId(chat_id), MessageId(selection_message_id as i32))
        .text(text)
        .reply_markup(InlineKeyboardMarkup::new(
            Vec::<Vec<InlineKeyboardButton>>::new(),
        ))
        .await;
}

pub async fn codex_login_handler(bot: Bot, state: AppState, message: Message) -> Result<()> {
    if !check_codex_admin_access(&bot, &message, "codexlogin").await {
        return Ok(());
    }

    let admin_user_id = message
        .from
        .as_ref()
        .and_then(|user| i64::try_from(user.id.0).ok())
        .unwrap_or_default();

    let auth_flow_guard = state.codex_auth_flow_lock.lock().await;
    let existing_login = { state.active_codex_login.lock().clone() };
    if let Some(existing) = existing_login {
        let text = if login_request_matches_owner(&existing, admin_user_id, message.chat.id.0) {
            format_login_message(&existing.verification_url, &existing.user_code)
        } else {
            "A Codex login is already in progress. For security, its one-time code is only shown to the administrator who started it in the originating private chat."
                .to_string()
        };
        bot.send_message(message.chat.id, text)
            .reply_parameters(ReplyParameters::new(message.id))
            .await?;
        return Ok(());
    }

    let start = match openai_codex::request_device_code().await {
        Ok(start) => start,
        Err(err) => return report_admin_failure(&bot, &message, "login startup", &err).await,
    };
    let status_message = bot
        .send_message(
            message.chat.id,
            format_login_message(&start.verification_url, &start.user_code),
        )
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;

    let cancel_flag = Arc::new(AtomicBool::new(false));
    {
        let mut login = state.active_codex_login.lock();
        *login = Some(ActiveCodexLogin {
            admin_user_id,
            chat_id: message.chat.id.0,
            status_message_id: status_message.id.0 as i64,
            verification_url: start.verification_url.clone(),
            user_code: start.user_code.clone(),
            started_at: now_unix_seconds(),
            cancel_flag: cancel_flag.clone(),
        });
    }
    drop(auth_flow_guard);

    let bot_clone = bot.clone();
    let state_clone = state.clone();
    tokio::spawn(async move {
        let result = openai_codex::complete_device_code_login(&start, cancel_flag.clone()).await;

        {
            let mut active = state_clone.active_codex_login.lock();
            clear_matching_active_login(&mut active, &cancel_flag);
        }

        if cancel_flag.load(Ordering::SeqCst) {
            return;
        }

        match result {
            Ok(auth) => {
                runtime_models::reload_runtime_models();
                let plan_type = auth
                    .tokens
                    .as_ref()
                    .and_then(|tokens| tokens.plan_type.as_deref())
                    .unwrap_or("unknown");
                let _ = bot_clone
                    .send_message(
                        ChatId(message.chat.id.0),
                        format!(
                            "Codex ChatGPT login completed.\n\nPlan: {}\nNext step: run /codexmodel to choose the active Codex model.",
                            plan_type
                        ),
                    )
                    .await;
            }
            Err(err) => {
                warn!("Codex device-code login failed: {}", err);
                let _ = bot_clone
                    .send_message(
                        ChatId(message.chat.id.0),
                        "Codex login failed. Check the bot logs and try again.",
                    )
                    .await;
            }
        }
    });

    Ok(())
}

pub async fn codex_logout_handler(bot: Bot, state: AppState, message: Message) -> Result<()> {
    if !check_codex_admin_access(&bot, &message, "codexlogout").await {
        return Ok(());
    }

    let _auth_flow_guard = state.codex_auth_flow_lock.lock().await;
    if let Some(active) = state.active_codex_login.lock().take() {
        active.cancel_flag.store(true, Ordering::SeqCst);
    }

    let removed = match openai_codex::logout().await {
        Ok(removed) => removed,
        Err(err) => return report_admin_failure(&bot, &message, "logout", &err).await,
    };
    runtime_models::reload_runtime_models();
    let text = if removed {
        "Codex auth credentials were removed."
    } else {
        "Codex auth credentials were already absent."
    };
    bot.send_message(message.chat.id, text)
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;
    Ok(())
}

async fn require_codex_logged_in(bot: &Bot, message: &Message) -> bool {
    if openai_codex::is_auth_ready() {
        return true;
    }
    let _ = bot
        .send_message(
            message.chat.id,
            "Codex is not logged in yet. Run /codexlogin first.",
        )
        .reply_parameters(ReplyParameters::new(message.id))
        .await;
    false
}

pub async fn codex_model_handler(bot: Bot, state: AppState, message: Message) -> Result<()> {
    if !check_codex_admin_access(&bot, &message, "codexmodel").await
        || !require_codex_logged_in(&bot, &message).await
    {
        return Ok(());
    }

    let list = match openai_codex::fetch_models().await {
        Ok(list) => list,
        Err(err) => return report_admin_failure(&bot, &message, "model catalog fetch", &err).await,
    };
    let account_id = list.account_id.clone();
    let models = filter_picker_models(list.models);
    if models.is_empty() {
        bot.send_message(
            message.chat.id,
            "No picker-visible Codex models were returned for this account.",
        )
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;
        return Ok(());
    }

    let page = 0;
    let selection_message = crate::handlers::picker::send(
        &bot,
        &state,
        &message,
        &build_model_selection_text(&models, page),
        None,
        build_model_selection_keyboard(&models, page),
    )
    .await?;

    let admin_user_id = message
        .from
        .as_ref()
        .and_then(|user| i64::try_from(user.id.0).ok())
        .unwrap_or_default();
    let request_id = request_key(message.chat.id, selection_message.id);
    let timeout_bot = bot.clone();
    let timeout_state = state.clone();
    state.pending_codex_model_requests.insert_with_timeout(
        request_id,
        PendingCodexModelRequest {
            admin_user_id,
            account_id,
            chat_id: message.chat.id.0,
            selection_message_id: selection_message.id.0 as i64,
            timestamp: now_unix_seconds(),
            page,
            etag: list.etag,
            models,
        },
        Duration::from_secs(crate::config::CONFIG.limits.model_selection_timeout),
        move |pending| async move {
            crate::handlers::picker::close(&timeout_bot,&timeout_state,ChatId(pending.chat_id),MessageId(pending.selection_message_id as i32)).await;
            expire_codex_selection_message(
                timeout_bot,
                pending.chat_id,
                pending.selection_message_id,
                "Codex model selection timed out. Run /codexmodel again when you want to change it.",
            )
            .await;
        },
    );

    Ok(())
}

pub async fn codex_reasoning_handler(bot: Bot, state: AppState, message: Message) -> Result<()> {
    if !check_codex_admin_access(&bot, &message, "codexreasoning").await
        || !require_codex_logged_in(&bot, &message).await
    {
        return Ok(());
    }
    let account_id = match current_account_id() {
        Ok(account_id) => account_id,
        Err(err) => return report_admin_failure(&bot, &message, "reasoning selection", &err).await,
    };

    let Some(mut record) = runtime_models::selected_codex_model_record() else {
        bot.send_message(
            message.chat.id,
            "No Codex model is selected yet. Run /codexmodel first.",
        )
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;
        return Ok(());
    };

    if record.supported_reasoning_levels.is_empty() {
        let list = match openai_codex::fetch_models().await {
            Ok(list) => list,
            Err(err) => {
                return report_admin_failure(&bot, &message, "reasoning catalog refresh", &err)
                    .await;
            }
        };
        if list.account_id != account_id {
            bot.send_message(
                message.chat.id,
                "The active Codex account changed. Run /codexreasoning again.",
            )
            .reply_parameters(ReplyParameters::new(message.id))
            .await?;
            return Ok(());
        }
        let list_etag = list.etag;
        if let Some(model) = filter_picker_models(list.models)
            .into_iter()
            .find(|model| model.slug == record.slug)
        {
            record = match runtime_models::refresh_selected_codex_model_metadata(
                &model,
                list_etag,
                &account_id,
                &record.slug,
            )
            .await
            {
                Ok(record) => record,
                Err(err) => {
                    return report_admin_failure(&bot, &message, "reasoning catalog refresh", &err)
                        .await;
                }
            };
        }
    }

    let selectable_levels = selectable_reasoning_levels(&record.supported_reasoning_levels);
    if selectable_levels.is_empty() {
        bot.send_message(
            message.chat.id,
            "The selected Codex model does not advertise any configurable reasoning levels.",
        )
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;
        return Ok(());
    }

    let text = build_reasoning_selection_text(
        &record.display_name,
        record.selected_reasoning_level.as_deref(),
        record.default_reasoning_level.as_deref(),
    );
    let keyboard = build_reasoning_selection_keyboard(
        &selectable_levels,
        record.selected_reasoning_level.as_deref(),
        record.default_reasoning_level.as_deref(),
    );
    let selection_message =
        crate::handlers::picker::send(&bot, &state, &message, &text, None, keyboard).await?;

    let admin_user_id = message
        .from
        .as_ref()
        .and_then(|user| i64::try_from(user.id.0).ok())
        .unwrap_or_default();
    let request_id = request_key(message.chat.id, selection_message.id);
    let timeout_bot = bot.clone();
    let timeout_state = state.clone();
    state.pending_codex_reasoning_requests.insert_with_timeout(
        request_id,
        PendingCodexReasoningRequest {
            admin_user_id,
            account_id,
            model_slug: record.slug.clone(),
            chat_id: message.chat.id.0,
            selection_message_id: selection_message.id.0 as i64,
            timestamp: now_unix_seconds(),
            supported_levels: selectable_levels,
        },
        Duration::from_secs(crate::config::CONFIG.limits.model_selection_timeout),
        move |pending| async move {
            crate::handlers::picker::close(&timeout_bot,&timeout_state,ChatId(pending.chat_id),MessageId(pending.selection_message_id as i32)).await;
            expire_codex_selection_message(
                timeout_bot,
                pending.chat_id,
                pending.selection_message_id,
                "Codex reasoning selection timed out. Run /codexreasoning again when you want to change it.",
            )
            .await;
        },
    );

    Ok(())
}

pub async fn codex_usage_handler(bot: Bot, message: Message) -> Result<()> {
    if !check_codex_admin_access(&bot, &message, "codexusage").await
        || !require_codex_logged_in(&bot, &message).await
    {
        return Ok(());
    }

    let snapshot = match openai_codex::fetch_usage_snapshot().await {
        Ok(snapshot) => snapshot,
        Err(err) => return report_admin_failure(&bot, &message, "usage fetch", &err).await,
    };
    // The usage report doubles as the manual override for the quota hold.
    let account_id = runtime_models::current_codex_account_id();
    let reconciliation =
        crate::llm::codex_quota::reconcile_with_usage(&snapshot, account_id.as_deref());
    let mut report = build_usage_report(&snapshot);
    if let Some(line) = reconciliation.report_line() {
        report.push_str("\n\n");
        report.push_str(&line);
    }
    bot.send_message(message.chat.id, report)
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;
    Ok(())
}

pub async fn codex_admin_callback(bot: Bot, state: AppState, query: CallbackQuery) -> Result<()> {
    let Some(data) = query.data.as_deref() else {
        return Ok(());
    };
    if !data.starts_with(CODEX_MODEL_SELECT_CALLBACK_PREFIX)
        && !data.starts_with(CODEX_MODEL_PAGE_CALLBACK_PREFIX)
        && !data.starts_with(CODEX_REASONING_SELECT_CALLBACK_PREFIX)
    {
        return Ok(());
    }

    let _ = bot.answer_callback_query(query.id.clone()).await;
    let Some(message) = query.message.clone() else {
        return Ok(());
    };
    let request_id = request_key(message.chat().id, message.id());
    let query_user_id = i64::try_from(query.from.id.0).unwrap_or_default();
    let callback_account_id = runtime_models::current_codex_account_id();

    if data.starts_with(CODEX_REASONING_SELECT_CALLBACK_PREFIX) {
        enum ReasoningAction {
            Expired,
            Ignore,
            Apply {
                level: Option<String>,
                display_name: Option<String>,
                account_id: String,
                model_slug: String,
            },
        }

        let action = {
            let mut pending_map = state.pending_codex_reasoning_requests.entry(&request_id);
            match pending_map.get() {
                None => ReasoningAction::Expired,
                Some(pending) if pending.admin_user_id != query_user_id => ReasoningAction::Ignore,
                Some(pending)
                    if callback_account_id.as_deref() != Some(pending.account_id.as_str()) =>
                {
                    pending_map.take();
                    ReasoningAction::Expired
                }
                Some(pending)
                    if now_unix_seconds() - pending.timestamp
                        > crate::config::CONFIG.limits.model_selection_timeout as i64 =>
                {
                    pending_map.take();
                    ReasoningAction::Expired
                }
                Some(pending) => {
                    let raw = data
                        .strip_prefix(CODEX_REASONING_SELECT_CALLBACK_PREFIX)
                        .unwrap_or_default();
                    let level = if raw == "default" {
                        None
                    } else {
                        let index = raw
                            .strip_prefix(CODEX_CALLBACK_INDEX_PREFIX)
                            .and_then(|value| value.parse::<usize>().ok());
                        let Some(level) =
                            index.and_then(|index| pending.supported_levels.get(index))
                        else {
                            return Err(anyhow!("invalid Codex reasoning selection"));
                        };
                        Some(level.effort.clone())
                    };
                    let selected_level = level.clone();
                    let account_id = pending.account_id.clone();
                    let model_slug = pending.model_slug.clone();
                    let display_name = runtime_models::selected_codex_model_record()
                        .map(|record| record.display_name);
                    pending_map.take();
                    ReasoningAction::Apply {
                        level: selected_level,
                        display_name,
                        account_id,
                        model_slug,
                    }
                }
            }
        };

        if !matches!(action, ReasoningAction::Ignore) {
            crate::handlers::picker::close(&bot, &state, message.chat().id, message.id()).await;
        }
        match action {
            ReasoningAction::Expired => {
                bot.edit_message_text(message.chat().id, message.id())
                    .text("This Codex reasoning request has expired.")
                    .reply_markup(InlineKeyboardMarkup::new(
                        Vec::<Vec<InlineKeyboardButton>>::new(),
                    ))
                    .await?;
            }
            ReasoningAction::Ignore => {}
            ReasoningAction::Apply {
                level,
                display_name,
                account_id,
                model_slug,
            } => {
                let updated = match runtime_models::save_selected_codex_reasoning_level(
                    level.clone(),
                    &account_id,
                    &model_slug,
                )
                .await
                {
                    Ok(updated) => updated,
                    Err(err) => {
                        warn!("Failed to save Codex reasoning selection: {:#}", err);
                        bot.edit_message_text(message.chat().id, message.id())
                            .text(
                                "Codex reasoning update failed. Check the bot logs and try again.",
                            )
                            .reply_markup(InlineKeyboardMarkup::new(
                                Vec::<Vec<InlineKeyboardButton>>::new(),
                            ))
                            .await?;
                        return Ok(());
                    }
                };
                let effective = level
                    .clone()
                    .or_else(|| updated.default_reasoning_level.clone())
                    .unwrap_or_else(|| "backend default".to_string());
                bot.edit_message_text(message.chat().id, message.id()).text(format!(
                        "Codex reasoning updated.\n\nModel: {}\nSelected reasoning: {}\nSaved override: {}",
                        display_name.unwrap_or(updated.display_name),
                        effective,
                        level.unwrap_or_else(|| "none (use model default)".to_string())
                    ))
                .reply_markup(InlineKeyboardMarkup::new(
                    Vec::<Vec<InlineKeyboardButton>>::new(),
                ))
                .await?;
            }
        }

        return Ok(());
    }

    enum CallbackAction {
        Expired,
        Ignore,
        ShowPage {
            text: String,
            keyboard: InlineKeyboardMarkup,
        },
        SelectModel {
            model: CodexRemoteModel,
            etag: Option<String>,
            account_id: String,
        },
    }

    let action = {
        let mut pending_map = state.pending_codex_model_requests.entry(&request_id);
        match pending_map.get_mut() {
            None => CallbackAction::Expired,
            Some(pending) => {
                if pending.admin_user_id != query_user_id {
                    CallbackAction::Ignore
                } else if callback_account_id.as_deref() != Some(pending.account_id.as_str())
                    || now_unix_seconds() - pending.timestamp
                        > crate::config::CONFIG.limits.model_selection_timeout as i64
                {
                    pending_map.take();
                    CallbackAction::Expired
                } else if let Some(page_raw) = data.strip_prefix(CODEX_MODEL_PAGE_CALLBACK_PREFIX) {
                    let page = page_raw.parse::<usize>().unwrap_or(0);
                    pending.page = page.min(
                        pending
                            .models
                            .len()
                            .div_ceil(CODEX_MODEL_PAGE_SIZE)
                            .saturating_sub(1),
                    );
                    CallbackAction::ShowPage {
                        text: build_model_selection_text(&pending.models, pending.page),
                        keyboard: build_model_selection_keyboard(&pending.models, pending.page),
                    }
                } else {
                    let Some(token) = data.strip_prefix(CODEX_MODEL_SELECT_CALLBACK_PREFIX) else {
                        return Err(anyhow!("invalid Codex model callback payload"));
                    };
                    let Some(model) = resolve_model_callback_token(token, &pending.models).cloned()
                    else {
                        pending_map.take();
                        return Ok(());
                    };
                    let etag = pending.etag.clone();
                    let account_id = pending.account_id.clone();
                    pending_map.take();
                    CallbackAction::SelectModel {
                        model,
                        etag,
                        account_id,
                    }
                }
            }
        }
    };

    if matches!(
        action,
        CallbackAction::Expired | CallbackAction::SelectModel { .. }
    ) {
        crate::handlers::picker::close(&bot, &state, message.chat().id, message.id()).await;
    }
    match action {
        CallbackAction::Expired => {
            bot.edit_message_text(message.chat().id, message.id())
                .text("This Codex model request has expired.")
                .reply_markup(InlineKeyboardMarkup::new(
                    Vec::<Vec<InlineKeyboardButton>>::new(),
                ))
                .await?;
        }
        CallbackAction::Ignore => {}
        CallbackAction::ShowPage { text, keyboard } => {
            crate::handlers::picker::update(
                &bot,
                &state,
                message.chat().id,
                message.id(),
                text,
                keyboard,
            )
            .await?;
        }
        CallbackAction::SelectModel {
            model,
            etag,
            account_id,
        } => {
            if runtime_models::current_codex_account_id().as_deref() != Some(account_id.as_str()) {
                bot.edit_message_text(message.chat().id, message.id())
                    .text(
                        "This Codex model request has expired because the active account changed.",
                    )
                    .reply_markup(InlineKeyboardMarkup::new(
                        Vec::<Vec<InlineKeyboardButton>>::new(),
                    ))
                    .await?;
                return Ok(());
            }
            let config =
                match runtime_models::save_codex_model_selection(&model, etag, &account_id).await {
                    Ok((_record, config)) => config,
                    Err(err) => {
                        warn!("Failed to save Codex model selection: {:#}", err);
                        bot.edit_message_text(message.chat().id, message.id())
                            .text("Codex model update failed. Check the bot logs and try again.")
                            .reply_markup(InlineKeyboardMarkup::new(
                                Vec::<Vec<InlineKeyboardButton>>::new(),
                            ))
                            .await?;
                        return Ok(());
                    }
                };
            bot.edit_message_text(message.chat().id, message.id())
                .text(format_model_selection_confirmation(&model, &config.id))
                .reply_markup(InlineKeyboardMarkup::new(
                    Vec::<Vec<InlineKeyboardButton>>::new(),
                ))
                .await?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::openai_codex::CodexWebSearchToolType;
    use teloxide::types::InlineKeyboardButtonKind;

    fn remote_model(slug: &str) -> CodexRemoteModel {
        CodexRemoteModel {
            slug: slug.to_string(),
            display_name: "Test model".to_string(),
            description: None,
            default_reasoning_level: None,
            multi_agent_reasoning_effort: None,
            supported_reasoning_levels: vec![],
            visibility: CodexModelVisibility::List,
            supported_in_api: true,
            priority: 1,
            web_search_tool_type: CodexWebSearchToolType::Text,
            input_modalities: vec![CodexInputModality::Text],
            supports_search_tool: false,
            use_responses_lite: false,
        }
    }

    #[test]
    fn model_selection_confirmation_shows_audio_when_advertised() {
        let mut model = remote_model("gpt-6.2-sol");
        model.input_modalities.push(CodexInputModality::Image);
        let alias = "openai-codex:selected";
        let without_audio = format_model_selection_confirmation(&model, alias);
        assert!(without_audio.contains("Telegram inputs: text, image\nRuntime alias:"));
        assert!(!without_audio.contains("Catalog also advertises: audio"));

        model.input_modalities.push(CodexInputModality::Audio);
        let with_audio = format_model_selection_confirmation(&model, alias);
        assert!(with_audio.contains("Telegram inputs: text, image, audio\nRuntime alias:"));
        assert!(!with_audio.contains("Catalog also advertises: audio"));

        let mut text_and_audio = remote_model("gpt-6.3-astra");
        text_and_audio
            .input_modalities
            .push(CodexInputModality::Audio);
        let without_image = format_model_selection_confirmation(&text_and_audio, alias);
        assert!(without_image.contains("Telegram inputs: text, audio\nRuntime alias:"));
        assert!(!without_image.contains("Catalog also advertises: audio"));
    }

    #[test]
    fn selectable_reasoning_levels_filters_codex_ui_only_aliases() {
        let levels = [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
            "ultra",
            "persistent",
        ]
        .into_iter()
        .map(|effort| openai_codex::CodexReasoningEffortOption {
            effort: effort.to_string(),
            description: effort.to_string(),
        })
        .collect::<Vec<_>>();

        let filtered = selectable_reasoning_levels(&levels)
            .into_iter()
            .map(|option| option.effort)
            .collect::<Vec<_>>();

        assert_eq!(filtered, vec!["low", "medium", "high", "xhigh", "max"]);
    }

    #[test]
    fn login_prompt_includes_phishing_warning() {
        let prompt = format_login_message("https://example.com/device", "ABCD-EFGH");

        assert!(prompt.contains(
            "Continue only if you started this login in Codex. If a website or another person gave you this code, cancel."
        ));
    }

    #[test]
    fn active_login_code_is_bound_to_initiating_user_and_chat() {
        let login = ActiveCodexLogin {
            admin_user_id: 42,
            chat_id: 42,
            status_message_id: 10,
            verification_url: "https://example.com/device".to_string(),
            user_code: "ABCD-EFGH".to_string(),
            started_at: 0,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        };

        assert!(login_request_matches_owner(&login, 42, 42));
        assert!(!login_request_matches_owner(&login, 7, 42));
        assert!(!login_request_matches_owner(&login, 42, 7));
    }

    #[test]
    fn stale_login_completion_cannot_clear_a_new_login() {
        let stale_flag = Arc::new(AtomicBool::new(false));
        let current_flag = Arc::new(AtomicBool::new(false));
        let mut active = Some(ActiveCodexLogin {
            admin_user_id: 42,
            chat_id: 42,
            status_message_id: 11,
            verification_url: "https://example.com/device".to_string(),
            user_code: "NEW-CODE".to_string(),
            started_at: 1,
            cancel_flag: current_flag.clone(),
        });

        assert!(!clear_matching_active_login(&mut active, &stale_flag));
        assert!(active.is_some());
        assert!(clear_matching_active_login(&mut active, &current_flag));
        assert!(active.is_none());
    }

    #[test]
    fn model_callback_indices_are_bounded_and_unambiguous() {
        let first = remote_model(&format!("remote-model-{}", "x".repeat(80)));
        let second = remote_model("m:reserved-looking-slug");
        let models = vec![first.clone(), second.clone()];

        let callback = model_selection_callback_data(1);
        let token = callback
            .strip_prefix(CODEX_MODEL_SELECT_CALLBACK_PREFIX)
            .unwrap();

        assert!(callback.len() <= TELEGRAM_CALLBACK_DATA_LIMIT);
        assert_eq!(token, "i:1");
        assert_eq!(
            resolve_model_callback_token(token, &models).map(|model| model.slug.as_str()),
            Some(second.slug.as_str())
        );
        assert!(resolve_model_callback_token("m:reserved-looking-slug", &models).is_none());
    }

    #[test]
    fn reasoning_callbacks_stay_bounded_for_long_remote_efforts() {
        let levels = vec![openai_codex::CodexReasoningEffortOption {
            effort: "reasoning-".repeat(20),
            description: "Long remote value".to_string(),
        }];
        let keyboard = build_reasoning_selection_keyboard(&levels, None, None);
        let callbacks = keyboard
            .inline_keyboard
            .iter()
            .flatten()
            .filter_map(|button| match &button.kind {
                InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();

        assert_eq!(callbacks[0], "codex_reasoning_select:i:0");
        assert!(callbacks
            .iter()
            .all(|callback| callback.len() <= TELEGRAM_CALLBACK_DATA_LIMIT));
    }
}
