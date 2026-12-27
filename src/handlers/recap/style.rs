//! Re-render an approved recap's artwork in curated styles without touching Telegraph.

use std::collections::HashSet;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{bail, Result};
use parking_lot::Mutex;
use teloxide::prelude::*;
use teloxide::types::{
    CallbackQueryId, FileId, InlineKeyboardButton, InlineKeyboardMarkup, InputFile,
    InputRichMessage, MaybeInaccessibleMessage, MessageId, ReplyParameters, ThreadId,
};
use teloxide::RequestError;
use tokio::time::timeout;

use super::delivery;
use crate::handlers::access::panel_open_limited;
use crate::handlers::responses::interactive::no_link_preview;
use crate::recaps::{CachedMedia, Content, Key, Report, Scope};
use crate::state::AppState;
use crate::utils::telegram::run_with_status_message;
use crate::utils::ttl_cache::TtlCache;

static CLAIMED_PICKERS: LazyLock<Mutex<TtlCache<(i64, i32), ()>>> =
    LazyLock::new(|| Mutex::new(TtlCache::new(Duration::from_secs(300), 512)));

fn claim_picker(chat_id: i64, picker_id: i32) -> bool {
    let mut claimed = CLAIMED_PICKERS.lock();
    if claimed.get(&(chat_id, picker_id)).is_some() {
        return false;
    }
    claimed.insert((chat_id, picker_id), ());
    true
}

const PRESERVE_MOTIFS_SUFFIX: &str = "Preserve all symbolic objects clearly visible in the composition. No text, no watermarks, no logos, no recognizable real faces.";
const NOT_OWNER_ALERT: &str = "这是别人的专属画卷，发送 /my2026 生成你自己的吧！";
const INVALID_ACTION_TEXT: &str = "这个按钮已失效，请重新打开画风选择。";
const NO_ART_BRIEF_TEXT: &str = "这份年鉴暂时没有可用于重绘的画面设定。";
const PICKER_PROMPT: &str = "选择要重绘的画风（已缓存的画风可直接秒开）：";
const ART_BUSY_TEXT: &str = "画师正在休息，请一分钟后再试（每小时共享额度有限）。";
const ART_FAILED_TEXT: &str = "未能生成该画风的画作，请稍后再试。";
const DELIVERY_FAILED_TEXT: &str = "未能确认画风画卷送达，请检查聊天记录后再试。";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StylePreset {
    pub id: &'static str,
    pub label: &'static str,
    pub prompt_suffix: &'static str,
}

pub(super) const STYLES: &[StylePreset] = &[
    StylePreset {
        id: "watercolor",
        label: "🎨 绘本水彩",
        prompt_suffix: "Style: warm hand-painted storybook watercolor and gouache on textured paper, gentle sunlit washes, cozy luminous highlights.",
    },
    StylePreset {
        id: "ukiyoe",
        label: "🌊 浮世绘版画",
        prompt_suffix: "Style: traditional Japanese ukiyo-e woodblock print on textured washi paper, rich Prussian indigo, vermilion and warm gold, crisp ink outlines.",
    },
    StylePreset {
        id: "ghibli",
        label: "🌿 治愈手绘动画",
        prompt_suffix: "Style: hand-painted Japanese anime background illustration, painterly clouds and warm golden hour light, nostalgic cozy atmosphere.",
    },
    StylePreset {
        id: "pixel",
        label: "👾 温暖像素画",
        prompt_suffix: "Style: detailed 16-bit cozy panoramic pixel art, warm amber lanterns and twilight dithering, crisp readable silhouettes.",
    },
];

pub(super) fn has_art_brief(content: &Content) -> bool {
    content
        .scene_core
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || !content.image_prompt.trim().is_empty()
}

pub(super) fn build_prompt(content: &Content, preset: &StylePreset) -> Option<String> {
    let base = content
        .scene_core
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let fallback = content.image_prompt.trim();
            (!fallback.is_empty()).then_some(fallback)
        })?;
    Some(format!(
        "{base} {} {PRESERVE_MOTIFS_SUFFIX}",
        preset.prompt_suffix
    ))
}

pub(super) fn switch_button(key: Key) -> InlineKeyboardButton {
    let data = match key.scope_kind {
        Scope::Group => "recap:sp:g".to_owned(),
        Scope::UserGroup => format!("recap:sp:ug:{}", key.user_id),
        Scope::UserPrivate => "recap:sp:up".to_owned(),
    };
    InlineKeyboardButton::callback("🎨 换一种画风", data)
}

fn style_callback_data(key: Key, style_id: &str) -> String {
    match key.scope_kind {
        Scope::Group => format!("recap:st:g:{style_id}"),
        Scope::UserGroup => format!("recap:st:ug:{}:{style_id}", key.user_id),
        Scope::UserPrivate => format!("recap:st:up:{style_id}"),
    }
}

fn parse_positive_id(raw: &str) -> Option<i64> {
    if raw.is_empty() || raw.starts_with('0') || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<i64>().ok().filter(|id| *id > 0)
}

fn parse_scope_key(chat_id: i64, caller: i64, rest: &str) -> Option<Key> {
    if rest == "g" {
        return (chat_id < 0).then(|| super::group(chat_id));
    }
    if rest == "up" {
        return (chat_id > 0 && chat_id == caller).then(|| super::personal(chat_id, caller));
    }
    let raw_uid = rest.strip_prefix("ug:")?;
    let uid = parse_positive_id(raw_uid)?;
    (chat_id < 0).then(|| super::personal(chat_id, uid))
}

pub(super) fn parse_picker_key(chat_id: i64, caller: i64, data: &str) -> Option<Key> {
    if caller <= 0 {
        return None;
    }
    let rest = data.strip_prefix("recap:sp:")?;
    parse_scope_key(chat_id, caller, rest)
}

pub(super) fn parse_style_selection(
    chat_id: i64,
    caller: i64,
    data: &str,
) -> Option<(Key, &'static StylePreset)> {
    if caller <= 0 {
        return None;
    }
    let rest = data.strip_prefix("recap:st:")?;
    let (scope_part, style_id) = rest.rsplit_once(':')?;
    let key = parse_scope_key(chat_id, caller, scope_part)?;
    let preset = STYLES.iter().find(|preset| preset.id == style_id)?;
    Some((key, preset))
}

fn picker_keyboard(key: Key, caller: i64, cached: &HashSet<String>) -> InlineKeyboardMarkup {
    let mut rows: Vec<Vec<InlineKeyboardButton>> = STYLES
        .chunks(2)
        .map(|pair| {
            pair.iter()
                .map(|preset| {
                    let label = if cached.contains(preset.id) {
                        format!("✨ {}", preset.label)
                    } else {
                        preset.label.to_owned()
                    };
                    InlineKeyboardButton::callback(label, style_callback_data(key, preset.id))
                })
                .collect()
        })
        .collect();
    rows.push(vec![InlineKeyboardButton::callback(
        "✖️ 关闭",
        format!("recap:close:{caller}"),
    )]);
    InlineKeyboardMarkup::new(rows)
}

struct Target<'a> {
    bot: &'a Bot,
    chat: ChatId,
    thread: Option<ThreadId>,
    reply_to: Option<MessageId>,
}

struct StyleJob<'a> {
    target: Target<'a>,
    state: &'a AppState,
    report: &'a Report,
    preset: &'static StylePreset,
    bot_id: u64,
    picker_id: MessageId,
}

enum CardOutcome {
    Delivered,
    InvalidPhoto,
    Unavailable,
}

enum UncachedOutcome {
    Delivered,
    Unavailable,
}

pub(super) async fn callback(bot: Bot, state: AppState, query: CallbackQuery) -> Result<()> {
    let caller = i64::try_from(query.from.id.0).unwrap_or_default();
    if query.from.is_bot || caller <= 0 {
        answer_query(&bot, query.id, None, false).await;
        return Ok(());
    }
    let (Some(MaybeInaccessibleMessage::Regular(msg)), Some(data)) = (query.message, query.data)
    else {
        answer_query(&bot, query.id, Some(INVALID_ACTION_TEXT), false).await;
        return Ok(());
    };
    let bot_id = u64::try_from(state.bot_user_id)?;
    let target = Target {
        bot: &bot,
        chat: msg.chat.id,
        thread: msg.thread_id.filter(|_| msg.is_topic_message),
        reply_to: msg.reply_to_message().map(|parent| parent.id),
    };

    if data.starts_with("recap:sp:") {
        return open_picker(&target, &state, query.id, caller, msg.id, &data, bot_id).await;
    }
    if data.starts_with("recap:st:") {
        let Some((key, preset)) = parse_style_selection(target.chat.0, caller, &data) else {
            answer_query(&bot, query.id, Some(INVALID_ACTION_TEXT), false).await;
            return Ok(());
        };
        if key.scope_kind == Scope::UserGroup && caller != key.user_id {
            answer_query(&bot, query.id, Some(NOT_OWNER_ALERT), true).await;
            return Ok(());
        }
        if !super::permitted(caller, key) {
            answer_query(&bot, query.id, Some(super::UNAVAILABLE), true).await;
            return Ok(());
        }
        let Some(report) = state.recaps.lookup(key).await? else {
            answer_query(&bot, query.id, Some(super::UNAVAILABLE), true).await;
            return Ok(());
        };
        if key.scope_kind == Scope::UserGroup && !report.content.group_public {
            answer_query(&bot, query.id, Some(super::UNAVAILABLE), true).await;
            return Ok(());
        }
        let Some(prompt) = build_prompt(&report.content, preset) else {
            answer_query(&bot, query.id, Some(NO_ART_BRIEF_TEXT), true).await;
            return Ok(());
        };
        if !claim_picker(target.chat.0, msg.id.0) {
            answer_query(
                &bot,
                query.id,
                Some("该画风选择已处理，请点击原画卷重新打开。"),
                false,
            )
            .await;
            return Ok(());
        }
        answer_query(
            &bot,
            query.id,
            Some(&format!("正在准备「{}」画风…", preset.label)),
            false,
        )
        .await;
        let job = StyleJob {
            target,
            state: &state,
            report: &report,
            preset,
            bot_id,
            picker_id: msg.id,
        };
        return apply_style(&job, caller, &prompt).await;
    }

    answer_query(&bot, query.id, Some(INVALID_ACTION_TEXT), false).await;
    Ok(())
}

async fn open_picker(
    target: &Target<'_>,
    state: &AppState,
    query_id: CallbackQueryId,
    caller: i64,
    source_id: MessageId,
    data: &str,
    bot_id: u64,
) -> Result<()> {
    let Some(key) = parse_picker_key(target.chat.0, caller, data) else {
        answer_query(target.bot, query_id, Some(INVALID_ACTION_TEXT), false).await;
        return Ok(());
    };
    if key.scope_kind == Scope::UserGroup && caller != key.user_id {
        answer_query(target.bot, query_id, Some(NOT_OWNER_ALERT), true).await;
        return Ok(());
    }
    if !super::permitted(caller, key) {
        answer_query(target.bot, query_id, Some(super::UNAVAILABLE), true).await;
        return Ok(());
    }
    if panel_open_limited(UserId(caller as u64)) {
        answer_query(
            target.bot,
            query_id,
            Some("操作太快啦，请稍候再试。"),
            false,
        )
        .await;
        return Ok(());
    }
    let Some(report) = state.recaps.lookup(key).await? else {
        answer_query(target.bot, query_id, Some(super::UNAVAILABLE), true).await;
        return Ok(());
    };
    if key.scope_kind == Scope::UserGroup && !report.content.group_public {
        answer_query(target.bot, query_id, Some(super::UNAVAILABLE), true).await;
        return Ok(());
    }
    if !has_art_brief(&report.content) {
        answer_query(target.bot, query_id, Some(NO_ART_BRIEF_TEXT), true).await;
        return Ok(());
    }
    let cached = state
        .recaps
        .cached_styles(&report, bot_id)
        .await
        .unwrap_or_default();
    answer_query(target.bot, query_id, None, false).await;
    let keyboard = picker_keyboard(key, caller, &cached);
    match target
        .text(
            state,
            &report,
            PICKER_PROMPT,
            Some(source_id),
            Some(keyboard),
        )
        .await
    {
        Ok(_) | Err(SendError::Withdrawn) => Ok(()),
        Err(SendError::Telegram(error)) => Err(error.into()),
    }
}

async fn apply_style(job: &StyleJob<'_>, caller: i64, prompt: &str) -> Result<()> {
    let _lock = job
        .state
        .recaps
        .lock_art(job.report.key, job.preset.id)
        .await;
    let mut skip_cache = false;
    for _attempt in 0..2 {
        if !job.state.recaps.current(job.report).await? {
            return super::notice(job.target.bot, job.target.chat, super::UNAVAILABLE).await;
        }
        let cached = if skip_cache {
            None
        } else {
            job.state
                .recaps
                .cached_style(job.report, job.bot_id, job.preset.id)
                .await?
        };
        if let Some(media) = cached {
            let cover = delivery::Cover {
                file: InputFile::file_id(FileId(media.file_id)),
                legend: media.legend,
                cached: true,
            };
            match send_style_card(job, &cover).await {
                Ok(CardOutcome::Delivered) => {
                    delete_picker(job.target.bot, job.target.chat, job.picker_id).await;
                    return Ok(());
                }
                Ok(CardOutcome::Unavailable) => {
                    return super::notice(job.target.bot, job.target.chat, super::UNAVAILABLE)
                        .await;
                }
                Ok(CardOutcome::InvalidPhoto) if !skip_cache => {
                    skip_cache = true;
                    continue;
                }
                Ok(CardOutcome::InvalidPhoto) | Err(_) => {
                    let _ =
                        super::notice(job.target.bot, job.target.chat, DELIVERY_FAILED_TEXT).await;
                    return Ok(());
                }
            }
        }
        return generate_and_deliver(job, caller, prompt).await;
    }
    Ok(())
}

async fn generate_and_deliver(job: &StyleJob<'_>, caller: i64, prompt: &str) -> Result<()> {
    if !delivery::reserve_art(caller) {
        return super::notice(job.target.bot, job.target.chat, ART_BUSY_TEXT).await;
    }
    let permit = job.state.acquire_heavy_command_permit().await;
    if !job.state.recaps.current(job.report).await? {
        drop(permit);
        return super::notice(job.target.bot, job.target.chat, super::UNAVAILABLE).await;
    }
    let status_text = format!("正在用「{}」重绘 2026 画卷…", job.preset.label);
    let status_id = match job
        .target
        .text(
            job.state,
            job.report,
            &status_text,
            Some(job.picker_id),
            None,
        )
        .await
    {
        Ok(msg) => msg.id,
        Err(SendError::Withdrawn) => {
            drop(permit);
            return super::notice(job.target.bot, job.target.chat, super::UNAVAILABLE).await;
        }
        Err(SendError::Telegram(error)) => return Err(error.into()),
    };
    let cover = run_with_status_message(
        job.target.bot,
        job.target.chat,
        status_id,
        ART_FAILED_TEXT,
        async {
            let _permit = permit;
            delivery::generate_with_prompt(prompt, &job.report.content.motifs)
                .await
                .ok_or_else(|| anyhow::anyhow!(ART_FAILED_TEXT))
        },
    )
    .await?;

    let outcome = run_with_status_message(
        job.target.bot,
        job.target.chat,
        status_id,
        DELIVERY_FAILED_TEXT,
        async {
            if !job.state.recaps.current(job.report).await? {
                return Ok(UncachedOutcome::Unavailable);
            }
            match send_style_card(job, &cover).await? {
                CardOutcome::Delivered => Ok(UncachedOutcome::Delivered),
                CardOutcome::Unavailable => Ok(UncachedOutcome::Unavailable),
                CardOutcome::InvalidPhoto => bail!(DELIVERY_FAILED_TEXT),
            }
        },
    )
    .await?;

    match outcome {
        UncachedOutcome::Delivered => {
            let _ = timeout(
                super::API_WAIT,
                job.target.bot.delete_message(job.target.chat, status_id),
            )
            .await;
            delete_picker(job.target.bot, job.target.chat, job.picker_id).await;
        }
        UncachedOutcome::Unavailable => {
            let _ = timeout(
                super::API_WAIT,
                job.target
                    .bot
                    .edit_message_text(job.target.chat, status_id)
                    .text(super::UNAVAILABLE),
            )
            .await;
        }
    }
    Ok(())
}

async fn send_style_card(job: &StyleJob<'_>, cover: &delivery::Cover) -> Result<CardOutcome> {
    let story = delivery::style_card(
        &job.report.content.title,
        job.preset.label,
        &job.report.content,
        cover,
    );
    match job.target.rich(job.state, job.report, story.rich).await {
        Ok(Some(message)) => {
            save_style(job, cover, &message).await;
            return Ok(CardOutcome::Delivered);
        }
        Err(SendError::Withdrawn) => return Ok(CardOutcome::Unavailable),
        Err(SendError::Telegram(error)) if delivery::invalid_photo(&error) => {
            return Ok(CardOutcome::InvalidPhoto);
        }
        Err(SendError::Telegram(error)) => return Err(error.into()),
        Ok(None) => {}
    }

    if !job.state.recaps.current(job.report).await? {
        return Ok(CardOutcome::Unavailable);
    }
    let photo = match job
        .target
        .photo(job.state, job.report, cover.file.clone())
        .await
    {
        Ok(message) => message,
        Err(SendError::Withdrawn) => return Ok(CardOutcome::Unavailable),
        Err(SendError::Telegram(error)) if delivery::invalid_photo(&error) => {
            return Ok(CardOutcome::InvalidPhoto);
        }
        Err(SendError::Telegram(error)) => return Err(error.into()),
    };
    save_style(job, cover, &photo).await;
    for (index, part) in delivery::chunks(&story.plain, delivery::PLAIN_FALLBACK_LIMIT)
        .into_iter()
        .enumerate()
    {
        if !job.state.recaps.current(job.report).await? {
            return Ok(CardOutcome::Unavailable);
        }
        let reply_to = (index == 0).then_some(job.target.reply_to).flatten();
        match job
            .target
            .text(job.state, job.report, part, reply_to, None)
            .await
        {
            Ok(_) => {}
            Err(SendError::Withdrawn) => return Ok(CardOutcome::Unavailable),
            Err(SendError::Telegram(error)) => return Err(error.into()),
        }
    }
    Ok(CardOutcome::Delivered)
}

async fn save_style(job: &StyleJob<'_>, cover: &delivery::Cover, message: &Message) {
    if cover.cached {
        return;
    }
    let Some(file_id) = delivery::photo_id(message) else {
        return;
    };
    let media = CachedMedia {
        file_id,
        legend: cover.legend.clone(),
    };
    if !matches!(job.state.recaps.current(job.report).await, Ok(true)) {
        return;
    }
    if job
        .state
        .recaps
        .cache_style(job.report, job.bot_id, job.preset.id, &media)
        .await
        .is_err()
    {
        tracing::warn!("Could not cache recap style media");
    }
}

async fn answer_query(bot: &Bot, query_id: CallbackQueryId, text: Option<&str>, alert: bool) {
    let mut request = bot.answer_callback_query(query_id);
    if let Some(text) = text {
        request = request.text(text.to_owned());
    }
    if alert {
        request = request.show_alert(true);
    }
    let _ = timeout(super::API_WAIT, request).await;
}

async fn delete_picker(bot: &Bot, chat: ChatId, message_id: MessageId) {
    let _ = timeout(super::API_WAIT, bot.delete_message(chat, message_id)).await;
}

enum SendError {
    Telegram(RequestError),
    Withdrawn,
}

impl Target<'_> {
    async fn rich(
        &self,
        state: &AppState,
        report: &Report,
        story: InputRichMessage,
    ) -> Result<Option<Message>, SendError> {
        let mut retries = 0;
        loop {
            if !matches!(state.recaps.current(report).await, Ok(true)) {
                return Err(SendError::Withdrawn);
            }
            let mut request = self
                .bot
                .send_rich_message(self.chat, story.clone())
                .protect_content(self.chat.0 > 0);
            if let Some(thread) = self.thread {
                request = request.message_thread_id(thread);
            }
            if let Some(reply_to) = self.reply_to {
                request = request
                    .reply_parameters(ReplyParameters::new(reply_to).allow_sending_without_reply());
            }
            match request.await {
                Ok(message) => return Ok(Some(message)),
                Err(error) if delivery::rejected_format(&error) => return Ok(None),
                Err(error) => {
                    let Some(delay) = delivery::safe_retry_delay(&error, retries) else {
                        return Err(SendError::Telegram(error));
                    };
                    retries += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }

    async fn photo(
        &self,
        state: &AppState,
        report: &Report,
        image: InputFile,
    ) -> Result<Message, SendError> {
        let mut retries = 0;
        loop {
            if !matches!(state.recaps.current(report).await, Ok(true)) {
                return Err(SendError::Withdrawn);
            }
            let mut request = self
                .bot
                .send_photo(self.chat, image.clone())
                .protect_content(self.chat.0 > 0);
            if let Some(thread) = self.thread {
                request = request.message_thread_id(thread);
            }
            if let Some(reply_to) = self.reply_to {
                request = request
                    .reply_parameters(ReplyParameters::new(reply_to).allow_sending_without_reply());
            }
            match request.await {
                Ok(message) => return Ok(message),
                Err(error) => {
                    let Some(delay) = delivery::safe_retry_delay(&error, retries) else {
                        return Err(SendError::Telegram(error));
                    };
                    retries += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }

    async fn text(
        &self,
        state: &AppState,
        report: &Report,
        text: &str,
        reply_to: Option<MessageId>,
        reply_markup: Option<InlineKeyboardMarkup>,
    ) -> Result<Message, SendError> {
        let mut retries = 0;
        loop {
            if !matches!(state.recaps.current(report).await, Ok(true)) {
                return Err(SendError::Withdrawn);
            }
            let mut request = self
                .bot
                .send_message(self.chat, text.to_owned())
                .protect_content(self.chat.0 > 0)
                .link_preview_options(no_link_preview());
            if let Some(thread) = self.thread {
                request = request.message_thread_id(thread);
            }
            if let Some(reply_to) = reply_to {
                request = request
                    .reply_parameters(ReplyParameters::new(reply_to).allow_sending_without_reply());
            }
            if let Some(markup) = reply_markup.clone() {
                request = request.reply_markup(markup);
            }
            match request.await {
                Ok(message) => return Ok(message),
                Err(error) => {
                    let Some(delay) = delivery::safe_retry_delay(&error, retries) else {
                        return Err(SendError::Telegram(error));
                    };
                    retries += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use serde_json::json;
    use sha2::{Digest, Sha256};
    use sqlx::{sqlite::SqliteConnectOptions, Connection, SqliteConnection};
    use teloxide::types::InlineKeyboardButtonKind;

    use super::*;
    use crate::recaps::{Motif, RecapStore};
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

    const PROTECT_TRUE: &[u8] = b"name=\"protect_content\"\r\n\r\ntrue\r\n";

    fn api(method: &str, result: serde_json::Value) -> ExpectedRequest {
        ExpectedRequest::new(
            "POST",
            &format!("/bot123:test/{method}"),
            response_with_status(
                200,
                json!({"ok": true, "result": result})
                    .to_string()
                    .into_bytes(),
            ),
        )
    }

    fn rich_result(chat_id: i64, file_id: &str) -> serde_json::Value {
        let chat = if chat_id < 0 {
            json!({"id": chat_id, "type": "group", "title": "Fixture"})
        } else {
            json!({"id": chat_id, "type": "private", "first_name": "Reader"})
        };
        json!({
            "message_id": 99,
            "date": 100,
            "chat": chat,
            "rich_message": {
                "blocks": [{
                    "type": "photo",
                    "photo": [{
                        "file_id": file_id,
                        "file_unique_id": "u1",
                        "width": 100,
                        "height": 100
                    }]
                }]
            }
        })
    }

    fn callback_query(
        chat_id: i64,
        caller: i64,
        data: &str,
        reply_to_id: Option<i64>,
    ) -> CallbackQuery {
        let chat = if chat_id < 0 {
            json!({"id": chat_id, "type": "group", "title": "Fixture"})
        } else {
            json!({"id": chat_id, "type": "private", "first_name": "Reader"})
        };
        let mut message = json!({
            "message_id": 55,
            "date": 100,
            "chat": chat,
            "text": PICKER_PROMPT
        });
        if let Some(parent_id) = reply_to_id {
            message["reply_to_message"] = json!({
                "message_id": parent_id,
                "date": 90,
                "chat": chat,
                "text": "original"
            });
        }
        serde_json::from_value(json!({
            "id": "tap",
            "from": {"id": caller, "is_bot": false, "first_name": "Reader"},
            "message": message,
            "chat_instance": "fixture",
            "data": data
        }))
        .unwrap()
    }

    fn button_data(button: &InlineKeyboardButton) -> &str {
        match &button.kind {
            InlineKeyboardButtonKind::CallbackData(data) => data.as_str(),
            _ => panic!("expected callback data button"),
        }
    }

    async fn publish_with_brief(root: &Path, id: &str, title: &str) {
        crate::recaps::tests::publish(root, id, title, None).await;
        let year = root.join("2026");
        let file = year.join(format!("{id}.sqlite"));
        let options = SqliteConnectOptions::new().filename(&file);
        let mut db = SqliteConnection::connect_with(&options).await.unwrap();
        let content = Content {
            title: title.into(),
            intro: "Opening".into(),
            cutoff: "Dec 24".into(),
            scene_core: Some("A wooden boat under glowing lanterns".into()),
            image_prompt: "Fallback prompt".into(),
            motifs: vec![Motif {
                object: "boat".into(),
                meaning: "journey".into(),
            }],
            ..Content::default()
        };
        sqlx::query("UPDATE reports SET content_json = ?")
            .bind(serde_json::to_string(&content).unwrap())
            .execute(&mut db)
            .await
            .unwrap();
        let ug_content = Content {
            group_public: true,
            ..content
        };
        sqlx::query("UPDATE reports SET content_json = ? WHERE scope_kind = 'user_group'")
            .bind(serde_json::to_string(&ug_content).unwrap())
            .execute(&mut db)
            .await
            .unwrap();
        db.close().await.unwrap();
        let sha256 = format!("{:x}", Sha256::digest(std::fs::read(&file).unwrap()));
        let pointer = json!({"edition_id": id, "sha256": sha256});
        std::fs::write(year.join("current.json"), pointer.to_string()).unwrap();
    }

    #[test]
    fn build_prompt_prefers_scene_core_falls_back_to_image_prompt_and_rejects_blank() {
        let preset = &STYLES[0];
        let with_core = Content {
            scene_core: Some("  Lantern boat at dusk  ".into()),
            image_prompt: "Fallback harbor scene".into(),
            ..Content::default()
        };
        assert!(has_art_brief(&with_core));
        let built = build_prompt(&with_core, preset).unwrap();
        assert!(built.starts_with("Lantern boat at dusk "));
        assert!(!built.contains("Fallback harbor scene"));
        assert!(built.contains(preset.prompt_suffix));
        assert!(built.contains(PRESERVE_MOTIFS_SUFFIX));

        let fallback = Content {
            scene_core: Some("   \n\t ".into()),
            image_prompt: "  Fallback harbor scene  ".into(),
            ..Content::default()
        };
        assert!(has_art_brief(&fallback));
        let built_fallback = build_prompt(&fallback, preset).unwrap();
        assert!(built_fallback.starts_with("Fallback harbor scene "));
        assert!(built_fallback.contains(preset.prompt_suffix));
        assert!(built_fallback.contains(PRESERVE_MOTIFS_SUFFIX));

        let none_core = Content {
            scene_core: None,
            image_prompt: "Fallback only".into(),
            ..Content::default()
        };
        assert!(has_art_brief(&none_core));
        assert!(build_prompt(&none_core, preset)
            .unwrap()
            .starts_with("Fallback only "));

        let blank = Content {
            scene_core: Some("   ".into()),
            image_prompt: "\n\t".into(),
            ..Content::default()
        };
        assert!(!has_art_brief(&blank));
        assert!(build_prompt(&blank, preset).is_none());
    }

    #[test]
    fn callback_data_roundtrips_within_limit_and_rejects_invalid_inputs() {
        let cases = [
            (super::super::group(-100), -100, 10),
            (super::super::personal(-100, 42), -100, 42),
            (super::super::personal(42, 42), 42, 42),
        ];
        for (key, chat_id, caller) in cases {
            let button = switch_button(key);
            let data = button_data(&button);
            assert!(data.len() <= 64, "picker data too long: {data}");
            assert_eq!(parse_picker_key(chat_id, caller, data), Some(key));
            for preset in STYLES {
                let select = style_callback_data(key, preset.id);
                assert!(select.len() <= 64, "select data too long: {select}");
                assert_eq!(
                    parse_style_selection(chat_id, caller, &select),
                    Some((key, preset))
                );
            }
        }

        let max_ug = super::super::personal(-100, i64::MAX);
        assert!(button_data(&switch_button(max_ug)).len() <= 64);
        for preset in STYLES {
            assert!(style_callback_data(max_ug, preset.id).len() <= 64);
        }
        assert!(format!("recap:close:{}", i64::MAX).len() <= 64);

        // Non-owner parsing returns the owner's UserGroup key so callback can show an alert.
        assert_eq!(
            parse_picker_key(-100, 99, "recap:sp:ug:42"),
            Some(super::super::personal(-100, 42))
        );
        assert_eq!(
            parse_style_selection(-100, 99, "recap:st:ug:42:pixel"),
            Some((super::super::personal(-100, 42), &STYLES[3]))
        );

        let bad_pickers = [
            (10, 10, "recap:sp:g"),
            (0, 10, "recap:sp:g"),
            (10, 10, "recap:sp:ug:10"),
            (-100, 10, "recap:sp:up"),
            (11, 10, "recap:sp:up"),
            (-100, 0, "recap:sp:g"),
            (-100, -1, "recap:sp:g"),
            (-100, 10, "recap:sp:ug:0"),
            (-100, 10, "recap:sp:ug:-1"),
            (-100, 10, "recap:sp:ug:+10"),
            (-100, 10, "recap:sp:ug:010"),
            (-100, 10, "recap:sp:ug:abc"),
            (-100, 10, "recap:sp:ug:99999999999999999999"),
            (-100, 10, "recap:sp:g:extra"),
            (-100, 10, "recap:sp:ug:10:extra"),
            (10, 10, "recap:sp:up:extra"),
            (-100, 10, "recap:other:g"),
        ];
        for (chat_id, caller, data) in bad_pickers {
            assert_eq!(
                parse_picker_key(chat_id, caller, data),
                None,
                "expected reject for ({chat_id}, {caller}, {data})"
            );
        }

        let bad_styles = [
            (10, 10, "recap:st:g:watercolor"),
            (10, 10, "recap:st:ug:10:watercolor"),
            (-100, 10, "recap:st:up:watercolor"),
            (11, 10, "recap:st:up:watercolor"),
            (-100, 0, "recap:st:g:watercolor"),
            (-100, 10, "recap:st:g:default"),
            (-100, 10, "recap:st:g:unknown"),
            (-100, 10, "recap:st:g:WATERCOLOR"),
            (-100, 10, "recap:st:g:"),
            (-100, 10, "recap:st:g:watercolor:extra"),
            (-100, 10, "recap:st:ug:10:ukiyoe:extra"),
            (10, 10, "recap:st:up:ghibli:"),
            (-100, 10, "recap:st:ug:0:pixel"),
            (-100, 10, "recap:st:ug:+10:pixel"),
            (-100, 10, "recap:st:ug:010:pixel"),
        ];
        for (chat_id, caller, data) in bad_styles {
            assert_eq!(
                parse_style_selection(chat_id, caller, data),
                None,
                "expected reject for ({chat_id}, {caller}, {data})"
            );
        }
    }

    #[tokio::test]
    async fn cached_dm_style_sends_protected_rich_card_and_deletes_picker() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("recap-style-dm").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = Arc::new(RecapStore::new(dir.path().to_owned()));
        publish_with_brief(dir.path(), "style1", "Local test").await;
        state.recaps.reload().await.unwrap();
        let key = super::super::personal(1, 1);
        let report = state.recaps.lookup(key).await.unwrap().unwrap();
        state
            .recaps
            .cache_style(
                &report,
                42,
                "ukiyoe",
                &CachedMedia {
                    file_id: "cached-ukiyoe-fid".into(),
                    legend: report.content.motifs.clone(),
                },
            )
            .await
            .unwrap();

        let server = TestServer::new(vec![
            api("AnswerCallbackQuery", json!(true))
                .with_body_fragment("正在准备「🌊 浮世绘版画」画风…".as_bytes()),
            api("SendRichMessage", rich_result(1, "cached-ukiyoe-fid"))
                .with_body_fragment(b"cached-ukiyoe-fid")
                .with_body_fragment("浮世绘版画".as_bytes())
                .with_body_fragment(b"Local test")
                .with_body_fragment(br#""message_id":12"#)
                .with_body_fragment(PROTECT_TRUE),
            api("DeleteMessage", json!(true)).with_body_fragment(br#""message_id":55"#),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        callback(
            bot,
            state.clone(),
            callback_query(1, 1, "recap:st:up:ukiyoe", Some(12)),
        )
        .await
        .unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn cached_group_style_omits_protect_content_true_and_deletes_picker() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("recap-style-group").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = Arc::new(RecapStore::new(dir.path().to_owned()));
        publish_with_brief(dir.path(), "style2", "Local test").await;
        state.recaps.reload().await.unwrap();
        let key = super::super::group(-1);
        let report = state.recaps.lookup(key).await.unwrap().unwrap();
        state
            .recaps
            .cache_style(
                &report,
                42,
                "watercolor",
                &CachedMedia {
                    file_id: "cached-watercolor-fid".into(),
                    legend: report.content.motifs.clone(),
                },
            )
            .await
            .unwrap();

        let server = TestServer::new(vec![
            api("AnswerCallbackQuery", json!(true))
                .with_body_fragment("正在准备「🎨 绘本水彩」画风…".as_bytes()),
            api("SendRichMessage", rich_result(-1, "cached-watercolor-fid"))
                .with_body_fragment(b"cached-watercolor-fid")
                .with_body_fragment("绘本水彩".as_bytes())
                .with_body_fragment(b"Local test")
                .with_response_from_body(|body| {
                    assert!(
                        !body.windows(PROTECT_TRUE.len()).any(|w| w == PROTECT_TRUE),
                        "group style card must not set protect_content=true"
                    );
                    response_with_status(
                        200,
                        json!({"ok": true, "result": rich_result(-1, "cached-watercolor-fid")})
                            .to_string()
                            .into_bytes(),
                    )
                }),
            api("DeleteMessage", json!(true)).with_body_fragment(br#""message_id":55"#),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        callback(
            bot,
            state.clone(),
            callback_query(-1, 10, "recap:st:g:watercolor", None),
        )
        .await
        .unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn non_owner_user_group_tap_receives_alert_without_delivery() {
        let state = AppState::new(
            crate::db::test_support::init_test_db("recap-style-owner").await,
            42,
            "fixture_bot".into(),
        );
        let server = TestServer::new(vec![api("AnswerCallbackQuery", json!(true))
            .with_body_fragment(NOT_OWNER_ALERT.as_bytes())
            .with_body_fragment(br#""show_alert":true"#)]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        callback(
            bot,
            state.clone(),
            callback_query(-1, 2, "recap:st:ug:1:pixel", None),
        )
        .await
        .unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn duplicate_style_picker_tap_is_rejected_without_second_delivery() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("recap-style-dedupe").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = Arc::new(RecapStore::new(dir.path().to_owned()));
        publish_with_brief(dir.path(), "style3", "Local test").await;
        state.recaps.reload().await.unwrap();
        let key = super::super::group(-99);
        let mut report_key = key;
        report_key.chat_id = -1;
        let report = state.recaps.lookup(report_key).await.unwrap().unwrap();
        state
            .recaps
            .cache_style(
                &report,
                42,
                "pixel",
                &CachedMedia {
                    file_id: "cached-pixel-fid".into(),
                    legend: report.content.motifs.clone(),
                },
            )
            .await
            .unwrap();

        let mut first = callback_query(-1, 10, "recap:st:g:pixel", None);
        if let Some(MaybeInaccessibleMessage::Regular(ref mut msg)) = first.message {
            msg.id = MessageId(88);
        }
        let second = first.clone();
        let server = TestServer::new(vec![
            api("AnswerCallbackQuery", json!(true))
                .with_body_fragment("正在准备「👾 温暖像素画」画风…".as_bytes()),
            api("SendRichMessage", rich_result(-1, "cached-pixel-fid"))
                .with_body_fragment(b"cached-pixel-fid"),
            api("DeleteMessage", json!(true)).with_body_fragment(br#""message_id":88"#),
            api("AnswerCallbackQuery", json!(true))
                .with_body_fragment("该画风选择已处理，请点击原画卷重新打开。".as_bytes()),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        callback(bot.clone(), state.clone(), first).await.unwrap();
        callback(bot, state.clone(), second).await.unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn unapproved_user_group_style_picker_and_render_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("recap-style-legacy").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = Arc::new(RecapStore::new(dir.path().to_owned()));
        crate::recaps::tests::publish_legacy_private_portraits(dir.path(), "leg1", "Legacy").await;
        state.recaps.reload().await.unwrap();
        let server = TestServer::new(vec![
            api("AnswerCallbackQuery", json!(true))
                .with_body_fragment(super::super::UNAVAILABLE.as_bytes())
                .with_body_fragment(br#""show_alert":true"#),
            api("AnswerCallbackQuery", json!(true))
                .with_body_fragment(super::super::UNAVAILABLE.as_bytes())
                .with_body_fragment(br#""show_alert":true"#),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        callback(
            bot.clone(),
            state.clone(),
            callback_query(-1, 1, "recap:sp:ug:1", None),
        )
        .await
        .unwrap();
        callback(
            bot,
            state.clone(),
            callback_query(-1, 1, "recap:st:ug:1:pixel", None),
        )
        .await
        .unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }
}
