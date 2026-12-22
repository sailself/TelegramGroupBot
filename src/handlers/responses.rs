use std::fmt::Write as _;

use anyhow::Result;
use teloxide::prelude::*;
use teloxide::types::{InlineKeyboardMarkup, MessageId, ParseMode, ReplyParameters, ThreadId};
use teloxide::{ApiError, RequestError};
use tracing::{error, warn};

use crate::config::CONFIG;
use crate::db::database::build_message_insert;
use crate::db::models::MessageInsert;
use crate::db::search::derive_search_provenance;
use crate::handlers::content::create_telegraph_answer;
use crate::state::AppState;
use crate::utils::markdown::{
    markdown_plain_text_metrics, markdown_to_plain_text, markdown_to_telegram_html,
};
use crate::utils::telegram::{retry_after_only, retry_telegram};
use crate::utils::text::{push_escaped_html, truncate_to_chars};

pub(crate) mod interactive;
mod rich;
mod sections;

/// Edit a message, retrying only transient Telegram failures. Permanent
/// rejections (bad markup, unmodified text) surface immediately so callers
/// can fall back to plain text without a multi-second retry delay.
async fn edit_text_with_retry(
    bot: &Bot,
    chat_id: ChatId,
    message_id: MessageId,
    text: &str,
    parse_mode: Option<ParseMode>,
    keyboard: Option<&InlineKeyboardMarkup>,
) -> Result<()> {
    let result = retry_telegram("edit_message_text", || {
        let request = bot
            .edit_message_text(chat_id, message_id)
            .text(text.to_string());
        let request = match keyboard {
            Some(keyboard) => request.reply_markup(keyboard.clone()),
            None => request,
        };
        match parse_mode {
            Some(mode) => request.parse_mode(mode),
            None => request,
        }
    })
    .await;
    accept_unchanged(result)
}

/// Offsets refer to the original UTF-8 Markdown, excluding navigation hints,
/// infographic links and the quick-search footer from foldable content.
#[derive(Clone, Copy)]
enum Folding {
    None,
    Factcheck,
    Digest { start: usize, end: usize },
    Adaptive { end: usize, max_chars: usize },
}

struct TelegraphFallback {
    url: String,
    lead: &'static str,
    followup_html: Option<&'static str>,
}

/// Original content, formatted only at the destination.
pub struct ResponseContent {
    pub markdown: String,
    pub model_label: Option<String>,
    notice: Option<String>,
    rich_enabled: bool,
    folding: Folding,
    telegraph_fallback: Option<TelegraphFallback>,
}
impl ResponseContent {
    pub fn new(markdown: impl Into<String>) -> Self {
        Self {
            markdown: markdown.into(),
            model_label: None,
            notice: None,
            rich_enabled: true,
            folding: Folding::None,
            telegraph_fallback: None,
        }
    }
    pub fn with_model(mut self, label: impl Into<String>) -> Self {
        self.model_label = Some(label.into());
        self
    }
    pub(crate) fn with_notice(mut self, notice: Option<String>) -> Self {
        self.notice = notice;
        self
    }
    /// Reuse an already-published Telegraph page if Telegram cannot show the report.
    pub(crate) fn with_telegraph_fallback(
        mut self,
        url: impl Into<String>,
        lead: &'static str,
        followup_html: Option<&'static str>,
    ) -> Self {
        self.telegraph_fallback = Some(TelegraphFallback {
            url: url.into(),
            lead,
            followup_html,
        });
        self
    }

    pub(crate) fn with_qa_delivery(mut self, enabled: bool, end: usize, max_chars: usize) -> Self {
        self.rich_enabled = enabled;
        self.folding = Folding::Adaptive { end, max_chars };
        self
    }

    pub(crate) fn with_factcheck_folding(mut self) -> Self {
        self.folding = Folding::Factcheck;
        self
    }

    pub(crate) fn with_digest_folding(mut self, detail_range: std::ops::Range<usize>) -> Self {
        if self
            .markdown
            .get(detail_range.clone())
            .is_some_and(|body| !body.trim().is_empty())
        {
            self.folding = Folding::Digest {
                start: detail_range.start,
                end: detail_range.end,
            };
        }
        self
    }

    /// Try the original rich document after a rejected details block, before
    /// downgrading to regular messages. Render it lazily only if needed.
    fn rich_variants(
        &self,
        overflow: bool,
    ) -> impl Iterator<Item = teloxide::types::InputRichMessage> + '_ {
        let adaptive_fold = match self.folding {
            Folding::Adaptive { max_chars, .. } if self.rich_enabled => {
                self.exceeds_visible_limits(max_chars)
            }
            _ => false,
        };
        self.rich_variants_for(overflow, adaptive_fold)
    }

    fn rich_variants_for(
        &self,
        overflow: bool,
        adaptive_fold: bool,
    ) -> impl Iterator<Item = teloxide::types::InputRichMessage> + '_ {
        let first = if self.rich_enabled {
            rich::render_with_policy(self, overflow, adaptive_fold)
        } else {
            None
        };
        let folded = first.as_ref().is_some_and(|rendered| rendered.folded);
        first.map(|rendered| rendered.message).into_iter().chain(
            folded
                .then_some(self)
                .into_iter()
                .filter_map(|response| rich::render_unfolded(response, true)),
        )
    }

    fn visible_plain_text_counts(&self, stop_chars: usize, stop_lines: usize) -> (usize, usize) {
        let mut fixed_chars = 0usize;
        let mut fixed_newlines = 0usize;
        if let Some(notice) = &self.notice {
            fixed_chars += notice.chars().count() + 2;
            fixed_newlines += notice.bytes().filter(|&b| b == b'\n').count() + 2;
        }
        if let Some(label) = &self.model_label {
            fixed_chars += 9 + label.chars().count();
            fixed_newlines += 2 + label.bytes().filter(|&b| b == b'\n').count();
            let extra = usize::from(!label.ends_with('\n'));
            let min_lines = fixed_newlines + extra;
            if fixed_chars > stop_chars || min_lines > stop_lines {
                return (fixed_chars, min_lines);
            }
            let body = markdown_plain_text_metrics(
                &self.markdown,
                stop_chars - fixed_chars,
                (stop_lines + 1).saturating_sub(min_lines),
            );
            let lines = if body.chars == 0 {
                min_lines
            } else {
                fixed_newlines + (body.lines - 1) + extra
            };
            return (fixed_chars + body.chars, lines);
        }
        if self.notice.is_some() {
            if fixed_chars > stop_chars || fixed_newlines > stop_lines {
                return (fixed_chars, fixed_newlines);
            }
            let body = markdown_plain_text_metrics(
                &self.markdown,
                stop_chars - fixed_chars,
                stop_lines - fixed_newlines,
            );
            return (fixed_chars + body.chars, fixed_newlines + body.lines);
        }
        let body = markdown_plain_text_metrics(&self.markdown, stop_chars, stop_lines);
        (body.chars, body.lines)
    }

    pub(super) fn exceeds_visible_limits(&self, max_chars: usize) -> bool {
        let (chars, lines) = self.visible_plain_text_counts(max_chars, OVERFLOW_LINE_LIMIT);
        lines > OVERFLOW_LINE_LIMIT || chars > max_chars
    }

    fn delivery_limits(&self, overflow_max_chars: usize) -> (bool, bool) {
        let fold_max_chars = match self.folding {
            Folding::Adaptive { max_chars, .. } if self.rich_enabled => Some(max_chars),
            _ => None,
        };
        let stop_chars =
            fold_max_chars.map_or(overflow_max_chars, |fold| overflow_max_chars.max(fold));
        let (chars, lines) = self.visible_plain_text_counts(stop_chars, OVERFLOW_LINE_LIMIT);
        let overflow = lines > OVERFLOW_LINE_LIMIT || chars > overflow_max_chars;
        let adaptive_fold =
            fold_max_chars.is_some_and(|fold| lines > OVERFLOW_LINE_LIMIT || chars > fold);
        (overflow, adaptive_fold)
    }

    fn plain_text(&self, include_link_destinations: bool) -> String {
        let mut rendered = markdown_to_plain_text(&self.markdown, include_link_destinations);
        match (&self.notice, &self.model_label) {
            (None, None) => rendered,
            (None, Some(label)) => {
                let _ = write!(rendered, "\n\nModel: {label}");
                rendered
            }
            (Some(notice), label) => {
                let extra = notice.len() + 2 + label.as_ref().map_or(0, |l| l.len() + 9);
                let mut out = String::with_capacity(rendered.len() + extra);
                out.push_str(notice);
                out.push_str("\n\n");
                out.push_str(&rendered);
                if let Some(label) = label {
                    let _ = write!(out, "\n\nModel: {label}");
                }
                out
            }
        }
    }
    fn html(&self) -> String {
        let mut rendered = markdown_to_telegram_html(&self.markdown);
        match (&self.notice, &self.model_label) {
            (None, None) => rendered,
            (None, Some(label)) => {
                rendered.push_str("\n\nModel: ");
                push_escaped_html(&mut rendered, label);
                rendered
            }
            (Some(notice), label) => {
                let extra = notice.len() + 16 + label.as_ref().map_or(0, |l| l.len() + 16);
                let mut out = String::with_capacity(rendered.len() + extra);
                push_escaped_html(&mut out, notice);
                out.push_str("\n\n");
                out.push_str(&rendered);
                if let Some(label) = label {
                    out.push_str("\n\nModel: ");
                    push_escaped_html(&mut out, label);
                }
                out
            }
        }
    }
}

const OVERFLOW_LINE_LIMIT: usize = 22;

/// Whether a response is too long for a single Telegram message and should
/// go to Telegraph (or be truncated when Telegraph is unavailable).
#[cfg(test)]
fn needs_overflow_delivery(response: &str, max_chars: usize) -> bool {
    response.lines().nth(OVERFLOW_LINE_LIMIT).is_some() || response.chars().nth(max_chars).is_some()
}

/// Plain-text fallback used when Telegraph publishing fails.
fn overflow_fallback_text(response: &str, max_chars: usize) -> String {
    const NOTICE: &str = "...\n\n(Response was truncated due to length)";
    if response.chars().count() > max_chars {
        let suffix = truncate_to_chars(NOTICE, max_chars);
        format!(
            "{}{}",
            truncate_to_chars(response, max_chars.saturating_sub(suffix.chars().count())),
            suffix
        )
    } else {
        response.to_string()
    }
}

pub async fn send_response(
    bot: &Bot,
    chat_id: ChatId,
    message_id: MessageId,
    response: &ResponseContent,
    title: &str,
) -> Result<()> {
    send_response_with_keyboard(bot, chat_id, message_id, response, title, None).await
}

pub(crate) async fn send_response_with_keyboard(
    bot: &Bot,
    chat_id: ChatId,
    message_id: MessageId,
    response: &ResponseContent,
    title: &str,
    keyboard: Option<&InlineKeyboardMarkup>,
) -> Result<()> {
    let max_chars = CONFIG.telegram.max_length;
    let (overflow, adaptive_fold) = response.delivery_limits(max_chars);
    for rich in response.rich_variants_for(overflow, adaptive_fold) {
        let result = retry_telegram("edit_message_text", || {
            let request = bot
                .edit_message_text(chat_id, message_id)
                .rich_message(rich.clone());
            match keyboard {
                Some(keyboard) => request.reply_markup(keyboard.clone()),
                None => request,
            }
        })
        .await;
        match result {
            Ok(_) | Err(RequestError::Api(ApiError::MessageNotModified)) => return Ok(()),
            Err(error) if rich_messages_unsupported(&error) => {
                warn!("Rich messages are unavailable; falling back to legacy delivery: {error}");
                break;
            }
            // Rendering support varies with Bot API version. Legacy delivery
            // remains available after a rejected rich-message edit.
            Err(error) if rich_format_rejected(&error) => {
                warn!("Rich response edit format was rejected: {error}");
            }
            Err(error) => return Err(error.into()),
        }
    }
    deliver_response(
        response,
        max_chars,
        overflow,
        |markdown, label, notice| async move {
            create_telegraph_answer(title, &markdown, label.as_deref(), notice.as_deref()).await
        },
        |text, mode| async move {
            edit_text_with_retry(bot, chat_id, message_id, &text, mode, keyboard).await
        },
    )
    .await
}

/// Finalize a draft with a real reply, preserving the source topic and
/// returning the confirmed message ID for reply history.
pub(crate) async fn send_new_response(
    bot: &Bot,
    chat_id: ChatId,
    reply_to: MessageId,
    thread_id: Option<ThreadId>,
    response: &ResponseContent,
    title: &str,
) -> Result<MessageId> {
    let reply = ReplyParameters::new(reply_to).allow_sending_without_reply();
    let max_chars = CONFIG.telegram.max_length;
    let (overflow, adaptive_fold) = response.delivery_limits(max_chars);
    for rich in response.rich_variants_for(overflow, adaptive_fold) {
        let result = retry_after_only("send_rich_message", || {
            let request = bot
                .send_rich_message(chat_id, rich.clone())
                .reply_parameters(reply.clone());
            match thread_id {
                Some(thread) => request.message_thread_id(thread),
                None => request,
            }
        })
        .await;
        match result {
            Ok(message) => return Ok(message.id),
            Err(error) if rich_messages_unsupported(&error) => {
                warn!("Rich messages are unavailable; falling back to legacy delivery: {error}");
                break;
            }
            Err(error) if rich_format_rejected(&error) => {
                warn!("Rich response send was rejected: {error}");
            }
            // Telegram may already have created the reply after a network
            // or decode failure. Avoid creating a second message.
            Err(error) => return Err(error.into()),
        }
    }
    deliver_response(
        response,
        max_chars,
        overflow,
        |markdown, label, notice| async move {
            create_telegraph_answer(title, &markdown, label.as_deref(), notice.as_deref()).await
        },
        |text, mode| {
            let reply = reply.clone();
            async move {
                let sent = retry_after_only("send_message", || {
                    let request = bot
                        .send_message(chat_id, text.clone())
                        .reply_parameters(reply.clone());
                    let request = match thread_id {
                        Some(thread) => request.message_thread_id(thread),
                        None => request,
                    };
                    match mode {
                        Some(mode) => request.parse_mode(mode),
                        None => request,
                    }
                })
                .await?;
                Ok(sent.id)
            }
        },
    )
    .await
}

fn format_rejected(error: &RequestError) -> bool {
    matches!(
        error,
        RequestError::Api(
            ApiError::CantParseEntities(_)
                | ApiError::CantParseUrl
                | ApiError::MessageIsTooLong
                | ApiError::EditedMessageIsTooLong
        )
    )
}

pub(super) fn rich_messages_unsupported(error: &RequestError) -> bool {
    matches!(error, RequestError::Api(ApiError::Unknown(description))
    if matches!(
        description.as_str(),
        "Bad Request: rich messages are unavailable"
            | "Bad Request: rich messages are not supported"
            | "Method Not Found"
    ))
}

fn rich_format_rejected(error: &RequestError) -> bool {
    format_rejected(error)
        || rich_messages_unsupported(error)
        || matches!(error, RequestError::Api(ApiError::MessageTextIsEmpty))
        || matches!(error, RequestError::Api(ApiError::Unknown(description))
            if description == "Bad Request: rich message is too long"
                || description.starts_with("Bad Request: can't parse rich message"))
}

fn accept_unchanged<T>(result: Result<T, RequestError>) -> Result<()> {
    match result {
        Ok(_) | Err(RequestError::Api(ApiError::MessageNotModified)) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Delivery policy is shared by real Telegram/Telegraph I/O and local tests.
async fn deliver_response<P, PF, E, EF, T>(
    response: &ResponseContent,
    max_chars: usize,
    overflow: bool,
    publish: P,
    mut edit: E,
) -> Result<T>
where
    P: FnOnce(String, Option<String>, Option<String>) -> PF,
    PF: std::future::Future<Output = Option<String>>,
    E: FnMut(String, Option<ParseMode>) -> EF,
    EF: std::future::Future<Output = Result<T>>,
{
    let try_publish = |publish: P, mut edit: E| async move {
        let page = match &response.telegraph_fallback {
            Some(fallback) => Some((fallback.url.clone(), fallback.lead, fallback.followup_html)),
            None => publish(
                response.markdown.clone(),
                response.model_label.clone(),
                response.notice.clone(),
            )
            .await
            .map(|url| (url, "I have too much to say.", None)),
        };
        if let Some((url, lead, followup_html)) = page {
            let mut link = String::with_capacity(
                url.len() + lead.len() + followup_html.map_or(0, |f| f.len() + 2) + 48,
            );
            if let Some(notice) = &response.notice {
                push_escaped_html(&mut link, notice);
                link.push_str("\n\n");
            }
            link.push_str(lead);
            link.push_str(" <a href=\"");
            push_escaped_html(&mut link, &url);
            link.push_str("\">View it here</a>");
            if let Some(followup) = followup_html {
                link.push_str("\n\n");
                link.push_str(followup);
            }
            match edit(link, Some(ParseMode::Html)).await {
                Ok(value) => return Ok(value),
                Err(error)
                    if error
                        .downcast_ref::<RequestError>()
                        .is_some_and(format_rejected) => {}
                Err(error) => return Err(error),
            }
        }
        edit(
            overflow_fallback_text(&response.plain_text(true), max_chars),
            None,
        )
        .await
    };
    if overflow {
        return try_publish(publish, edit).await;
    }
    let format_error = match edit(response.html(), Some(ParseMode::Html)).await {
        Ok(value) => return Ok(value),
        Err(error)
            if error
                .downcast_ref::<RequestError>()
                .is_some_and(format_rejected) =>
        {
            error
        }
        Err(error) => return Err(error),
    };
    warn!("Telegram response format was rejected: {format_error}");
    if matches!(
        format_error.downcast_ref::<RequestError>(),
        Some(RequestError::Api(
            ApiError::MessageIsTooLong | ApiError::EditedMessageIsTooLong
        ))
    ) {
        return try_publish(publish, edit).await;
    }
    edit(
        overflow_fallback_text(&response.plain_text(true), max_chars),
        None,
    )
    .await
}

fn incoming_message_insert(message: &Message) -> MessageInsert {
    let text = message
        .text()
        .map(|value| value.to_string())
        .or_else(|| message.caption().map(|value| value.to_string()));

    let username = if let Some(user) = message.from.as_ref() {
        let full_name = user.full_name();
        if !full_name.is_empty() {
            full_name
        } else if let Some(username) = &user.username {
            username.clone()
        } else {
            "Anonymous".to_string()
        }
    } else {
        "Anonymous".to_string()
    };

    let provenance = text
        .as_deref()
        .map(derive_search_provenance)
        .unwrap_or_default();
    build_message_insert(
        message
            .from
            .as_ref()
            .and_then(|user| i64::try_from(user.id.0).ok()),
        Some(username),
        text,
        None,
        message.date,
        message.reply_to_message().map(|msg| msg.id.0 as i64),
        Some(message.chat.id.0),
        Some(message.id.0 as i64),
        None,
        provenance.asks_ai,
        provenance.ai_command,
        provenance.is_command,
        false,
    )
}

pub async fn log_message(state: &AppState, message: &Message) {
    let insert = incoming_message_insert(message);
    if let Err(err) = state.db.queue_message_insert(insert).await {
        error!("Failed to queue message insert: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incoming_media_record_preserves_caption_and_parent_without_requiring_text() {
        let make = |caption: Option<&str>| {
            let mut value = serde_json::json!({
                "message_id": 42, "date": 123,
                "chat": { "id": -100, "type": "group", "title": "test" },
                "from": { "id": 7, "is_bot": false, "first_name": "Alice" },
                "photo": [{ "file_id": "f", "file_unique_id": "u", "width": 1, "height": 1 }],
                "reply_to_message": { "message_id": 41, "date": 122,
                    "chat": { "id": -100, "type": "group", "title": "test" }, "text": "parent" }
            });
            if let Some(caption) = caption {
                value["caption"] = caption.into();
            }
            serde_json::from_value::<Message>(value).unwrap()
        };
        let without = incoming_message_insert(&make(None));
        assert_eq!(without.text, None);
        assert_eq!(without.reply_to_message_id, Some(41));
        assert_eq!(
            (without.chat_id, without.message_id, without.user_id),
            (-100, 42, Some(7))
        );
        assert_eq!(without.username.as_deref(), Some("Alice"));
        assert_eq!(without.date.timestamp(), 123);
        assert!(!without.is_command);
        let with = incoming_message_insert(&make(Some("caption")));
        assert_eq!(with.text.as_deref(), Some("caption"));
    }

    #[test]
    fn overflow_detection_counts_characters_not_bytes() {
        // 2,000 CJK chars are 6,000 bytes but fit in a 4,000-char message.
        let response = "好".repeat(2_000);
        assert!(!needs_overflow_delivery(&response, 4_000));
        assert!(needs_overflow_delivery(&"好".repeat(4_001), 4_000));
        assert!(needs_overflow_delivery(&"x\n".repeat(30), 4_000));
    }

    #[test]
    fn overflow_fallback_truncates_on_char_boundary() {
        // 1 ASCII byte then 3-byte chars: the old byte slice at 3,900 landed
        // mid-character and panicked.
        let response = format!("a{}", "好".repeat(4_000));
        let truncated = overflow_fallback_text(&response, 4_000);
        assert!(truncated.ends_with("(Response was truncated due to length)"));
        let body = truncated.split("...").next().unwrap();
        assert!(body.chars().count() < 4_000);
        assert_eq!(truncated.chars().count(), 4_000);
    }

    #[test]
    fn overflow_fallback_returns_short_response_unchanged() {
        assert_eq!(overflow_fallback_text("short", 4_000), "short");
    }
}

#[cfg(test)]
mod content_tests {
    use super::*;
    #[test]
    fn destinations_keep_markdown_and_literal_model_labels() {
        let content = ResponseContent::new("**Important** & [source](https://example.com)")
            .with_model("a_[b]*")
            .with_notice(Some("Missing *media* & text".into()));
        let html = content.html();
        let plain = content.plain_text(true);
        assert!(html.contains("<b>Important</b>"));
        assert!(html.contains("Model: a_[b]*"));
        assert!(html.starts_with("Missing *media* &amp; text\n\n"));
        assert!(plain.starts_with("Missing *media* & text\n\n"));
        assert!(plain.contains("source (https://example.com)"));
        assert!(!plain.contains("<b>"));
        assert!(content.markdown.starts_with("**Important**"));
    }
    #[test]
    fn fallback_obeys_tiny_and_unicode_limits() {
        for limit in [0, 1, 20, 100] {
            assert!(
                overflow_fallback_text(&"好".repeat(200), limit)
                    .chars()
                    .count()
                    <= limit
            );
        }
    }
}

#[cfg(test)]
mod delivery_tests {
    use super::*;
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

    fn telegram(method: &str, status: u16, body: &[u8]) -> ExpectedRequest {
        ExpectedRequest::new(
            "POST",
            &format!("/bot123:test/{method}"),
            response_with_status(status, body.to_vec()),
        )
    }

    const REPORT: &str = "# 核查结论：部分属实\n\n简介\n\n## 一、逐项核查\n\n| 项目 | 判定 |\n|---|---|\n| A | 属实 |\n\n## 二、图片中的数据准确吗？\n\n| 年份 | 数据 |\n|---|---|\n| 2019 | 32,033 |\n\n[来源](https://example.org/stats)\n\n## 三、统计口径\n\n解释\n\n## 四、对比\n\n分析\n\n## 五、参考资料\n\n原文";

    #[test]
    fn folding_is_opt_in_and_does_not_change_original_or_fallback_text() {
        let full = ResponseContent::new(REPORT);
        assert_eq!(full.rich_variants(false).count(), 1);
        let report = ResponseContent::new(REPORT).with_factcheck_folding();
        let html = report.rich_variants(false).next().unwrap().html.unwrap();
        let (visible, details) = html.split_once("<details>").unwrap();
        assert!(visible.contains("核查结论") && visible.contains("逐项核查"));
        assert!(visible.contains("<table") && visible.contains("属实"));
        assert_eq!(html.matches("<details>").count(), 4);
        assert_eq!(html.matches("</details>").count(), 4);
        assert!(details.starts_with("<summary>二、图片中的数据准确吗？</summary>"));
        assert!(details.contains("<table") && details.contains("32,033"));
        assert!(details.contains("https://example.org/stats"));
        assert_eq!(report.markdown, REPORT);
        assert_eq!(report.plain_text(true), full.plain_text(true));
        assert_eq!(report.html(), full.html());
    }

    #[tokio::test]
    async fn disabled_qa_rich_delivery_goes_directly_to_legacy_edit_and_send() {
        const OK: &[u8] = br#"{"ok":true,"result":{"message_id":11,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Sent"}}"#;
        let server = TestServer::new(vec![
            telegram("EditMessageText", 200, OK).with_body_fragment(b"<b>Answer</b>"),
            telegram("SendMessage", 200, OK).with_body_fragment(b"<b>Answer</b>"),
            telegram("EditMessageText", 200, OK).with_body_fragment(b"https://telegra.ph/qa"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let text = "## Answer\n\nShort.";
        let limit = CONFIG.telegram.max_length;
        let short = ResponseContent::new(text).with_qa_delivery(false, text.len(), limit);
        let chat = ChatId(-23);
        let id = MessageId(11);
        send_response(&bot, chat, id, &short, "QA").await.unwrap();
        assert_eq!(
            send_new_response(&bot, chat, MessageId(8), None, &short, "QA")
                .await
                .unwrap(),
            id
        );
        let markdown = format!("Answer.\n\n## Proof\n\n{}", "detail\n".repeat(24));
        let long = ResponseContent::new(&markdown)
            .with_qa_delivery(false, markdown.len(), limit)
            .with_telegraph_fallback("https://telegra.ph/qa", "Read", None);
        send_response(&bot, chat, id, &long, "QA").await.unwrap();
        server.join().unwrap();
    }

    #[test]
    fn qa_folds_only_beyond_visible_limits_and_keeps_fallback_content() {
        let text = format!("Answer.\n\n## Proof\n\n{}", "证".repeat(100));
        let original = ResponseContent::new(&text);
        let visible = original.plain_text(false);
        let limit = visible.chars().count();
        for (max_chars, folded) in [(limit, false), (limit - 1, true)] {
            let content = ResponseContent::new(&text).with_qa_delivery(true, text.len(), max_chars);
            let overflow = needs_overflow_delivery(&visible, max_chars);
            let mut variants = content.rich_variants(overflow);
            let html = variants.next().unwrap().html.unwrap();
            assert_eq!(html.contains("<details><summary>Proof</summary>"), folded);
            if folded {
                assert!(variants
                    .next()
                    .unwrap()
                    .html
                    .unwrap()
                    .contains("<h2>Proof</h2>"));
            }
            assert!(variants.next().is_none());
            assert_eq!(content.html(), original.html());
            assert_eq!(content.plain_text(true), original.plain_text(true));
        }
    }

    #[test]
    fn exceeds_visible_limits_matches_plain_text_overflow_check() {
        let link = format!("Intro [src](https://example.com/{})", "x".repeat(400));
        let table = "| A | B |\n|---|---|\n| 你好 | 世界 |";
        let markdowns = ["", "  \n\n ", "hello\nworld", link.as_str(), table];
        let notices = [None, Some("Note"), Some("Line 1\nLine 2")];
        let labels = [None, Some("gemini"), Some("gemini\n"), Some("m\nline2")];
        for md in markdowns {
            for notice in notices {
                for label in labels {
                    let mut content =
                        ResponseContent::new(md).with_notice(notice.map(str::to_string));
                    if let Some(label) = label {
                        content = content.with_model(label);
                    }
                    let plain = content.plain_text(false);
                    let len = plain.chars().count();
                    for limit in [0, len.saturating_sub(1), len, len + 1] {
                        assert_eq!(
                            content.exceeds_visible_limits(limit),
                            needs_overflow_delivery(&plain, limit),
                            "md={md:?} notice={notice:?} label={label:?} limit={limit} plain={plain:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn folded_prose_retries_as_rich_even_below_telegram_max_length() {
        let body = "x".repeat(240);
        let text = format!("Answer.\n\n{body}");
        let original = ResponseContent::new(&text);
        let content = ResponseContent::new(&text).with_qa_delivery(true, text.len(), 100);
        assert_eq!(content.delivery_limits(4000), (false, true));
        assert!(original.rich_variants(false).next().is_none());
        let mut variants = content.rich_variants(false);
        assert!(variants.next().unwrap().html.unwrap().contains("<details>"));
        assert_eq!(
            variants.next().unwrap().html.unwrap(),
            format!("<p>Answer.</p><p>{body}</p>")
        );
        assert!(variants.next().is_none());
        assert_eq!(content.html(), original.html());
        assert_eq!(content.plain_text(true), original.plain_text(true));
    }

    #[tokio::test]
    async fn qa_folds_between_fold_threshold_and_telegram_max_length() {
        const OK: &[u8] = br#"{"ok":true,"result":{"message_id":11,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Sent"}}"#;
        let markdown = format!("Answer.\n\n## Proof\n\n{}", "证".repeat(120));
        let rich_content =
            ResponseContent::new(&markdown).with_qa_delivery(true, markdown.len(), 100);
        let (overflow, adaptive_fold) = rich_content.delivery_limits(4000);
        assert!(!overflow);
        assert!(adaptive_fold);

        let disabled = ResponseContent::new(&markdown).with_qa_delivery(false, markdown.len(), 100);
        assert_eq!(disabled.delivery_limits(4000), (false, false));

        let server = TestServer::new(vec![telegram("EditMessageText", 200, OK)
            .with_body_fragment(b"<details><summary>Proof</summary>")]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        send_response(&bot, ChatId(-23), MessageId(11), &rich_content, "QA")
            .await
            .unwrap();
        server.join().unwrap();
    }

    #[tokio::test]
    async fn rejected_fold_preserves_original_rich_tables_and_buttons() {
        use teloxide::types::InlineKeyboardButton;
        let server = TestServer::new(vec![
            telegram("EditMessageText",400,br#"{"ok":false,"error_code":400,"description":"Bad Request: can't parse rich message: invalid details block"}"#)
                .with_body_fragment("<details><summary>二、图片中的数据准确吗？</summary>".as_bytes())
                .with_body_fragment(b"report:check"),
            telegram("EditMessageText",200,br#"{"ok":true,"result":{"message_id":11,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Sent"}}"#)
                .with_body_fragment("<h2>二、图片中的数据准确吗？</h2>".as_bytes())
                .with_body_fragment(b"<table")
                .with_body_fragment(b"32,033")
                .with_body_fragment(b"report:check"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let keyboard =
            InlineKeyboardMarkup::new([[InlineKeyboardButton::callback("Check", "report:check")]]);
        send_response_with_keyboard(
            &bot,
            ChatId(-23),
            MessageId(11),
            &ResponseContent::new(REPORT).with_factcheck_folding(),
            "Fact Check",
            Some(&keyboard),
        )
        .await
        .unwrap();
        server.join().unwrap();
    }

    #[tokio::test]
    async fn existing_infographic_is_reused_for_overflow() {
        let content = ResponseContent::new("## 一、群聊主要内容汇总\n\n完整内容")
            .with_telegraph_fallback(
                "https://telegra.ph/existing",
                "Chat summary with infographic:",
                Some("回复这条消息并使用 <code>/q 你的问题</code>，可以继续追问。"),
            );
        deliver_response(
            &content,
            4000,
            true,
            |_, _, _| async { panic!("already published") },
            |text, _| async move {
                assert!(text.contains("Chat summary with infographic:"));
                assert!(text.contains("https://telegra.ph/existing"));
                assert!(
                    text.contains("回复这条消息并使用 <code>/q 你的问题</code>，可以继续追问。")
                );
                Ok(())
            },
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn unsupported_rich_edit_skips_unfolded_rich_retry_and_uses_legacy_delivery() {
        const SHORT_REPORT: &str =
            "# Verdict\n\n## 1. Summary\n\nBrief.\n\n## 2. Details\n\nProof.";
        let server = TestServer::new(vec![
            telegram(
                "EditMessageText",
                400,
                br#"{"ok":false,"error_code":400,"description":"Bad Request: rich messages are unavailable"}"#,
            )
            .with_body_fragment(b"rich_message")
            .with_body_fragment(b"<details><summary>2. Details</summary>"),
            telegram(
                "EditMessageText",
                200,
                br#"{"ok":true,"result":{"message_id":11,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Sent"}}"#,
            )
            .with_body_fragment(b"<b>Verdict</b>"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        send_response_with_keyboard(
            &bot,
            ChatId(-23),
            MessageId(11),
            &ResponseContent::new(SHORT_REPORT).with_factcheck_folding(),
            "Fact Check",
            None,
        )
        .await
        .unwrap();
        server.join().unwrap();
    }

    #[tokio::test]
    async fn rejected_fold_in_send_new_response_falls_back_to_unfolded_rich() {
        let server = TestServer::new(vec![
            telegram(
                "SendRichMessage",
                400,
                br#"{"ok":false,"error_code":400,"description":"Bad Request: can't parse rich message: invalid details block"}"#,
            )
            .with_body_fragment("<details><summary>二、图片中的数据准确吗？</summary>".as_bytes()),
            telegram(
                "SendRichMessage",
                200,
                br#"{"ok":true,"result":{"message_id":12,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Sent"}}"#,
            )
            .with_body_fragment("<h2>二、图片中的数据准确吗？</h2>".as_bytes())
            .with_body_fragment(b"<table"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let id = send_new_response(
            &bot,
            ChatId(-23),
            MessageId(8),
            None,
            &ResponseContent::new(REPORT).with_factcheck_folding(),
            "Fact Check",
        )
        .await
        .unwrap();
        assert_eq!(id, MessageId(12));
        server.join().unwrap();

        const SHORT_REPORT: &str =
            "# Verdict\n\n## 1. Summary\n\nBrief.\n\n## 2. Details\n\nProof.";
        let unsupported = TestServer::new(vec![
            telegram(
                "SendRichMessage",
                400,
                br#"{"ok":false,"error_code":400,"description":"Method Not Found"}"#,
            )
            .with_body_fragment(b"<details><summary>2. Details</summary>"),
            telegram(
                "SendMessage",
                200,
                br#"{"ok":true,"result":{"message_id":13,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Sent"}}"#,
            )
            .with_body_fragment(b"<b>Verdict</b>"),
        ]);
        let bot = Bot::new("123:test").set_api_url(unsupported.base_url());
        let id = send_new_response(
            &bot,
            ChatId(-23),
            MessageId(8),
            None,
            &ResponseContent::new(SHORT_REPORT).with_factcheck_folding(),
            "Fact Check",
        )
        .await
        .unwrap();
        assert_eq!(id, MessageId(13));
        unsupported.join().unwrap();
    }

    #[tokio::test]
    async fn rejected_rich_edit_falls_back_to_html_with_the_same_keyboard() {
        use teloxide::types::InlineKeyboardButton;

        let server = TestServer::new(vec![
            telegram("EditMessageText", 400, br#"{"ok":false,"error_code":400,"description":"Bad Request: rich messages are unavailable"}"#)
                .with_body_fragment(b"rich_message")
                .with_body_fragment(b"<h2>Heading</h2>")
                .with_body_fragment(b"digest:t"),
            telegram("EditMessageText", 200, br#"{"ok":true,"result":{"message_id":11,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Heading"}}"#)
                .with_body_fragment(b"<b>Heading</b>")
                .with_body_fragment(b"digest:t"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let keyboard =
            InlineKeyboardMarkup::new([[InlineKeyboardButton::callback("Topics", "digest:t")]]);
        send_response_with_keyboard(
            &bot,
            ChatId(-23),
            MessageId(11),
            &ResponseContent::new("## Heading"),
            "Answer",
            Some(&keyboard),
        )
        .await
        .unwrap();
        server.join().unwrap();
    }

    #[tokio::test]
    async fn ambiguous_html_send_result_does_not_send_a_second_reply() {
        let server = TestServer::new(vec![telegram("SendMessage", 200, b"response body missing")
            .with_body_fragment(br#""message_thread_id":5"#)
            .with_body_fragment(br#""reply_parameters":{"message_id":8"#)]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let error = send_new_response(
            &bot,
            ChatId(-23),
            MessageId(8),
            Some(ThreadId(MessageId(5))),
            &ResponseContent::new("**Answer**"),
            "Answer",
        )
        .await
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<RequestError>(),
            Some(RequestError::InvalidJson { .. })
        ));
        server.join().unwrap();
    }

    #[tokio::test]
    async fn unknown_rich_send_failure_does_not_send_a_second_reply() {
        let server = TestServer::new(vec![telegram(
            "SendRichMessage",
            500,
            br#"{"ok":false,"error_code":500,"description":"Internal Server Error"}"#,
        )
        .with_body_fragment(b"<h2>Heading</h2>")]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let error = send_new_response(
            &bot,
            ChatId(-23),
            MessageId(8),
            None,
            &ResponseContent::new("## Heading"),
            "Answer",
        )
        .await
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<RequestError>(),
            Some(RequestError::Api(ApiError::Unknown(_)))
        ));
        server.join().unwrap();
    }

    #[tokio::test]
    async fn overflow_publishes_markdown_and_sends_a_link() {
        let content = ResponseContent::new("**bold** [source](https://example.com)\n".repeat(23))
            .with_notice(Some("Missing *media* & text".into()));
        let mut sent = Vec::new();
        deliver_response(
            &content,
            4000,
            true,
            |markdown, _, notice| async move {
                assert!(markdown.contains("**bold**"));
                assert!(!markdown.contains("<b>"));
                assert_eq!(notice.as_deref(), Some("Missing *media* & text"));
                Some("https://telegra.ph/test".to_string())
            },
            |text, mode| {
                sent.push((text, mode));
                async { Ok(()) }
            },
        )
        .await
        .unwrap();
        assert_eq!(sent.len(), 1);
        assert!(sent[0].0.starts_with("Missing *media* &amp; text\n\n"));
        assert!(sent[0].0.contains("href=\"https://telegra.ph/test\""));
        assert_eq!(sent[0].1, Some(ParseMode::Html));
    }
    #[tokio::test]
    async fn formatting_rejection_uses_readable_plain_text() {
        let mut sent = Vec::new();
        deliver_response(
            &ResponseContent::new("**bold** [source](https://example.com)"),
            4000,
            false,
            |_, _, _| async { panic!("short answer should not publish") },
            |text, mode| {
                sent.push((text, mode));
                async move {
                    if mode.is_some() {
                        Err(
                            RequestError::Api(ApiError::CantParseEntities("bad markup".into()))
                                .into(),
                        )
                    } else {
                        Ok(())
                    }
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(sent.len(), 2);
        assert!(sent[0].0.contains("<b>bold</b>"));
        assert_eq!(sent[1].0, "bold source (https://example.com)");
        assert_eq!(sent[1].1, None);
    }
    #[tokio::test]
    async fn failed_publishing_truncates_plain_text_including_notice() {
        let mut sent = Vec::new();
        deliver_response(
            &ResponseContent::new(format!("**{}**", "好".repeat(400)))
                .with_notice(Some("Missing *media* & text".into())),
            100,
            true,
            |_, _, _| async { None },
            |text, mode| {
                sent.push((text, mode));
                async { Ok(()) }
            },
        )
        .await
        .unwrap();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].0.chars().count(), 100);
        assert!(sent[0].0.starts_with("Missing *media* & text\n\n"));
        assert!(!sent[0].0.contains("<b>"));
        assert_eq!(sent[0].1, None);
    }

    #[tokio::test]
    async fn unrelated_delivery_failure_never_publishes_the_answer() {
        for expected in [
            ApiError::InvalidToken,
            ApiError::ChatNotFound,
            ApiError::MessageToEditNotFound,
            ApiError::MessageCantBeEdited,
            ApiError::Unknown("Internal Server Error".into()),
        ] {
            let expected = RequestError::Api(expected);
            let mut sends = 0;
            let error = deliver_response(
                &ResponseContent::new("private context"),
                4000,
                false,
                |_, _, _| async { panic!("response must not be uploaded") },
                |_, _| {
                    sends += 1;
                    let error = expected.clone();
                    async { Err::<(), _>(error.into()) }
                },
            )
            .await
            .unwrap_err();
            assert_eq!(error.to_string(), expected.to_string());
            assert_eq!(sends, 1);
        }

        // Overflowing rich messages return immediately on non-format API errors
        // without falling through to deliver_response / Telegraph.
        for (status, description) in [
            (400, "Bad Request: chat not found"),
            (400, "Bad Request: message to edit not found"),
            (500, "Internal Server Error"),
        ] {
            let body = serde_json::json!({
                "ok": false,
                "error_code": status,
                "description": description,
            });
            let server = TestServer::new(vec![telegram(
                "EditMessageText",
                status,
                &serde_json::to_vec(&body).unwrap(),
            )]);
            let bot = Bot::new("123:test").set_api_url(server.base_url());
            let err = send_response_with_keyboard(
                &bot,
                ChatId(-23),
                MessageId(11),
                &ResponseContent::new("line\n".repeat(30)),
                "Answer",
                None,
            )
            .await
            .unwrap_err();
            assert!(err.downcast_ref::<RequestError>().is_some());
            server.join().unwrap();
        }
    }
}

#[cfg(test)]
mod footer_tests {
    use super::*;
    #[test]
    fn model_footer_is_not_consumed_by_an_unfinished_code_fence() {
        let content = ResponseContent::new("```rust\nlet x = 1;").with_model("model_[test]*");
        assert!(content.html().contains("</pre>\n\nModel: model_[test]*"));
        assert!(content.plain_text(true).ends_with("Model: model_[test]*"));
    }
}
