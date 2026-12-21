use std::hash::Hash;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use anyhow::Result;
use parking_lot::Mutex;
use teloxide::prelude::*;
use teloxide::types::{
    EphemeralMessageId, EphemeralMessageParameters, InlineKeyboardMarkup, LinkPreviewOptions,
    ParseMode,
};
use tokio::time::timeout;

use crate::utils::telegram::{retry_after_only, retry_telegram};
use crate::utils::ttl_cache::TtlCache;

use super::{
    accept_unchanged, format_rejected, needs_overflow_delivery, rich_format_rejected,
    rich_messages_unsupported, ResponseContent,
};

const CALLBACK_TIMEOUT: Duration = Duration::from_secs(3);
const PLACEHOLDER_TIMEOUT: Duration = Duration::from_secs(5);
const EDIT_TIMEOUT: Duration = Duration::from_secs(8);
const TEXT_LIMIT: usize = 3_900;

pub(crate) struct PanelCache<K, T>(Mutex<Option<TtlCache<K, Arc<T>>>>);

impl<K: Eq + Hash + Clone, T> PanelCache<K, T> {
    const CAPACITY: usize = 128;
    const TTL: Duration = Duration::from_secs(1800);

    pub(crate) const fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub(crate) fn insert(&self, key: K, item: T) {
        self.0
            .lock()
            .get_or_insert_with(|| TtlCache::new(Self::TTL, Self::CAPACITY))
            .insert(key, Arc::new(item));
    }

    pub(crate) fn get(&self, key: K) -> Option<Arc<T>> {
        self.0.lock().as_mut()?.get(&key)
    }

    pub(crate) fn remove(&self, key: &K) -> Option<Arc<T>> {
        self.0.lock().as_mut()?.remove(key)
    }
}

pub(crate) async fn answer_callback(bot: &Bot, query: &CallbackQuery, text: &str) -> Result<()> {
    let request = bot.answer_callback_query(query.id.clone());
    let request = if text.is_empty() {
        request
    } else {
        request.text(text)
    };
    timeout(CALLBACK_TIMEOUT, request).await??;
    Ok(())
}

/// Some older servers ignore ephemeral parameters. Send only a neutral
/// placeholder and proceed once Telegram identifies the private message.
pub(crate) async fn open_private_panel(
    bot: &Bot,
    query: &CallbackQuery,
) -> Result<Option<EphemeralMessageId>> {
    let sent = timeout(
        PLACEHOLDER_TIMEOUT,
        retry_after_only("open private panel", || {
            bot.send_message(ChatId(0), "Loading…")
                .ephemeral_message_parameters(EphemeralMessageParameters::for_callback(
                    query.id.clone(),
                ))
        }),
    )
    .await;
    if let Ok(Ok(message)) = sent {
        let expected_chat = query.message.as_ref().map(|source| source.chat().id);
        if let Some(id) = message.ephemeral_message_id.filter(|_| {
            expected_chat.is_none_or(|chat| message.chat.id == chat)
                && message
                    .receiver_user
                    .as_ref()
                    .is_none_or(|user| user.id == query.from.id)
        }) {
            let _ = timeout(
                CALLBACK_TIMEOUT,
                bot.answer_callback_query(query.id.clone()),
            )
            .await;
            return Ok(Some(id));
        }
        if let Some(bad) = message.ephemeral_message_id {
            let acknowledged =
                answer_callback(bot, query, "Private panels are unavailable in this chat.").await;
            if let Some(receiver) = message.receiver_user.as_ref() {
                let _ = timeout(
                    CALLBACK_TIMEOUT,
                    bot.delete_ephemeral_message(message.chat.id, receiver.id, bad),
                )
                .await;
            }
            acknowledged?;
            return Ok(None);
        }
        if message.id.0 > 0 {
            let acknowledged =
                answer_callback(bot, query, "Private panels are unavailable in this chat.").await;
            let _ = timeout(
                CALLBACK_TIMEOUT,
                bot.delete_message(message.chat.id, message.id),
            )
            .await;
            acknowledged?;
            return Ok(None);
        }
    }
    answer_callback(bot, query, "Private panels are unavailable in this chat.").await?;
    Ok(None)
}

pub(crate) fn no_link_preview() -> LinkPreviewOptions {
    LinkPreviewOptions {
        is_disabled: true,
        url: None,
        prefer_small_media: false,
        prefer_large_media: false,
        show_above_text: false,
    }
}

pub(crate) async fn update_private_panel(
    bot: &Bot,
    query: &CallbackQuery,
    chat: ChatId,
    panel: EphemeralMessageId,
    html: String,
    keyboard: Option<InlineKeyboardMarkup>,
) -> Result<()> {
    let visible = html_plain_text(&html);
    update_private_text(bot, query, chat, panel, html, &visible, keyboard).await
}

async fn update_private_text(
    bot: &Bot,
    query: &CallbackQuery,
    chat: ChatId,
    panel: EphemeralMessageId,
    html: String,
    plain: &str,
    keyboard: Option<InlineKeyboardMarkup>,
) -> Result<()> {
    let keyboard = keyboard.as_ref();
    let edit = |text: String, mode: Option<ParseMode>| {
        timeout(
            EDIT_TIMEOUT,
            retry_telegram("edit private panel", move || {
                let request = bot
                    .edit_ephemeral_message_text(chat, query.from.id, panel)
                    .text(text.clone())
                    .link_preview_options(no_link_preview());
                let request = match mode {
                    Some(mode) => request.parse_mode(mode),
                    None => request,
                };
                match keyboard {
                    Some(keyboard) => request.reply_markup(keyboard.clone()),
                    None => request,
                }
            }),
        )
    };
    if plain.encode_utf16().count() <= TEXT_LIMIT {
        let result = edit(html, Some(ParseMode::Html)).await?;
        match result {
            Err(error) if format_rejected(&error) => {}
            result => return accept_unchanged(result),
        }
    }
    accept_unchanged(edit(truncate_utf16(plain), None).await?)
}

fn truncate_utf16(text: &str) -> String {
    const SUFFIX: &str = "\n\n…";
    if text.encode_utf16().count() <= TEXT_LIMIT {
        return text.to_string();
    }
    let mut remaining = TEXT_LIMIT - SUFFIX.encode_utf16().count();
    let end = text
        .char_indices()
        .find_map(|(index, ch)| match remaining.checked_sub(ch.len_utf16()) {
            Some(next) => {
                remaining = next;
                None
            }
            None => Some(index),
        })
        .unwrap_or(text.len());
    format!("{}{SUFFIX}", &text[..end])
}

fn html_plain_text(html: &str) -> String {
    static TAG: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
        r#"(?i)<a href="([^"]+)">([^<]*)</a>|</?(?:br|p|b|strong|i|em|u|ins|s|strike|del|code|pre|blockquote|tg-spoiler|span|a)\b[^<>]*>"#
    ).expect("generated Telegram HTML pattern")
    });
    static ENTITY: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"&(?:amp|lt|gt|quot|apos|#39);").expect("Telegram text entity pattern")
    });
    let text = TAG.replace_all(html, |captures: &regex::Captures<'_>| {
        if let Some(url) = captures.get(1) {
            return format!("{} ({})", &captures[2], url.as_str());
        }
        match &captures[0] {
            "<br>" | "<br/>" | "</p>" => "\n".to_owned(),
            _ => String::new(),
        }
    });
    ENTITY
        .replace_all(&text, |captures: &regex::Captures<'_>| match &captures[0] {
            "&amp;" => "&",
            "&lt;" => "<",
            "&gt;" => ">",
            "&quot;" => "\"",
            _ => "'",
        })
        .into_owned()
}

pub(crate) async fn update_private_response(
    bot: &Bot,
    query: &CallbackQuery,
    chat: ChatId,
    panel: EphemeralMessageId,
    response: &ResponseContent,
) -> Result<()> {
    let visible = response.plain_text(false);
    for rich in response.rich_variants(needs_overflow_delivery(&visible, TEXT_LIMIT)) {
        let result = timeout(
            EDIT_TIMEOUT,
            retry_telegram("edit private rich panel", || {
                bot.edit_ephemeral_message_text(chat, query.from.id, panel)
                    .rich_message(rich.clone())
            }),
        )
        .await?;
        match result {
            Err(error) if rich_messages_unsupported(&error) => {
                tracing::warn!(
                    "Private rich messages are unavailable; falling back to HTML: {error}"
                );
                break;
            }
            Err(error) if rich_format_rejected(&error) => {
                tracing::warn!("Private rich panel format was rejected: {error}");
            }
            result => return accept_unchanged(result),
        }
    }
    let plain = response.plain_text(true);
    update_private_text(bot, query, chat, panel, response.html(), &plain, None).await
}

#[cfg(test)]
mod tests {
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
    use teloxide::types::MessageId;

    use super::*;

    fn callback() -> CallbackQuery {
        serde_json::from_value(serde_json::json!({
            "id":"tap",
            "from":{"id":10,"is_bot":false,"first_name":"Reader"},
            "message":{"message_id":11,"date":100,"chat":{"id":-23,"type":"group","title":"Group"}},
            "chat_instance":"group",
            "data":"digest:t"
        }))
        .unwrap()
    }

    #[test]
    fn cache_binds_message_ids_to_the_source_chat_and_evicts_old_entries() {
        let cache = PanelCache::new();
        cache.insert((ChatId(1), MessageId(1)), "first");
        cache.insert((ChatId(2), MessageId(1)), "second");
        assert_eq!(*cache.get((ChatId(1), MessageId(1))).unwrap(), "first");
        assert_eq!(*cache.get((ChatId(2), MessageId(1))).unwrap(), "second");
        assert!(cache.get((ChatId(3), MessageId(1))).is_none());
        for id in 2..=129 {
            cache.insert((ChatId(1), MessageId(id)), "new");
        }
        assert!(cache.get((ChatId(1), MessageId(1))).is_none());
    }

    #[tokio::test]
    async fn old_server_only_receives_a_neutral_placeholder() {
        let telegram = |method: &str, body: &[u8]| {
            ExpectedRequest::new(
                "POST",
                &format!("/bot123:test/{method}"),
                response_with_status(200, body.to_vec()),
            )
        };
        let server = TestServer::new(vec![
            telegram("SendMessage", br#"{"ok":true,"result":{"message_id":45,"date":100,"chat":{"id":-23,"type":"group","title":"Group"},"text":"Loading"}}"#)
                .with_body_fragment(br#""callback_query_id":"tap""#),
            telegram("AnswerCallbackQuery", br#"{"ok":true,"result":true}"#)
                .with_body_fragment(b"Private panels are unavailable"),
            telegram("DeleteMessage", br#"{"ok":true,"result":true}"#)
                .with_body_fragment(br#""message_id":45"#),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        assert_eq!(open_private_panel(&bot, &callback()).await.unwrap(), None);
        server.join().unwrap();
    }

    #[tokio::test]
    async fn earlier_digest_uses_private_native_folds() {
        let server = TestServer::new(vec![ExpectedRequest::new(
            "POST",
            "/bot123:test/EditEphemeralMessageText",
            response_with_status(200, br#"{"ok":true,"result":true}"#.to_vec()),
        )
        .with_body_fragment(b"rich_message")
        .with_body_fragment(b"<h2>Earlier</h2>")
        .with_body_fragment(b"<details><summary>1. Discussion</summary><p>Details</p></details>")
        .with_body_fragment(b"name=\"ephemeral_message_id\"\r\n\r\n13")
        .with_body_fragment(b"name=\"receiver_user_id\"\r\n\r\n10")]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let index = "## Earlier\n\n### Topics\n\n- Reports\n\n";
        let body = "## 1. Discussion\n\nDetails";
        let report = ResponseContent::new(format!("{index}{body}"))
            .with_digest_folding(index.len()..index.len() + body.len());
        update_private_response(
            &bot,
            &callback(),
            ChatId(-23),
            EphemeralMessageId(13),
            &report,
        )
        .await
        .unwrap();
        server.join().unwrap();
    }

    #[tokio::test]
    async fn unsupported_private_rich_panel_skips_unfolded_rich_retry() {
        let server = TestServer::new(vec![
            ExpectedRequest::new(
                "POST",
                "/bot123:test/EditEphemeralMessageText",
                response_with_status(
                    400,
                    br#"{"ok":false,"error_code":400,"description":"Bad Request: rich messages are not supported"}"#.to_vec(),
                ),
            )
            .with_body_fragment(b"rich_message")
            .with_body_fragment(b"<details><summary>1. Discussion</summary>"),
            ExpectedRequest::new(
                "POST",
                "/bot123:test/EditEphemeralMessageText",
                response_with_status(200, br#"{"ok":true,"result":true}"#.to_vec()),
            )
            .with_body_fragment(b"parse_mode")
            .with_body_fragment(b"<b>Earlier</b>"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let index = "## Earlier\n\n### Topics\n\n- Reports\n\n";
        let body = "## 1. Discussion\n\nDetails";
        let report = ResponseContent::new(format!("{index}{body}"))
            .with_digest_folding(index.len()..index.len() + body.len());
        update_private_response(
            &bot,
            &callback(),
            ChatId(-23),
            EphemeralMessageId(13),
            &report,
        )
        .await
        .unwrap();
        server.join().unwrap();
    }

    #[tokio::test]
    async fn ephemeral_html_rejection_uses_plain_text_with_the_same_keyboard() {
        use teloxide::types::InlineKeyboardButton;
        let telegram = |status, body: &[u8]| {
            ExpectedRequest::new(
                "POST",
                "/bot123:test/EditEphemeralMessageText",
                response_with_status(status, body.to_vec()),
            )
        };
        let server = TestServer::new(vec![
            telegram(400, br#"{"ok":false,"error_code":400,"description":"Bad Request: can't parse entities: invalid markup"}"#)
                .with_body_fragment(b"digest:t")
                .with_body_fragment(b"<b>"),
            telegram(200, br#"{"ok":true,"result":true}"#)
                .with_body_fragment(b"<Title>")
                .with_body_fragment(b"digest:t"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let keyboard =
            InlineKeyboardMarkup::new([[InlineKeyboardButton::callback("Back", "digest:t")]]);
        update_private_panel(
            &bot,
            &callback(),
            ChatId(-23),
            EphemeralMessageId(1),
            "<b>&lt;Title&gt;</b>".into(),
            Some(keyboard),
        )
        .await
        .unwrap();
        server.join().unwrap();
    }

    #[test]
    fn plain_panel_fallback_preserves_links_and_counts_utf16() {
        let panel = r#"<b>&lt;Title&gt;</b><br><a href="https://example.com/?a=1&amp;b=2">Source</a>&amp;lt;"#;
        assert_eq!(
            html_plain_text(panel),
            "<Title>\nSource (https://example.com/?a=1&b=2)&lt;"
        );
        let text = truncate_utf16(&"😀".repeat(2_000));
        assert!(text.encode_utf16().count() <= TEXT_LIMIT);
        assert!(text.ends_with("…"));
        assert!(text.starts_with("😀"));
    }
}
