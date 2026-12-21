//! A normal progress message keeps a stable id for final delivery. In groups
//! only the requester expands its settings, via a callback-only overlay.
use std::{sync::Arc, time::Duration};

use anyhow::Result;
use teloxide::{
    prelude::*,
    types::{
        EphemeralMessageId, EphemeralMessageParameters, InlineKeyboardButton,
        InlineKeyboardButtonKind, InlineKeyboardMarkup, MessageId, ParseMode,
    },
};
use tokio::{sync::Mutex, time::timeout};

use crate::{config::CONFIG, state::AppState, utils::telegram::reply_with_retry};

const OPEN: &str = "picker:open";
const BUDGET: Duration = Duration::from_secs(4);
pub(crate) type SharedMenu = Arc<Mutex<Menu>>;

pub(crate) struct Menu {
    owner: UserId,
    text: String,
    markup: InlineKeyboardMarkup,
    mode: Option<ParseMode>,
    overlay: Option<EphemeralMessageId>,
    revision: u32,
    closed: bool,
}

fn key(chat: ChatId, id: MessageId) -> String {
    format!("{}:{}", chat.0, id.0)
}

pub(crate) async fn send(
    bot: &Bot,
    state: &AppState,
    command: &Message,
    text: &str,
    mode: Option<ParseMode>,
    markup: InlineKeyboardMarkup,
) -> Result<Message> {
    let chat = command.chat.id;
    let owner = command.from.as_ref().filter(|u| {
        !u.is_bot
            && command.sender_chat.is_none()
            && (command.chat.is_group() || command.chat.is_supergroup())
    });
    let Some(owner) = owner else {
        return reply_with_retry(bot, chat, text, Some(command.id), mode, Some(markup)).await;
    };
    let wait = CONFIG.limits.model_selection_timeout;
    let button = InlineKeyboardButton::callback("Choose settings", OPEN);
    let anchor = reply_with_retry(
        bot,
        chat,
        &format!("Waiting for your selection ({wait}s)…"),
        Some(command.id),
        None,
        Some(InlineKeyboardMarkup::new([[button]])),
    )
    .await?;
    let menu = Menu {
        owner: owner.id,
        text: text.to_owned(),
        markup,
        mode,
        overlay: None,
        revision: 0,
        closed: false,
    };
    let cleanup = bot.clone();
    // Multi-stage image pickers can renew their deadline twice.
    state.picker_menus.insert_with_timeout(
        key(chat, anchor.id),
        Arc::new(Mutex::new(menu)),
        Duration::from_secs(wait.saturating_mul(3).saturating_add(30)),
        move |menu| async move {
            dismiss(&cleanup, chat, menu).await;
        },
    );
    Ok(anchor)
}

impl Menu {
    // Never append a key to raw model data. It may already use Telegram's
    // entire 64-byte budget. Index into this exact keyboard revision instead.
    fn encoded(&self, id: MessageId) -> InlineKeyboardMarkup {
        let mut markup = self.markup.clone();
        for (index, button) in markup.inline_keyboard.iter_mut().flatten().enumerate() {
            if let InlineKeyboardButtonKind::CallbackData(value) = &mut button.kind {
                *value = format!("picker:{}:{}:{index}", id.0, self.revision);
            }
        }
        markup
    }
    fn action(&self, owner: UserId, revision: u32, index: usize) -> Option<String> {
        if self.closed || self.overlay.is_none() || self.owner != owner || revision != self.revision
        {
            return None;
        }
        match &self
            .markup
            .inline_keyboard
            .iter()
            .flatten()
            .nth(index)?
            .kind
        {
            InlineKeyboardButtonKind::CallbackData(value) => Some(value.clone()),
            _ => None,
        }
    }
}

async fn dismiss(bot: &Bot, chat: ChatId, menu: SharedMenu) {
    let mut menu = menu.lock().await;
    menu.closed = true;
    if let Some(id) = menu.overlay.take() {
        let _ = timeout(BUDGET, bot.delete_ephemeral_message(chat, menu.owner, id)).await;
    }
}

pub(crate) async fn close(bot: &Bot, state: &AppState, chat: ChatId, id: MessageId) {
    let menu = state.picker_menus.entry(&key(chat, id)).take();
    if let Some(menu) = menu {
        dismiss(bot, chat, menu).await;
    }
}

async fn open(bot: &Bot, state: &AppState, query: &CallbackQuery) -> Result<Option<&'static str>> {
    let Some(message) = &query.message else {
        return Ok(Some("This selection is no longer available."));
    };
    let (chat, id) = (message.chat().id, message.id());
    let menu = state.picker_menus.entry(&key(chat, id)).get().cloned();
    let Some(menu) = menu else {
        return Ok(Some("This selection is no longer available."));
    };
    let mut menu = menu.lock().await;
    if menu.closed {
        return Ok(Some("This selection is no longer available."));
    }
    if menu.owner != query.from.id {
        return Ok(Some("Only the requester can change these settings."));
    }
    let mut send = bot
        .send_message(ChatId(0), menu.text.clone())
        .ephemeral_message_parameters(
            EphemeralMessageParameters::for_callback(query.id.clone())
                .replace_callback_query_message(),
        )
        .reply_markup(menu.encoded(id));
    if let Some(mode) = menu.mode {
        send = send.parse_mode(mode);
    }
    if let Ok(Ok(sent)) = timeout(BUDGET, send).await {
        if let Some(target) = sent.ephemeral_message_id.filter(|_| {
            sent.chat.id == chat
                && sent
                    .receiver_user
                    .as_ref()
                    .is_none_or(|u| u.id == menu.owner)
        }) {
            if let Some(old) = menu.overlay.replace(target).filter(|old| *old != target) {
                let _ = timeout(BUDGET, bot.delete_ephemeral_message(chat, menu.owner, old)).await;
            }
            return Ok(None);
        }
        if let Some(bad) = sent.ephemeral_message_id {
            if let Some(receiver) = sent.receiver_user.as_ref() {
                let _ = timeout(
                    BUDGET,
                    bot.delete_ephemeral_message(sent.chat.id, receiver.id, bad),
                )
                .await;
            }
        } else if sent.id.0 > 0 {
            let _ = timeout(BUDGET, bot.delete_message(sent.chat.id, sent.id)).await;
        }
    }
    // Clear any prior overlay before falling back to the public message so
    // subsequent multi-stage updates target the visible message instead.
    if let Some(old) = menu.overlay.take() {
        let _ = timeout(BUDGET, bot.delete_ephemeral_message(chat, menu.owner, old)).await;
    }
    // An older server cannot deliver the overlay. Use the existing ordinary
    // keyboard, which still enforces ownership in each command handler.
    let mut edit = bot
        .edit_message_text(chat, id)
        .text(menu.text.clone())
        .reply_markup(menu.markup.clone());
    if let Some(mode) = menu.mode {
        edit = edit.parse_mode(mode);
    }
    timeout(BUDGET, edit).await??;
    Ok(None)
}

pub(crate) async fn callback(bot: Bot, state: AppState, mut query: CallbackQuery) -> Result<()> {
    if query.data.as_deref() == Some(OPEN) {
        let result = open(&bot, &state, &query).await;
        let mut ack = bot.answer_callback_query(query.id);
        if let Ok(Some(text)) = result {
            ack = ack.text(text);
        }
        let _ = timeout(BUDGET, ack).await;
        return result.map(|_| ());
    }
    let parsed = query.data.as_deref().and_then(|data| {
        let mut fields = data.strip_prefix("picker:")?.split(':');
        let id = MessageId(fields.next()?.parse().ok()?);
        let revision = fields.next()?.parse().ok()?;
        let index = fields.next()?.parse().ok()?;
        fields.next().is_none().then_some((id, revision, index))
    });
    if let (
        Some((id, revision, index)),
        Some(teloxide::types::MaybeInaccessibleMessage::Regular(message)),
    ) = (parsed, &mut query.message)
    {
        let menu = state
            .picker_menus
            .entry(&key(message.chat.id, id))
            .get()
            .cloned();
        if let Some(menu) = menu {
            let menu = menu.lock().await;
            if let Some(action) = menu
                .action(query.from.id, revision, index)
                .filter(|_| message.ephemeral_message_id == menu.overlay)
            {
                drop(menu);
                message.id = id;
                query.data = Some(action);
                crate::dispatch_selection(bot, state, query);
                return Ok(());
            }
        }
    }
    let _ = bot
        .answer_callback_query(query.id)
        .text("This selection is no longer available.")
        .await;
    Ok(())
}

pub(crate) async fn update(
    bot: &Bot,
    state: &AppState,
    chat: ChatId,
    id: MessageId,
    text: String,
    markup: InlineKeyboardMarkup,
) -> Result<()> {
    let mut mode = None;
    let menu = state.picker_menus.entry(&key(chat, id)).get().cloned();
    if let Some(menu) = menu {
        let mut menu = menu.lock().await;
        if menu.closed {
            return Ok(());
        }
        menu.revision += 1;
        menu.text.clone_from(&text);
        menu.markup.clone_from(&markup);
        mode = menu.mode;
        if let Some(target) = menu.overlay {
            let mut edit = bot
                .edit_ephemeral_message_text(chat, menu.owner, target)
                .text(text.clone())
                .reply_markup(menu.encoded(id));
            if let Some(mode) = mode {
                edit = edit.parse_mode(mode);
            }
            if matches!(timeout(BUDGET, edit).await, Ok(Ok(_))) {
                return Ok(());
            }
            menu.overlay = None;
            let _ = timeout(
                BUDGET,
                bot.delete_ephemeral_message(chat, menu.owner, target),
            )
            .await;
        }
    }
    let mut edit = bot
        .edit_message_text(chat, id)
        .text(text)
        .reply_markup(markup);
    if let Some(mode) = mode {
        edit = edit.parse_mode(mode);
    }
    timeout(BUDGET, edit).await??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn group_picker_only_opens_for_owner_and_closes_on_completion() {
        use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
        use serde_json::json;
        let api = |method: &str, result: serde_json::Value| {
            ExpectedRequest::new(
                "POST",
                &format!("/bot123:test/{method}"),
                response_with_status(
                    200,
                    serde_json::to_vec(&json!({"ok":true,"result":result})).unwrap(),
                ),
            )
        };
        let chat = json!({"id":-23,"type":"group","title":"test"});
        let anchor = json!({"chat":chat,"date":12,"message_id":33,"text":"choose"});
        let server=TestServer::new(vec![
            api("SendMessage",anchor.clone()).with_body_fragment(b"picker:open"),
            api("SendMessage",json!({"chat":chat,"date":13,"message_id":0,"ephemeral_message_id":29,"text":"Settings"}))
                .with_body_fragment(b"picker:33:0:0")
                .with_body_fragment(br#""callback_query_id":"tap""#),
            api("DeleteEphemeralMessage",json!(true)).with_body_fragment(br#""ephemeral_message_id":29"#)
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let db = crate::db::test_support::init_test_db("picker-owner").await;
        let state = AppState::new(db.clone(), 1, "bot".into());
        let user = json!({"id":17,"is_bot":false,"first_name":"u"});
        let cmd = serde_json::from_value(
            json!({"message_id":25,"date":10,"chat":chat,"from":user,"text":"/q"}),
        )
        .unwrap();
        let id = send(
            &bot,
            &state,
            &cmd,
            "Settings",
            None,
            InlineKeyboardMarkup::new([[InlineKeyboardButton::callback("A", "a")]]),
        )
        .await
        .unwrap()
        .id;
        let mut query: CallbackQuery = serde_json::from_value(
            json!({"id":"tap","from":user,"message":anchor,"chat_instance":"g","data":OPEN}),
        )
        .unwrap();
        query.from.id = UserId(18);
        assert_eq!(
            open(&bot, &state, &query).await.unwrap(),
            Some("Only the requester can change these settings.")
        );
        query.from.id = UserId(17);
        assert_eq!(open(&bot, &state, &query).await.unwrap(), None);
        close(&bot, &state, cmd.chat.id, id).await;
        assert_eq!(state.picker_menus.count(), 0);
        server.join().unwrap();
        db.shutdown().await;
    }

    #[tokio::test]
    async fn fallback_after_overlay_clears_stale_target_deletes_stray_and_preserves_parse_mode() {
        use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
        use serde_json::json;
        let api = |method: &str, status: u16, body: serde_json::Value| {
            ExpectedRequest::new(
                "POST",
                &format!("/bot123:test/{method}"),
                response_with_status(status, serde_json::to_vec(&body).unwrap()),
            )
        };
        let chat = json!({"id":-23,"type":"group","title":"test"});
        let anchor = json!({"chat":chat,"date":12,"message_id":33,"text":"choose"});
        let stray = json!({"chat":chat,"date":13,"message_id":99,"text":"Settings"});
        let server = TestServer::new(vec![
            api(
                "SendMessage",
                200,
                json!({"ok":true,"result":anchor.clone()}),
            ),
            api(
                "SendMessage",
                200,
                json!({"ok":true,"result":{"chat":chat,"date":13,"message_id":0,"ephemeral_message_id":29,"text":"Settings"}}),
            ),
            api("SendMessage", 200, json!({"ok":true,"result":stray})),
            api("DeleteMessage", 200, json!({"ok":true,"result":true}))
                .with_body_fragment(br#""message_id":99"#),
            api(
                "DeleteEphemeralMessage",
                200,
                json!({"ok":true,"result":true}),
            )
            .with_body_fragment(br#""ephemeral_message_id":29"#),
            api(
                "EditMessageText",
                200,
                json!({"ok":true,"result":anchor.clone()}),
            )
            .with_body_fragment(b"name=\"parse_mode\"\r\n\r\nHTML"),
            api(
                "EditMessageText",
                200,
                json!({"ok":true,"result":anchor.clone()}),
            )
            .with_body_fragment(b"<b>Stage 2</b>")
            .with_body_fragment(b"name=\"parse_mode\"\r\n\r\nHTML"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let db = crate::db::test_support::init_test_db("picker-fallback-sync").await;
        let state = AppState::new(db.clone(), 1, "bot".into());
        let user = json!({"id":17,"is_bot":false,"first_name":"u"});
        let cmd = serde_json::from_value(
            json!({"message_id":25,"date":10,"chat":chat,"from":user,"text":"/image"}),
        )
        .unwrap();
        let markup = InlineKeyboardMarkup::new([[InlineKeyboardButton::callback("A", "a")]]);
        let id = send(
            &bot,
            &state,
            &cmd,
            "<b>Stage 1</b>",
            Some(ParseMode::Html),
            markup.clone(),
        )
        .await
        .unwrap()
        .id;
        let query: CallbackQuery = serde_json::from_value(
            json!({"id":"tap","from":user,"message":anchor,"chat_instance":"g","data":OPEN}),
        )
        .unwrap();
        assert_eq!(open(&bot, &state, &query).await.unwrap(), None);
        assert_eq!(open(&bot, &state, &query).await.unwrap(), None);
        update(
            &bot,
            &state,
            cmd.chat.id,
            id,
            "<b>Stage 2</b>".into(),
            markup,
        )
        .await
        .unwrap();
        server.join().unwrap();
        db.shutdown().await;
    }

    #[test]
    fn payload_is_short_and_only_current_owner_and_revision_resolve() {
        let data = "x".repeat(64);
        let menu = Menu {
            owner: UserId(4),
            text: String::new(),
            mode: None,
            markup: InlineKeyboardMarkup::new([[InlineKeyboardButton::callback(
                "test",
                data.clone(),
            )]]),
            revision: 3,
            closed: false,
            overlay: Some(serde_json::from_str("42").unwrap()),
        };
        assert_eq!(menu.action(UserId(4), 3, 0), Some(data));
        assert_eq!(menu.action(UserId(4), 2, 0), None);
        assert_eq!(menu.action(UserId(5), 3, 0), None);
        assert_eq!(menu.action(UserId(4), 3, 1), None);
        let encoded = menu.encoded(MessageId(99));
        assert_eq!(
            encoded.inline_keyboard[0][0].kind,
            InlineKeyboardButtonKind::CallbackData("picker:99:3:0".into())
        );
    }
}
