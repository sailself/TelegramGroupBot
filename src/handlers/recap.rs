//! Annual recap commands and callbacks. Group portraits reply directly in
//! the group with folded sections; private DM portraits stay protected in DM.
pub(crate) mod capsule;
mod delivery;
pub(crate) mod guess;
mod ost;
pub(crate) mod preview;
mod style;
#[cfg(test)]
mod tests;

use std::time::Duration;

use anyhow::{ensure, Result};
use teloxide::prelude::*;
use teloxide::types::{
    InlineKeyboardButton as Button, InlineKeyboardMarkup as Keyboard, MaybeInaccessibleMessage,
    MessageId, ReplyParameters, ThreadId,
};
use tokio::time::{timeout, Instant};

use super::access::{self, command_access_allowed};
use crate::recaps::{Key, Report, Scope};
use crate::state::{AppState, PendingRequests};
use crate::utils::telegram::run_with_status_message;
use crate::Command;

const API_WAIT: Duration = Duration::from_secs(12);
const TTL: Duration = Duration::from_secs(300);
const UNAVAILABLE: &str = "这份年鉴暂时无法领取。请确认已发布并稍后重试。";
const FAILURE: &str = "未能确认年鉴送达，请检查聊天记录后再试。";

#[derive(Clone, PartialEq, Eq)]
pub(crate) enum Pending {
    Menu { user: i64, expires: Instant },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MenuAction {
    Open(Key),
    Guess,
}

fn caller(message: &Message) -> Option<i64> {
    let from = message.from.as_ref()?;
    let user = i64::try_from(from.id.0).ok()?;
    (user > 0
        && !from.is_bot
        && message.sender_chat.is_none()
        && ((message.chat.is_private() && message.chat.id.0 == user)
            || message.chat.is_group()
            || message.chat.is_supergroup()))
    .then_some(user)
}

fn personal(chat_id: i64, user_id: i64) -> Key {
    Key {
        scope_kind: if chat_id < 0 {
            Scope::UserGroup
        } else {
            Scope::UserPrivate
        },
        chat_id,
        user_id,
    }
}

fn group(chat_id: i64) -> Key {
    Key {
        scope_kind: Scope::Group,
        chat_id,
        user_id: 0,
    }
}

fn permitted(user: i64, key: Key) -> bool {
    let action = if key.scope_kind == Scope::Group {
        "group2026"
    } else {
        "my2026"
    };
    command_access_allowed(user, key.chat_id, "recap")
        && command_access_allowed(user, key.chat_id, action)
}

fn guess_permitted(user: i64, chat_id: i64) -> bool {
    chat_id < 0
        && command_access_allowed(user, chat_id, "recap")
        && command_access_allowed(user, chat_id, "guess2026")
}

async fn notice(bot: &Bot, chat: ChatId, text: &str) -> Result<()> {
    timeout(API_WAIT, bot.send_message(chat, text)).await??;
    Ok(())
}

fn menu_key(chat: ChatId, id: MessageId) -> String {
    format!("menu:{}:{}", chat.0, id.0)
}

async fn report_keyboard(state: &AppState, report: &Report, bot_id: u64) -> Option<Keyboard> {
    let mut row = Vec::new();
    if style::has_art_brief(&report.content) {
        row.push(style::switch_button(report.key));
    }
    match report.key.scope_kind {
        Scope::Group => {
            if let Some(button) = ost::ost_button(state, report, bot_id).await {
                row.push(button);
            }
        }
        Scope::UserGroup => {
            if let Some(button) = capsule::group_deep_link_button(&state.bot_username_lower) {
                row.push(button);
            }
        }
        Scope::UserPrivate => {
            row.push(capsule::dm_button());
        }
    }
    (!row.is_empty()).then(|| Keyboard::new([row]))
}

async fn menu(bot: &Bot, state: &AppState, msg: &Message, user: i64) -> Result<()> {
    let chat = msg.chat.id;
    if !access::check_access_control(bot, msg, "recap").await
        || access::panel_open_limited(UserId(user as u64))
    {
        return Ok(());
    }
    let mut rows: Vec<Vec<Button>> = Vec::new();
    let mut primary = Vec::new();
    if permitted(user, personal(chat.0, user)) {
        primary.push(Button::callback(
            if chat.0 < 0 {
                "💌 我在本群的 2026"
            } else {
                "💌 我的私聊年鉴"
            },
            "recap:me",
        ));
    }
    if chat.0 < 0 && permitted(user, group(chat.0)) {
        primary.push(Button::callback("🎨 群聊年鉴", "recap:group"));
    }
    if chat.0 < 0 {
        if !primary.is_empty() {
            rows.push(primary);
        }
        let mut extras = Vec::new();
        if guess_permitted(user, chat.0)
            && state
                .recaps
                .quiz_questions(chat.0)
                .await
                .is_ok_and(|qs| !qs.is_empty())
        {
            extras.push(Button::callback("🎯 本群年度竞猜", "recap:guess"));
        }
        if let Some(button) = capsule::group_deep_link_button(&state.bot_username_lower) {
            extras.push(button);
        }
        if !extras.is_empty() {
            rows.push(extras);
        }
    } else {
        primary.push(capsule::dm_button());
        rows.push(primary);
    }
    if rows.is_empty() {
        return notice(bot, chat, UNAVAILABLE).await;
    }
    let prompt = if chat.0 < 0 {
        "2026 · 选择要打开的年鉴。个人画像将直接在本群折叠回复。"
    } else {
        "2026 · 选择要打开的私聊年鉴或时光胶囊。"
    };
    let mut req = bot
        .send_message(chat, prompt)
        .reply_markup(Keyboard::new(rows));
    if let Some(thread) = msg.thread_id.filter(|_| msg.is_topic_message) {
        req = req.message_thread_id(thread);
    }
    let sent = timeout(API_WAIT, req).await??;
    ensure!(sent.chat.id == chat && sent.id.0 > 0);
    state.recap_requests.insert_with_timeout(
        menu_key(chat, sent.id),
        Pending::Menu {
            user,
            expires: Instant::now() + TTL,
        },
        TTL,
        |_| async {},
    );
    Ok(())
}

fn take_menu(
    requests: &PendingRequests<Pending>,
    msg: &Message,
    user: i64,
    action: &str,
) -> Option<MenuAction> {
    let chat = msg.chat.id;
    let choice = match action {
        "recap:me" if chat.0 == user || chat.0 < 0 => MenuAction::Open(personal(chat.0, user)),
        "recap:group" if chat.0 < 0 => MenuAction::Open(group(chat.0)),
        "recap:guess" if chat.0 < 0 => MenuAction::Guess,
        _ => return None,
    };
    let id = menu_key(chat, msg.id);
    let mut entry = requests.entry(&id);
    if !matches!(entry.get(), Some(Pending::Menu { user: owner, expires }) if *owner == user && *expires > Instant::now())
    {
        return None;
    }
    entry.take()?;
    Some(choice)
}

async fn handle_close(bot: Bot, query: CallbackQuery, owner_raw: &str) -> Result<()> {
    let user = i64::try_from(query.from.id.0).unwrap_or_default();
    let owner = owner_raw.parse::<i64>().ok();
    if query.from.is_bot || user <= 0 || owner != Some(user) {
        let _ = timeout(
            API_WAIT,
            bot.answer_callback_query(query.id)
                .text("只有打开该菜单的本人可以关闭。")
                .show_alert(true),
        )
        .await;
        return Ok(());
    }
    let _ = timeout(API_WAIT, bot.answer_callback_query(query.id)).await;
    if let Some(MaybeInaccessibleMessage::Regular(msg)) = query.message {
        let _ = timeout(API_WAIT, bot.delete_message(msg.chat.id, msg.id)).await;
    }
    Ok(())
}

pub(crate) async fn callback(bot: Bot, state: AppState, query: CallbackQuery) -> Result<()> {
    match query.data.as_deref() {
        Some(data) if data.starts_with("recap:sp:") || data.starts_with("recap:st:") => {
            return style::callback(bot, state, query).await;
        }
        Some("recap:ost") => {
            return ost::callback(bot, state, query).await;
        }
        Some(data) if data.starts_with("recap:cap:") => {
            return capsule::callback(bot, state, query).await;
        }
        Some(data) if data.starts_with("recap:close:") => {
            let owner_raw = data.trim_start_matches("recap:close:").to_owned();
            return handle_close(bot, query, &owner_raw).await;
        }
        _ => {}
    }

    let user = i64::try_from(query.from.id.0).unwrap_or_default();
    let selection = match (query.message, query.data) {
        (Some(MaybeInaccessibleMessage::Regular(msg)), Some(data))
            if user > 0 && !query.from.is_bot =>
        {
            take_menu(&state.recap_requests, &msg, user, &data)
                .filter(|choice| match choice {
                    MenuAction::Open(key) => permitted(user, *key),
                    MenuAction::Guess => guess_permitted(user, msg.chat.id.0),
                })
                .map(|choice| (choice, msg))
        }
        _ => None,
    };
    let Some((choice, msg)) = selection else {
        let _ = bot
            .answer_callback_query(query.id)
            .text("请发送 /recap 打开自己的年鉴菜单。")
            .await;
        return Ok(());
    };
    if access::is_rate_limited(user) {
        let _ = bot
            .answer_callback_query(query.id)
            .text("请稍后再试。")
            .await;
        return Ok(());
    }
    let _ = timeout(API_WAIT, bot.answer_callback_query(query.id)).await;
    let _ = timeout(API_WAIT, bot.delete_message(msg.chat.id, msg.id)).await;
    match choice {
        MenuAction::Open(key) => open(
            &bot,
            &state,
            key,
            msg.thread_id.filter(|_| msg.is_topic_message),
            None,
        )
        .await
        .map_err(|_| anyhow::anyhow!("yearbook selection failed")),
        MenuAction::Guess => guess::launch_from_menu(&bot, &state, &msg, user)
            .await
            .map_err(|_| anyhow::anyhow!("yearbook quiz launch failed")),
    }
}

pub(crate) async fn command(
    bot: Bot,
    state: AppState,
    msg: Message,
    command: Command,
) -> Result<()> {
    let Some(user) = caller(&msg) else {
        return Ok(());
    };
    let chat = msg.chat.id;
    let key = match command {
        Command::Recap => return menu(&bot, &state, &msg, user).await,
        Command::RecapReload(arg) => {
            if !msg.chat.is_private() || !access::recap_owner(user) {
                return notice(&bot, chat, "此操作仅限年鉴管理员私聊使用。").await;
            }
            let trimmed = arg.trim();
            let text = if trimmed.is_empty() {
                match state.recaps.reload().await {
                    Ok(n) => format!("2026 年鉴已加载，共 {n} 份。"),
                    Err(_) => "年鉴加载失败，请检查文件及校验值。原版本保持不变。".into(),
                }
            } else if let Some(id) = trimmed
                .strip_prefix("withdraw ")
                .and_then(|id| id.trim().parse::<i64>().ok())
                .filter(|id| *id < 0)
            {
                if state.recaps.withdraw(group(id)).await.is_ok() {
                    "已停止该群年鉴及个人画像的后续发放。".into()
                } else {
                    UNAVAILABLE.into()
                }
            } else if let Some(rest) = trimmed.strip_prefix("resume ") {
                let mut parts = rest.split_whitespace();
                match (parts.next(), parts.next(), parts.next()) {
                    (Some(raw_id), Some(edition_id), None)
                        if raw_id.parse::<i64>().ok().is_some_and(|id| id < 0) =>
                    {
                        let id = raw_id.parse::<i64>().expect("checked above");
                        match state.recaps.resume_group(id, edition_id).await {
                            Ok(true) => "已在新版本中恢复该群年鉴发放。个人撤回记录不受影响。".into(),
                            Ok(false) => "该群当前未处于暂停状态。".into(),
                            Err(_) => "无法恢复该群：请确认已加载新的已审核版本，且版本号与当前版本一致且未被暂停。".into(),
                        }
                    }
                    _ => "用法：/recap_reload、/recap_reload withdraw <群 ID> 或 /recap_reload resume <群 ID> <版本 ID>".into(),
                }
            } else {
                "用法：/recap_reload、/recap_reload withdraw <群 ID> 或 /recap_reload resume <群 ID> <版本 ID>".into()
            };
            return notice(&bot, chat, &text).await;
        }
        Command::Group2026 if chat.0 < 0 => group(chat.0),
        Command::Group2026 => return notice(&bot, chat, "请在对应群聊中发送 /group2026。").await,
        Command::My2026(arg) => {
            let key = personal(chat.0, user);
            match arg.trim() {
                "" => key,
                "withdraw confirm" => {
                    if access::check_rate_limited(&bot, &msg, user).await {
                        return Ok(());
                    }
                    let text = if state.recaps.withdraw(key).await.is_ok() {
                        "已停止发放你在当前聊天中的个人画像。已发送的消息不受影响。"
                    } else {
                        UNAVAILABLE
                    };
                    return notice(&bot, chat, text).await;
                }
                "withdraw" => return notice(&bot, chat, "如要永久停止发放你在当前聊天中的个人画像，请发送 /my2026 withdraw confirm。群画卷中的内容请联系管理员处理。").await,
                _ => return notice(&bot, chat, "请直接发送 /my2026 领取自己的年鉴。").await,
            }
        }
        _ => return Ok(()),
    };
    if !permitted(user, key) {
        return notice(&bot, chat, "当前无法使用此年鉴。").await;
    }
    if access::check_rate_limited(&bot, &msg, user).await {
        return Ok(());
    }
    open(
        &bot,
        &state,
        key,
        msg.thread_id.filter(|_| msg.is_topic_message),
        Some(msg.id),
    )
    .await
    .map_err(|_| anyhow::anyhow!("yearbook request failed"))
}

async fn send_status(
    bot: &Bot,
    dest: ChatId,
    thread: Option<ThreadId>,
    reply_to: Option<MessageId>,
    protect: bool,
    text: &str,
) -> Result<MessageId> {
    let mut request = bot.send_message(dest, text).protect_content(protect);
    if let Some(id) = reply_to {
        request = request.reply_parameters(ReplyParameters::new(id).allow_sending_without_reply());
    }
    if let Some(thread) = thread {
        request = request.message_thread_id(thread);
    }
    let sent = timeout(API_WAIT, request).await??;
    ensure!(sent.chat.id == dest && sent.id.0 > 0);
    Ok(sent.id)
}

async fn open(
    bot: &Bot,
    state: &AppState,
    key: Key,
    thread: Option<ThreadId>,
    reply_to: Option<MessageId>,
) -> Result<()> {
    let dest = ChatId(key.chat_id);
    let Some(report) = state.recaps.lookup(key).await? else {
        return notice(bot, dest, UNAVAILABLE).await;
    };
    let bot_id = u64::try_from(state.bot_user_id)?;
    let markup = report_keyboard(state, &report, bot_id).await;
    if key.scope_kind == Scope::Group {
        if delivery::deliver(bot, state, thread, dest, report, reply_to, markup, false)
            .await
            .is_err()
        {
            return notice(bot, dest, FAILURE).await;
        }
        return Ok(());
    }
    if key.scope_kind == Scope::UserGroup && !report.content.group_public {
        return notice(
            bot,
            dest,
            "你在本群的个人画像尚未通过群内公开发放审核，暂不公开发送。",
        )
        .await;
    }
    if !state.recaps.current(&report).await? {
        return notice(bot, dest, UNAVAILABLE).await;
    }
    let (status_text, protect, force_fold) = match key.scope_kind {
        Scope::UserGroup => ("正在打开你在本群的 2026 年鉴…", false, true),
        Scope::UserPrivate => ("正在打开你的 2026 私聊年鉴…", true, false),
        Scope::Group => unreachable!("handled above"),
    };
    let status = send_status(bot, dest, thread, reply_to, protect, status_text).await?;
    run_with_status_message(bot, dest, status, FAILURE, async {
        delivery::deliver(
            bot, state, thread, dest, report, reply_to, markup, force_fold,
        )
        .await
        .map_err(|_| anyhow::anyhow!("yearbook delivery failed"))?;
        let _ = timeout(API_WAIT, bot.delete_message(dest, status)).await;
        Ok(())
    })
    .await
}
