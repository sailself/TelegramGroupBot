//! The delivery destination never determines the source of a portrait.
mod delivery;
pub(crate) mod preview;
#[cfg(test)]
mod tests;

use std::time::Duration;

use anyhow::{ensure, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use teloxide::prelude::*;
use teloxide::types::{
    EphemeralMessageParameters, InlineKeyboardButton as Button, InlineKeyboardMarkup as Keyboard,
    MaybeInaccessibleMessage, MessageId, ThreadId,
};
use teloxide::{ApiError, RequestError};
use tokio::time::{timeout, Instant};

use super::access::{self, command_access_allowed};
use crate::recaps::{Key, Report, Scope};
use crate::state::{AppState, PendingRequests};
use crate::utils::telegram::run_with_status_message;
use crate::Command;

const API_WAIT: Duration = Duration::from_secs(12);
const TTL: Duration = Duration::from_secs(300);
const UNAVAILABLE: &str = "这份年鉴暂时无法领取。请确认已发布并稍后重试。";
const EXPIRED: &str = "领取链接无效或已过期，请回到原群重新发送 /my2026。";
const START_FIRST: &str = "请先在私聊中启动机器人，再回到本群发送 /my2026。";
const FAILURE: &str = "未能确认年鉴送达，请检查聊天记录后再试。";

#[derive(Clone, PartialEq, Eq)]
pub(crate) enum Pending {
    Menu {
        user: i64,
        expires: Instant,
    },
    Handoff {
        key: Key,
        edition: String,
        expires: Instant,
    },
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

async fn member(bot: &Bot, key: Key) -> bool {
    let owner = UserId(key.user_id as u64);
    matches!(
        timeout(API_WAIT, bot.get_chat_member(ChatId(key.chat_id), owner)).await,
        Ok(Ok(m)) if m.user.id == owner && !m.user.is_bot && m.kind.is_present()
    )
}

async fn can_deliver(bot: &Bot, state: &AppState, report: &Report) -> Result<bool> {
    if report.key.scope_kind == Scope::UserGroup && !member(bot, report.key).await {
        return Ok(false);
    }
    state.recaps.current(report).await
}

async fn notice(bot: &Bot, chat: ChatId, text: &str) -> Result<()> {
    timeout(API_WAIT, bot.send_message(chat, text)).await??;
    Ok(())
}

fn menu_key(chat: ChatId, id: MessageId) -> String {
    format!("menu:{}:{}", chat.0, id.0)
}

async fn menu(bot: &Bot, state: &AppState, msg: &Message, user: i64) -> Result<()> {
    let chat = msg.chat.id;
    if !access::check_access_control(bot, msg, "recap").await
        || access::panel_open_limited(UserId(user as u64))
    {
        return Ok(());
    }
    let mut choices = Vec::new();
    if permitted(user, personal(chat.0, user)) {
        choices.push(Button::callback(
            if chat.0 < 0 {
                "💌 我在本群的 2026"
            } else {
                "💌 我的私聊年鉴"
            },
            "recap:me",
        ));
    }
    if chat.0 < 0 && permitted(user, group(chat.0)) {
        choices.push(Button::callback("🎨 群聊年鉴", "recap:group"));
    }
    if choices.is_empty() {
        return notice(bot, chat, UNAVAILABLE).await;
    }
    let mut req = bot
        .send_message(chat, "2026 · 选择要打开的年鉴。个人画像只在私聊中送达。")
        .reply_markup(Keyboard::new([choices]));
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
) -> Option<Key> {
    let chat = msg.chat.id;
    let key = match action {
        "recap:me" if chat.0 == user || chat.0 < 0 => personal(chat.0, user),
        "recap:group" if chat.0 < 0 => group(chat.0),
        _ => return None,
    };
    let id = menu_key(chat, msg.id);
    let mut entry = requests.entry(&id);
    if !matches!(entry.get(), Some(Pending::Menu{user:owner,expires}) if *owner==user && *expires>Instant::now())
    {
        return None;
    }
    entry.take()?;
    Some(key)
}

pub(crate) async fn callback(bot: Bot, state: AppState, query: CallbackQuery) -> Result<()> {
    let user = i64::try_from(query.from.id.0).unwrap_or_default();
    let selection = match (query.message, query.data) {
        (Some(MaybeInaccessibleMessage::Regular(msg)), Some(data))
            if user > 0 && !query.from.is_bot =>
        {
            take_menu(&state.recap_requests, &msg, user, &data)
                .filter(|key| permitted(user, *key))
                .map(|key| (key, msg))
        }
        _ => None,
    };
    let Some((key, msg)) = selection else {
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
    open(
        &bot,
        &state,
        key,
        msg.thread_id.filter(|_| msg.is_topic_message),
    )
    .await
    .map_err(|_| anyhow::anyhow!("yearbook selection failed"))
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
    )
    .await
    .map_err(|_| anyhow::anyhow!("yearbook request failed"))
}

async fn open(bot: &Bot, state: &AppState, key: Key, thread: Option<ThreadId>) -> Result<()> {
    let source = ChatId(key.chat_id);
    let Some(report) = state.recaps.lookup(key).await? else {
        return notice(bot, source, UNAVAILABLE).await;
    };
    if key.scope_kind == Scope::Group {
        if delivery::deliver(bot, state, thread, source, report)
            .await
            .is_err()
        {
            return notice(bot, source, FAILURE).await;
        }
        return Ok(());
    }
    if !can_deliver(bot, state, &report).await? {
        return notice(bot, source, UNAVAILABLE).await;
    }
    send_private(bot, state, report, false).await
}

fn needs_start(err: &RequestError) -> bool {
    match err {
        RequestError::Api(
            ApiError::CantInitiateConversation | ApiError::ChatNotFound | ApiError::BotBlocked,
        ) => true,
        RequestError::Api(ApiError::Unknown(s)) => {
            s == "Forbidden: bot can't initiate conversation with a user"
        }
        _ => false,
    }
}

async fn send_private(bot: &Bot, state: &AppState, report: Report, redeemed: bool) -> Result<()> {
    let key = report.key;
    let dest = ChatId(key.user_id);
    let status = match timeout(
        API_WAIT,
        bot.send_message(dest, "正在打开你的 2026 年鉴…")
            .protect_content(true),
    )
    .await
    {
        Ok(Ok(sent)) if sent.chat.id == dest && sent.chat.is_private() && sent.id.0 > 0 => sent.id,
        Ok(Err(e)) if !redeemed && key.scope_kind == Scope::UserGroup && needs_start(&e) => {
            return offer_link(bot, state, &report).await;
        }
        _ if !redeemed && key.scope_kind == Scope::UserGroup => {
            return notice(bot, ChatId(key.chat_id), FAILURE).await
        }
        _ => anyhow::bail!("private status unavailable"),
    };
    run_with_status_message(bot, dest, status, FAILURE, async {
        delivery::deliver(bot, state, None, dest, report)
            .await
            .map_err(|_| anyhow::anyhow!("private yearbook delivery failed"))?;
        let _ = timeout(API_WAIT, bot.delete_message(dest, status)).await;
        Ok(())
    })
    .await
}

fn link_token() -> Result<String> {
    let mut bytes = [0u8; 24];
    getrandom::fill(&mut bytes).map_err(|_| anyhow::anyhow!("handoff unavailable"))?;
    Ok(format!("recap_{}", URL_SAFE_NO_PAD.encode(bytes)))
}

async fn offer_link(bot: &Bot, state: &AppState, report: &Report) -> Result<()> {
    let chat = ChatId(report.key.chat_id);
    let owner = UserId(report.key.user_id as u64);
    let request = bot
        .send_message(chat, START_FIRST)
        .ephemeral_message_parameters(EphemeralMessageParameters::for_user(owner))
        .protect_content(true);
    let Ok(Ok(sent)) = timeout(API_WAIT, request).await else {
        return notice(bot, chat, START_FIRST).await;
    };
    let Some(id) = super::social::private_id(&sent, chat, owner) else {
        return Ok(());
    };
    let username = &state.bot_username_lower;
    if username.is_empty()
        || !username
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Ok(());
    }
    let token = link_token()?;
    let url = url::Url::parse(&format!("https://t.me/{username}?start={token}"))?;
    state.recap_requests.insert_with_timeout(
        token,
        Pending::Handoff {
            key: report.key,
            edition: report.edition_id.clone(),
            expires: Instant::now() + TTL,
        },
        TTL,
        |_| async {},
    );
    timeout(
        API_WAIT,
        bot.edit_ephemeral_message_text(chat, owner, id)
            .text("请在 5 分钟内打开私聊并点击「开始」。如果已屏蔽机器人，请先解除屏蔽。")
            .reply_markup(Keyboard::new([[Button::url("💌 私聊领取我的年鉴", url)]])),
    )
    .await??;
    Ok(())
}

fn matching_link(
    requests: &PendingRequests<Pending>,
    token: &str,
    user: i64,
    consume: bool,
) -> Option<(Key, String)> {
    let mut entry = requests.entry(token);
    let Pending::Handoff {
        key,
        edition,
        expires,
    } = entry.get()?
    else {
        return None;
    };
    if key.scope_kind != Scope::UserGroup || key.user_id != user || *expires <= Instant::now() {
        return None;
    }
    let result = (*key, edition.clone());
    if consume {
        entry.take()?;
    }
    Some(result)
}

pub(crate) async fn redeem(bot: Bot, state: AppState, msg: Message, payload: String) -> Result<()> {
    let Some(user) = caller(&msg).filter(|_| msg.chat.is_private()) else {
        return Ok(());
    };
    let token = payload.trim();
    let Some((key, edition)) = matching_link(&state.recap_requests, token, user, false) else {
        return notice(&bot, msg.chat.id, EXPIRED).await;
    };
    let Some(report) = state
        .recaps
        .lookup(key)
        .await?
        .filter(|r| r.edition_id == edition && permitted(user, key))
    else {
        return notice(&bot, msg.chat.id, EXPIRED).await;
    };
    if !can_deliver(&bot, &state, &report).await?
        || matching_link(&state.recap_requests, token, user, true).is_none()
    {
        return notice(&bot, msg.chat.id, EXPIRED).await;
    }
    send_private(&bot, &state, report, true)
        .await
        .map_err(|_| anyhow::anyhow!("private handoff failed"))
}
