//! DM-only encrypted 2026 time capsule flow.
//!
//! Never log message text, capsule plaintext, passphrases, or `RECAP_CAPSULE_KEY`.
//! Never send capsule contents to any LLM or external publishing service.
//! Passphrases are processed transiently in memory only and never persisted.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use teloxide::prelude::*;
use teloxide::types::{InlineKeyboardButton, InlineKeyboardMarkup, MaybeInaccessibleMessage};
use tokio::time::{timeout, Instant};
use zeroize::Zeroizing;

use crate::recaps::capsule_crypto::{
    self, CAPSULE_OPEN_AFTER, CAPSULE_YEAR, MODE_PASSPHRASE, MODE_SERVER,
};
use crate::recaps::CapsuleRecord;
use crate::state::{AppState, PendingRequests};
use crate::utils::ttl_cache::TtlCache;

const API_WAIT: Duration = Duration::from_secs(12);
const TTL: Duration = Duration::from_secs(300);
const UNLOCK_MIN_INTERVAL: Duration = Duration::from_secs(2);
const UNLOCK_THROTTLE_TTL: Duration = Duration::from_secs(30);
const MAX_NOTE_CHARS: usize = 2000;
const MIN_PASSPHRASE_CHARS: usize = 4;
const MAX_PASSPHRASE_CHARS: usize = 256;
const LOCKOUT_THRESHOLD: i64 = 3;
const EXTENDED_LOCKOUT_THRESHOLD: i64 = 6;
const LOCKOUT_DURATION_SECS: i64 = 900;
const EXTENDED_LOCKOUT_SECS: i64 = 3600;

const CANCEL_DATA: &str = "recap:cap:cancel";
const MENU_DATA: &str = "recap:cap:menu";
const DELETE_CONFIRM_PREFIX: &str = "recap:cap:del_ok:";
const REPLACE_SERVER_PREFIX: &str = "recap:cap:rep:s:";
const REPLACE_PASS_PREFIX: &str = "recap:cap:rep:p:";
const OPEN_DATE_SHORT: &str = "2027-12-25";

#[derive(Clone, Copy, PartialEq, Eq)]
enum CapsuleMode {
    Server,
    Passphrase,
}

#[derive(Clone, PartialEq, Eq)]
struct CapsuleRevision {
    sealed_at: String,
    nonce: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq)]
enum ExpectedCapsule {
    Absent,
    Revision(CapsuleRevision),
}

impl ExpectedCapsule {
    fn as_pair(&self) -> Option<(&str, &[u8])> {
        match self {
            Self::Absent => None,
            Self::Revision(rev) => Some((rev.sealed_at.as_str(), rev.nonce.as_slice())),
        }
    }
}

// Intentionally does not derive Debug so sensitive state cannot be logged.
enum PendingCapsule {
    Note {
        mode: CapsuleMode,
        expected: ExpectedCapsule,
    },
    NewPassphrase {
        note: Zeroizing<String>,
        expected: ExpectedCapsule,
    },
    UnlockPassphrase,
    Processing,
}

struct PendingDelete {
    user_id: i64,
    sealed_at: String,
    nonce: Vec<u8>,
}

struct PendingReplace {
    user_id: i64,
    revision: CapsuleRevision,
}

#[derive(Clone)]
pub(crate) struct CapsuleSessions {
    sessions: PendingRequests<PendingCapsule>,
    deletes: PendingRequests<PendingDelete>,
    replaces: PendingRequests<PendingReplace>,
    unlock_throttle: Arc<Mutex<TtlCache<i64, Instant>>>,
}

impl Default for CapsuleSessions {
    fn default() -> Self {
        Self {
            sessions: PendingRequests::new(),
            deletes: PendingRequests::new(),
            replaces: PendingRequests::new(),
            unlock_throttle: Arc::new(Mutex::new(TtlCache::new(UNLOCK_THROTTLE_TTL, 512))),
        }
    }
}

struct ProcessingGuard<'a> {
    sessions: &'a PendingRequests<PendingCapsule>,
    key: String,
    armed: bool,
}

impl<'a> ProcessingGuard<'a> {
    fn new(sessions: &'a PendingRequests<PendingCapsule>, key: String) -> Self {
        Self {
            sessions,
            key,
            armed: true,
        }
    }

    fn finish_with(&mut self, next: Option<PendingCapsule>) {
        self.armed = false;
        match next {
            Some(session) => {
                self.sessions
                    .insert_with_timeout(self.key.clone(), session, TTL, |_| async {});
            }
            None => {
                self.sessions.entry(&self.key).take();
            }
        }
    }
}

impl Drop for ProcessingGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut entry = self.sessions.entry(&self.key);
            if matches!(entry.get(), Some(PendingCapsule::Processing)) {
                entry.take();
            }
        }
    }
}

fn session_key(user: i64) -> String {
    user.to_string()
}

fn store_session(state: &AppState, user: i64, session: PendingCapsule) {
    state
        .recap_capsules
        .sessions
        .insert_with_timeout(session_key(user), session, TTL, |_| async {});
}

fn clear_session(state: &AppState, user: i64) {
    state
        .recap_capsules
        .sessions
        .entry(&session_key(user))
        .take();
}

fn is_processing(state: &AppState, user: i64) -> bool {
    matches!(
        state
            .recap_capsules
            .sessions
            .entry(&session_key(user))
            .get(),
        Some(PendingCapsule::Processing)
    )
}

fn random_token() -> Result<String> {
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).map_err(|_| anyhow::anyhow!("randomness unavailable"))?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

fn cancel_keyboard() -> InlineKeyboardMarkup {
    InlineKeyboardMarkup::new([[InlineKeyboardButton::callback("✖️ 取消", CANCEL_DATA)]])
}

fn close_button(user: i64) -> InlineKeyboardButton {
    InlineKeyboardButton::callback("✖️ 关闭", format!("recap:close:{user}"))
}

fn date_prefix(timestamp: &str) -> &str {
    timestamp
        .get(..10)
        .filter(|s| s.is_ascii())
        .unwrap_or("未知")
}

fn active_lock_until(record: &CapsuleRecord, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let raw = record.locked_until.as_deref()?;
    let target = DateTime::parse_from_rfc3339(raw).ok()?.with_timezone(&Utc);
    (now < target).then_some(target)
}

fn format_lockout_message(until: DateTime<Utc>) -> String {
    format!(
        "口令错误次数过多，解封已暂时锁定至 {} UTC。期间你仍可重新封存或销毁胶囊。",
        until.format("%Y-%m-%d %H:%M")
    )
}

fn check_and_record_throttle(state: &AppState, user: i64, now: Instant) -> bool {
    let mut throttle = state.recap_capsules.unlock_throttle.lock();
    if throttle
        .get(&user)
        .is_some_and(|last| now.duration_since(last) < UNLOCK_MIN_INTERVAL)
    {
        return false;
    }
    throttle.insert(user, now);
    true
}

fn mode_selection_view(
    replacing: Option<(&str, &str)>,
    user: i64,
) -> (String, InlineKeyboardMarkup) {
    let server_enabled = capsule_crypto::server_key_available();
    let heading = match replacing {
        Some((_, sealed_date)) => format!("✏️ 重新封存 2026 时光胶囊（替换 {sealed_date} 版本）"),
        None => "💌 2026 时光胶囊".to_owned(),
    };
    let mut text = format!(
        "{heading}\n\
         写一段话给一年后的自己，预计 {OPEN_DATE_SHORT} 开启（期间你也可以随时提前查看或销毁）。\n\
         \n\
         请选择加密方式：\n\
         • 标准加密（服务端密钥）：正文加密存库，不落明文，不用记口令。\n\
         • 口令加密模式（不保存口令）：使用你的口令经 Argon2id + ChaCha20-Poly1305 加密存库；机器人仅在加密/解密瞬间于内存中处理，不会将明文或口令写入数据库或日志；忘记口令将无法找回。"
    );
    if !server_enabled {
        text.push_str("\n\n当前服务器尚未启用标准加密，目前仅支持口令加密模式。");
    }
    let (server_cb, pass_cb) = match replacing {
        Some((token, _)) => (
            format!("{REPLACE_SERVER_PREFIX}{token}"),
            format!("{REPLACE_PASS_PREFIX}{token}"),
        ),
        None => (
            "recap:cap:new:server".to_owned(),
            "recap:cap:new:pass".to_owned(),
        ),
    };
    let mut rows = Vec::new();
    if server_enabled {
        rows.push(vec![InlineKeyboardButton::callback(
            "🔐 标准加密（推荐·不用记口令）",
            server_cb,
        )]);
    }
    rows.push(vec![InlineKeyboardButton::callback(
        "🗝️ 口令加密模式（不保存口令）",
        pass_cb,
    )]);
    rows.push(vec![if replacing.is_some() {
        InlineKeyboardButton::callback("✖️ 取消", CANCEL_DATA)
    } else {
        close_button(user)
    }]);
    (text, InlineKeyboardMarkup::new(rows))
}

fn note_prompt_text(mode: CapsuleMode) -> &'static str {
    match mode {
        CapsuleMode::Server => {
            "🔐 请在 5 分钟内发送你要封存的内容（纯文字，1–2000 字）。\n\
             收到后将使用标准加密封存，并尝试撤回你的原消息。"
        }
        CapsuleMode::Passphrase => {
            "🗝️ 请在 5 分钟内发送你要封存的内容（纯文字，1–2000 字）。\n\
             下一步将请你设置口令。\n\
             说明：口令加密模式仅在加密/解密瞬间于内存中处理明文和口令，不会写入数据库或日志；但忘记口令后无法找回。"
        }
    }
}

fn save_conflict_text(expected: &ExpectedCapsule) -> &'static str {
    match expected {
        ExpectedCapsule::Absent => {
            "你已经封存了新的 2026 时光胶囊，本次内容未覆盖已有记录。原消息已尝试撤回，如需替换请从 /recap 选择「重新封存」。"
        }
        ExpectedCapsule::Revision(_) => {
            "你的 2026 时光胶囊在填写期间已被更新或删除，本次内容未覆盖最新记录。原消息已尝试撤回，如需修改请从 /recap 重新操作。"
        }
    }
}

async fn send_protected(
    bot: &Bot,
    chat_id: ChatId,
    text: &str,
    markup: Option<InlineKeyboardMarkup>,
) -> Result<()> {
    let mut req = bot.send_message(chat_id, text).protect_content(true);
    if let Some(keyboard) = markup {
        req = req.reply_markup(keyboard);
    }
    timeout(API_WAIT, req).await??;
    Ok(())
}

async fn delete_user_message_best_effort(bot: &Bot, msg: &Message) {
    let _ = timeout(API_WAIT, bot.delete_message(msg.chat.id, msg.id)).await;
}

pub(super) fn dm_button() -> InlineKeyboardButton {
    InlineKeyboardButton::callback("💌 2026 时光胶囊", MENU_DATA)
}

pub(super) fn group_deep_link_button(bot_username_lower: &str) -> Option<InlineKeyboardButton> {
    if bot_username_lower.is_empty()
        || !bot_username_lower
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    let url = url::Url::parse(&format!(
        "https://t.me/{bot_username_lower}?start=capsule_2026"
    ))
    .ok()?;
    Some(InlineKeyboardButton::url("💌 私聊封存时光胶囊", url))
}

pub(crate) fn has_active_session(state: &AppState, msg: &Message) -> bool {
    msg.chat.is_private()
        && super::caller(msg).is_some_and(|user| {
            state
                .recap_capsules
                .sessions
                .entry(&session_key(user))
                .get()
                .is_some()
        })
}

pub(crate) async fn handle_dm_input(bot: Bot, state: AppState, msg: Message) -> Result<()> {
    try_handle_dm_input(&bot, &state, &msg).await.map(|_| ())
}

pub(crate) async fn start_entry(bot: Bot, state: AppState, msg: Message) -> Result<()> {
    if !msg.chat.is_private() {
        timeout(
            API_WAIT,
            bot.send_message(msg.chat.id, "时光胶囊仅限私聊使用，请点开机器人私聊发送。"),
        )
        .await??;
        return Ok(());
    }
    let Some(user) = super::caller(&msg) else {
        return Ok(());
    };
    if !crate::handlers::access::check_access_control(&bot, &msg, "recap").await
        || crate::handlers::access::panel_open_limited(UserId(user as u64))
    {
        return Ok(());
    }
    open_menu(&bot, &state, user).await
}

pub(super) async fn open_menu(bot: &Bot, state: &AppState, user: i64) -> Result<()> {
    let dest = ChatId(user);
    let Some(record) = state.recaps.get_capsule(CAPSULE_YEAR, user).await? else {
        let (text, keyboard) = mode_selection_view(None, user);
        return send_protected(bot, dest, &text, Some(keyboard)).await;
    };

    let mode_label = match record.mode.as_str() {
        MODE_SERVER => "标准加密（服务端密钥）",
        MODE_PASSPHRASE => "口令加密模式（不保存口令）",
        _ => "未知模式",
    };
    let sealed_date = date_prefix(&record.sealed_at);
    let open_date = date_prefix(if record.open_after.is_empty() {
        CAPSULE_OPEN_AFTER
    } else {
        &record.open_after
    });
    let ready = capsule_crypto::can_open_normally(&record.open_after, Utc::now());
    let first_button = if ready {
        InlineKeyboardButton::callback("🎉 开启时光胶囊", "recap:cap:open")
    } else {
        InlineKeyboardButton::callback("👀 提前拆封查看", "recap:cap:peek")
    };
    let text = format!(
        "💌 你的 2026 时光胶囊已封存\n\
         加密方式：{mode_label}\n\
         封存日期：{sealed_date}\n\
         预计开启：{open_date}\n\
         \n\
         提示：胶囊正文已加密保存，仅在你主动拆封时解密展示。"
    );
    let keyboard = InlineKeyboardMarkup::new(vec![
        vec![first_button],
        vec![
            InlineKeyboardButton::callback("✏️ 重新封存", "recap:cap:replace"),
            InlineKeyboardButton::callback("🗑️ 永久销毁", "recap:cap:del_ask"),
        ],
        vec![close_button(user)],
    ]);
    send_protected(bot, dest, &text, Some(keyboard)).await
}

pub(super) async fn callback(bot: Bot, state: AppState, query: CallbackQuery) -> Result<()> {
    let user = i64::try_from(query.from.id.0).unwrap_or_default();
    let Some((msg, data)) = (match (query.message, query.data) {
        (Some(MaybeInaccessibleMessage::Regular(msg)), Some(data))
            if !query.from.is_bot && user > 0 && msg.chat.is_private() && msg.chat.id.0 == user =>
        {
            Some((msg, data))
        }
        _ => None,
    }) else {
        let _ = timeout(
            API_WAIT,
            bot.answer_callback_query(query.id)
                .text("时光胶囊仅限本人在私聊中操作。")
                .show_alert(true),
        )
        .await;
        return Ok(());
    };

    if !crate::handlers::access::command_access_allowed(user, user, "recap") {
        let _ = timeout(
            API_WAIT,
            bot.answer_callback_query(query.id)
                .text("当前无法使用此功能。")
                .show_alert(true),
        )
        .await;
        return Ok(());
    }

    if is_processing(&state, user) {
        let _ = timeout(
            API_WAIT,
            bot.answer_callback_query(query.id)
                .text("正在处理上一条消息，请稍候。")
                .show_alert(true),
        )
        .await;
        return Ok(());
    }

    let _ = timeout(API_WAIT, bot.answer_callback_query(query.id)).await;
    let dest = msg.chat.id;

    if let Some(token) = data.strip_prefix(DELETE_CONFIRM_PREFIX) {
        let pending = state.recap_capsules.deletes.entry(token).take();
        let Some(pending) = pending.filter(|p| p.user_id == user) else {
            return send_protected(
                &bot,
                dest,
                "该销毁确认已过期或已使用，如需销毁请重新从 /recap 操作。",
                None,
            )
            .await;
        };
        let deleted = state
            .recaps
            .delete_capsule_if_matches(CAPSULE_YEAR, user, &pending.sealed_at, &pending.nonce)
            .await?;
        return if deleted {
            clear_session(&state, user);
            send_protected(&bot, dest, "已永久销毁你的 2026 时光胶囊。", None).await
        } else {
            send_protected(
                &bot,
                dest,
                "该销毁确认已失效（你的时光胶囊已被更新或删除），未执行任何操作。",
                None,
            )
            .await
        };
    }

    if let Some((mode, token)) = data
        .strip_prefix(REPLACE_SERVER_PREFIX)
        .map(|tok| (CapsuleMode::Server, tok))
        .or_else(|| {
            data.strip_prefix(REPLACE_PASS_PREFIX)
                .map(|tok| (CapsuleMode::Passphrase, tok))
        })
    {
        if mode == CapsuleMode::Server && !capsule_crypto::server_key_available() {
            return send_protected(
                &bot,
                dest,
                "当前服务器未启用标准加密，请选择口令加密模式。",
                None,
            )
            .await;
        }
        let pending = state.recap_capsules.replaces.entry(token).take();
        let Some(pending) = pending.filter(|p| p.user_id == user) else {
            return send_protected(
                &bot,
                dest,
                "该重新封存确认已过期或已使用，请从 /recap 重新操作。",
                None,
            )
            .await;
        };
        let current = state.recaps.get_capsule(CAPSULE_YEAR, user).await?;
        let matches_revision = current.is_some_and(|record| {
            record.sealed_at == pending.revision.sealed_at && record.nonce == pending.revision.nonce
        });
        if !matches_revision {
            return send_protected(
                &bot,
                dest,
                "你的时光胶囊已被更新或删除，请从 /recap 重新操作。",
                None,
            )
            .await;
        }
        clear_session(&state, user);
        send_protected(&bot, dest, note_prompt_text(mode), Some(cancel_keyboard())).await?;
        store_session(
            &state,
            user,
            PendingCapsule::Note {
                mode,
                expected: ExpectedCapsule::Revision(pending.revision),
            },
        );
        return Ok(());
    }

    match data.as_str() {
        MENU_DATA => open_menu(&bot, &state, user).await,
        "recap:cap:new:server" | "recap:cap:new:pass" => {
            let mode = if data == "recap:cap:new:server" {
                CapsuleMode::Server
            } else {
                CapsuleMode::Passphrase
            };
            if mode == CapsuleMode::Server && !capsule_crypto::server_key_available() {
                return send_protected(
                    &bot,
                    dest,
                    "当前服务器未启用标准加密，请选择口令加密模式。",
                    None,
                )
                .await;
            }
            if state
                .recaps
                .get_capsule(CAPSULE_YEAR, user)
                .await?
                .is_some()
            {
                return send_protected(
                    &bot,
                    dest,
                    "你已经封存了 2026 时光胶囊，旧的新建按钮已失效。如需替换，请从 /recap 选择「重新封存」。",
                    None,
                )
                .await;
            }
            clear_session(&state, user);
            send_protected(&bot, dest, note_prompt_text(mode), Some(cancel_keyboard())).await?;
            store_session(
                &state,
                user,
                PendingCapsule::Note {
                    mode,
                    expected: ExpectedCapsule::Absent,
                },
            );
            Ok(())
        }
        "recap:cap:replace" => {
            let Some(record) = state.recaps.get_capsule(CAPSULE_YEAR, user).await? else {
                return open_menu(&bot, &state, user).await;
            };
            let token = random_token()?;
            let sealed_date = date_prefix(&record.sealed_at).to_owned();
            state.recap_capsules.replaces.insert_with_timeout(
                token.clone(),
                PendingReplace {
                    user_id: user,
                    revision: CapsuleRevision {
                        sealed_at: record.sealed_at,
                        nonce: record.nonce,
                    },
                },
                TTL,
                |_| async {},
            );
            let (text, keyboard) = mode_selection_view(Some((&token, &sealed_date)), user);
            if let Err(err) = send_protected(&bot, dest, &text, Some(keyboard)).await {
                state.recap_capsules.replaces.entry(&token).take();
                return Err(err);
            }
            Ok(())
        }
        "recap:cap:open" | "recap:cap:peek" => {
            let Some(record) = state.recaps.get_capsule(CAPSULE_YEAR, user).await? else {
                return open_menu(&bot, &state, user).await;
            };
            match record.mode.as_str() {
                MODE_SERVER => {
                    clear_session(&state, user);
                    let Some(master) = capsule_crypto::server_key() else {
                        return send_protected(
                            &bot,
                            dest,
                            "当前服务器未配置可用密钥，无法解锁这个标准加密胶囊。",
                            None,
                        )
                        .await;
                    };
                    match capsule_crypto::open_server(&master, &record) {
                        Ok(plaintext) => {
                            let text = Zeroizing::new(format!(
                                "💌 你的 2026 时光胶囊：\n\n{}",
                                &*plaintext
                            ));
                            send_protected(&bot, dest, &text, None).await
                        }
                        Err(_) => send_protected(
                            &bot,
                            dest,
                            "无法使用当前服务器密钥解锁这个时光胶囊，可能密钥已更换或数据已损坏。",
                            None,
                        )
                        .await,
                    }
                }
                MODE_PASSPHRASE => {
                    if let Some(until) = active_lock_until(&record, Utc::now()) {
                        clear_session(&state, user);
                        return send_protected(&bot, dest, &format_lockout_message(until), None)
                            .await;
                    }
                    let remaining = LOCKOUT_THRESHOLD - (record.failed_unlocks % LOCKOUT_THRESHOLD);
                    clear_session(&state, user);
                    send_protected(
                        &bot,
                        dest,
                        &format!(
                            "🗝️ 请在 5 分钟内发送你的解锁口令。\n\
                             收到后将尝试撤回口令消息。连续错误将触发暂时锁定（距锁定剩余 {remaining} 次机会）。"
                        ),
                        Some(cancel_keyboard()),
                    )
                    .await?;
                    store_session(&state, user, PendingCapsule::UnlockPassphrase);
                    Ok(())
                }
                _ => {
                    send_protected(
                        &bot,
                        dest,
                        "无法识别该时光胶囊的加密模式，请联系管理员处理。",
                        None,
                    )
                    .await
                }
            }
        }
        "recap:cap:del_ask" => {
            let Some(record) = state.recaps.get_capsule(CAPSULE_YEAR, user).await? else {
                return open_menu(&bot, &state, user).await;
            };
            let token = random_token()?;
            state.recap_capsules.deletes.insert_with_timeout(
                token.clone(),
                PendingDelete {
                    user_id: user,
                    sealed_at: record.sealed_at,
                    nonce: record.nonce,
                },
                TTL,
                |_| async {},
            );
            let keyboard = InlineKeyboardMarkup::new([[
                InlineKeyboardButton::callback(
                    "✅ 确认永久销毁",
                    format!("{DELETE_CONFIRM_PREFIX}{token}"),
                ),
                InlineKeyboardButton::callback("↩️ 返回", MENU_DATA),
            ]]);
            if let Err(err) = send_protected(
                &bot,
                dest,
                "⚠️ 确定要永久销毁当前封存的 2026 时光胶囊吗？此操作无法撤销（仅针对当前版本有效）。",
                Some(keyboard),
            )
            .await
            {
                state.recap_capsules.deletes.entry(&token).take();
                return Err(err);
            }
            Ok(())
        }
        CANCEL_DATA => {
            clear_session(&state, user);
            send_protected(&bot, dest, "已取消时光胶囊操作。", None).await
        }
        _ => Ok(()),
    }
}

pub(crate) async fn try_handle_dm_input(
    bot: &Bot,
    state: &AppState,
    msg: &Message,
) -> Result<bool> {
    if !msg.chat.is_private() {
        return Ok(false);
    }
    let Some(user) = super::caller(msg) else {
        return Ok(false);
    };
    let key = session_key(user);
    let claimed = {
        let mut entry = state.recap_capsules.sessions.entry(&key);
        if matches!(entry.get(), Some(PendingCapsule::Processing)) {
            Some(PendingCapsule::Processing)
        } else {
            entry.replace_without_timeout(PendingCapsule::Processing)
        }
    };
    let Some(session) = claimed else {
        return Ok(false);
    };
    if matches!(session, PendingCapsule::Processing) {
        delete_user_message_best_effort(bot, msg).await;
        send_protected(
            bot,
            msg.chat.id,
            "正在处理上一条时光胶囊消息，请稍候片刻再发送。",
            None,
        )
        .await?;
        return Ok(true);
    }
    let mut guard = ProcessingGuard::new(&state.recap_capsules.sessions, key);
    let dest = msg.chat.id;
    let sensitive_stage = matches!(
        session,
        PendingCapsule::NewPassphrase { .. } | PendingCapsule::UnlockPassphrase
    );

    let Some(raw) = msg.text().map(str::trim).filter(|t| !t.is_empty()) else {
        if sensitive_stage {
            delete_user_message_best_effort(bot, msg).await;
        }
        send_protected(
            bot,
            dest,
            "请发送纯文字内容，或发送 /cancel 取消。",
            Some(cancel_keyboard()),
        )
        .await?;
        guard.finish_with(Some(session));
        return Ok(true);
    };

    if raw == "/cancel" || raw == "取消" {
        if sensitive_stage {
            delete_user_message_best_effort(bot, msg).await;
        }
        guard.finish_with(None);
        send_protected(bot, dest, "已取消时光胶囊操作。", None).await?;
        return Ok(true);
    }

    if raw.starts_with('/') {
        if sensitive_stage {
            delete_user_message_best_effort(bot, msg).await;
        }
        send_protected(
            bot,
            dest,
            "当前正在填写时光胶囊，请发送普通文字，或发送 /cancel 取消。",
            Some(cancel_keyboard()),
        )
        .await?;
        guard.finish_with(Some(session));
        return Ok(true);
    }

    match session {
        PendingCapsule::Processing => unreachable!("handled before guard"),
        PendingCapsule::Note { mode, expected } => {
            let note_len = raw.chars().count();
            if !(1..=MAX_NOTE_CHARS).contains(&note_len) {
                send_protected(
                    bot,
                    dest,
                    "时光胶囊内容需为 1–2000 字，请调整后再发送，或点击取消。",
                    Some(cancel_keyboard()),
                )
                .await?;
                guard.finish_with(Some(PendingCapsule::Note { mode, expected }));
                return Ok(true);
            }
            match mode {
                CapsuleMode::Server => {
                    let Some(master) = capsule_crypto::server_key() else {
                        delete_user_message_best_effort(bot, msg).await;
                        guard.finish_with(None);
                        send_protected(
                            bot,
                            dest,
                            "当前服务器未启用标准加密，本次内容未保存，请从 /recap 重新选择口令加密模式。",
                            None,
                        )
                        .await?;
                        return Ok(true);
                    };
                    let sealed =
                        capsule_crypto::seal_server(&master, CAPSULE_YEAR, user, raw, Utc::now())?;
                    let saved = state
                        .recaps
                        .save_capsule_if_expected(&sealed, expected.as_pair())
                        .await?;
                    delete_user_message_best_effort(bot, msg).await;
                    guard.finish_with(None);
                    if !saved {
                        send_protected(bot, dest, save_conflict_text(&expected), None).await?;
                        return Ok(true);
                    }
                    send_protected(
                        bot,
                        dest,
                        "🔒 你的 2026 时光胶囊已使用标准加密封存！\n\
                         预计开启日期：2027-12-25\n\
                         原消息已尝试为你撤回，随时可在 /recap 中管理。",
                        None,
                    )
                    .await?;
                }
                CapsuleMode::Passphrase => {
                    delete_user_message_best_effort(bot, msg).await;
                    send_protected(
                        bot,
                        dest,
                        "🗝️ 已暂存内容并尝试撤回原消息。\n\
                         请在 5 分钟内发送加密口令（4–256 个字符）。\n\
                         说明：机器人不会保存你的口令；忘记口令将无法找回内容。",
                        Some(cancel_keyboard()),
                    )
                    .await?;
                    guard.finish_with(Some(PendingCapsule::NewPassphrase {
                        note: Zeroizing::new(raw.to_owned()),
                        expected,
                    }));
                }
            }
        }
        PendingCapsule::NewPassphrase { note, expected } => {
            let pass_len = raw.chars().count();
            if !(MIN_PASSPHRASE_CHARS..=MAX_PASSPHRASE_CHARS).contains(&pass_len) {
                delete_user_message_best_effort(bot, msg).await;
                send_protected(
                    bot,
                    dest,
                    "口令长度需为 4–256 个字符，请重新发送，或点击取消。",
                    Some(cancel_keyboard()),
                )
                .await?;
                guard.finish_with(Some(PendingCapsule::NewPassphrase { note, expected }));
                return Ok(true);
            }
            let passphrase = Zeroizing::new(raw.to_owned());
            let sealed = tokio::task::spawn_blocking(move || {
                capsule_crypto::seal_passphrase(&passphrase, CAPSULE_YEAR, user, &note, Utc::now())
            })
            .await
            .map_err(|_| anyhow::anyhow!("capsule encryption task failed"))?
            .map_err(|_| anyhow::anyhow!("capsule encryption failed"))?;
            let saved = state
                .recaps
                .save_capsule_if_expected(&sealed, expected.as_pair())
                .await?;
            delete_user_message_best_effort(bot, msg).await;
            guard.finish_with(None);
            if !saved {
                send_protected(bot, dest, save_conflict_text(&expected), None).await?;
                return Ok(true);
            }
            send_protected(
                bot,
                dest,
                "🗝️ 你的 2026 时光胶囊已使用口令加密模式封存！\n\
                 预计开启日期：2027-12-25\n\
                 口令不会保存到数据库或日志，请务必牢记；忘记后无法找回。\n\
                 原消息与口令已尝试为你撤回，建议你再检查聊天记录确认已删除。\n\
                 随时可在 /recap 中管理。",
                None,
            )
            .await?;
        }
        PendingCapsule::UnlockPassphrase => {
            if !check_and_record_throttle(state, user, Instant::now()) {
                delete_user_message_best_effort(bot, msg).await;
                send_protected(
                    bot,
                    dest,
                    "尝试过快，请等待 2 秒后再试。",
                    Some(cancel_keyboard()),
                )
                .await?;
                guard.finish_with(Some(PendingCapsule::UnlockPassphrase));
                return Ok(true);
            }
            let Some(record) = state.recaps.get_capsule(CAPSULE_YEAR, user).await? else {
                delete_user_message_best_effort(bot, msg).await;
                guard.finish_with(None);
                send_protected(bot, dest, "未找到可解锁的时光胶囊。", None).await?;
                return Ok(true);
            };
            if record.mode != MODE_PASSPHRASE {
                delete_user_message_best_effort(bot, msg).await;
                guard.finish_with(None);
                send_protected(
                    bot,
                    dest,
                    "该时光胶囊当前不是口令加密模式，请从 /recap 重新打开。",
                    None,
                )
                .await?;
                return Ok(true);
            }
            if let Some(until) = active_lock_until(&record, Utc::now()) {
                delete_user_message_best_effort(bot, msg).await;
                guard.finish_with(None);
                send_protected(bot, dest, &format_lockout_message(until), None).await?;
                return Ok(true);
            }
            let previous_failures = record.failed_unlocks;
            let expected_sealed_at = record.sealed_at.clone();
            let expected_nonce = record.nonce.clone();
            let passphrase = Zeroizing::new(raw.to_owned());
            let unlocked = tokio::task::spawn_blocking(move || {
                capsule_crypto::open_passphrase(&passphrase, &record)
            })
            .await
            .map_err(|_| anyhow::anyhow!("capsule decryption task failed"))?;
            delete_user_message_best_effort(bot, msg).await;
            match unlocked {
                Ok(plaintext) => {
                    state
                        .recaps
                        .clear_capsule_unlock_failures(
                            CAPSULE_YEAR,
                            user,
                            &expected_sealed_at,
                            &expected_nonce,
                        )
                        .await?;
                    guard.finish_with(None);
                    let text =
                        Zeroizing::new(format!("💌 你的 2026 时光胶囊：\n\n{}", &*plaintext));
                    send_protected(bot, dest, &text, None).await?;
                }
                Err(_) => {
                    let new_failures = previous_failures + 1;
                    if new_failures % LOCKOUT_THRESHOLD == 0 {
                        let secs = if new_failures >= EXTENDED_LOCKOUT_THRESHOLD {
                            EXTENDED_LOCKOUT_SECS
                        } else {
                            LOCKOUT_DURATION_SECS
                        };
                        let until = Utc::now() + chrono::Duration::seconds(secs);
                        state
                            .recaps
                            .record_capsule_unlock_failure(
                                CAPSULE_YEAR,
                                user,
                                new_failures,
                                Some(&until.to_rfc3339()),
                                &expected_sealed_at,
                                &expected_nonce,
                            )
                            .await?;
                        guard.finish_with(None);
                        send_protected(bot, dest, &format_lockout_message(until), None).await?;
                    } else {
                        state
                            .recaps
                            .record_capsule_unlock_failure(
                                CAPSULE_YEAR,
                                user,
                                new_failures,
                                None,
                                &expected_sealed_at,
                                &expected_nonce,
                            )
                            .await?;
                        let remaining = LOCKOUT_THRESHOLD - (new_failures % LOCKOUT_THRESHOLD);
                        send_protected(
                            bot,
                            dest,
                            &format!("口令错误，距暂时锁定还剩 {remaining} 次机会。"),
                            Some(cancel_keyboard()),
                        )
                        .await?;
                        guard.finish_with(Some(PendingCapsule::UnlockPassphrase));
                    }
                }
            }
        }
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recaps::RecapStore;
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
    use serde_json::json;

    async fn test_state(name: &str) -> (tempfile::TempDir, AppState) {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db(name).await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = Arc::new(RecapStore::new(dir.path().to_owned()));
        (dir, state)
    }

    fn dm_text(user: i64, id: i64, text: &str) -> Message {
        serde_json::from_value(json!({
            "message_id": id,
            "date": 100,
            "chat": {"id": user, "type": "private", "first_name": "Reader"},
            "from": {"id": user, "first_name": "Reader", "is_bot": false},
            "text": text
        }))
        .unwrap()
    }

    fn dm_photo(user: i64, id: i64) -> Message {
        serde_json::from_value(json!({
            "message_id": id,
            "date": 100,
            "chat": {"id": user, "type": "private", "first_name": "Reader"},
            "from": {"id": user, "first_name": "Reader", "is_bot": false},
            "photo": [{"file_id": "p1", "file_unique_id": "u1", "width": 10, "height": 10}]
        }))
        .unwrap()
    }

    fn group_text(chat: i64, user: i64, id: i64, text: &str) -> Message {
        serde_json::from_value(json!({
            "message_id": id,
            "date": 100,
            "chat": {"id": chat, "type": "group", "title": "Test"},
            "from": {"id": user, "first_name": "Reader", "is_bot": false},
            "text": text
        }))
        .unwrap()
    }

    fn callback_query(
        from_id: i64,
        is_bot: bool,
        chat_id: i64,
        chat_type: &str,
        data: &str,
    ) -> CallbackQuery {
        let mut chat = json!({"id": chat_id, "type": chat_type});
        if chat_type == "private" {
            chat["first_name"] = json!("Reader");
        } else {
            chat["title"] = json!("Test");
        }
        serde_json::from_value(json!({
            "id": "cbq1",
            "from": {"id": from_id, "is_bot": is_bot, "first_name": "Reader"},
            "chat_instance": "inst",
            "message": {
                "message_id": 50,
                "date": 100,
                "chat": chat,
                "text": "menu"
            },
            "data": data
        }))
        .unwrap()
    }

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

    fn send_dm_expect(user: i64, fragment: &str) -> ExpectedRequest {
        api(
            "SendMessage",
            json!({
                "message_id": 77,
                "chat": {"id": user, "type": "private", "first_name": "Reader"},
                "date": 110,
                "text": "ok"
            }),
        )
        .with_body_fragment(br#""protect_content":true"#)
        .with_body_fragment(fragment.as_bytes())
    }

    fn delete_expect() -> ExpectedRequest {
        api("DeleteMessage", json!(true))
    }

    fn answer_expect() -> ExpectedRequest {
        api("AnswerCallbackQuery", json!(true))
    }

    #[test]
    fn mode_wording_never_claims_zero_knowledge() {
        let (text, kb) = mode_selection_view(None, 10);
        assert!(!text.contains("零知识"));
        assert!(!text.contains("即使服务器管理员也无法解密"));
        assert!(text.contains("口令加密模式"));
        let serialized = serde_json::to_string(&kb).unwrap();
        assert!(!serialized.contains("零知识"));
    }

    #[test]
    fn buttons_validate_bot_username() {
        let dm = dm_button();
        assert_eq!(dm.text, "💌 2026 时光胶囊");
        assert!(group_deep_link_button("my_bot_2026").is_some());
        assert!(group_deep_link_button("").is_none());
        assert!(group_deep_link_button("bad-name").is_none());
        assert!(group_deep_link_button("bad?x=1").is_none());
    }

    #[tokio::test]
    async fn try_handle_dm_input_ignores_idle_and_groups() {
        let (_dir, state) = test_state("capsule-idle").await;
        let server = TestServer::new(vec![]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());

        assert!(!try_handle_dm_input(&bot, &state, &dm_text(10, 1, "hello"))
            .await
            .unwrap());

        store_session(
            &state,
            10,
            PendingCapsule::Note {
                mode: CapsuleMode::Passphrase,
                expected: ExpectedCapsule::Absent,
            },
        );
        assert!(
            !try_handle_dm_input(&bot, &state, &group_text(-100, 10, 2, "hello"))
                .await
                .unwrap()
        );
        assert_eq!(state.recap_capsules.sessions.count(), 1);

        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn processing_state_intercepts_concurrent_input_and_guard_cleans_up() {
        let (_dir, state) = test_state("capsule-processing").await;
        let server = TestServer::new(vec![
            answer_expect().with_body_fragment("正在处理上一条消息".as_bytes()),
            delete_expect(),
            send_dm_expect(10, "正在处理上一条时光胶囊消息"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());

        store_session(&state, 10, PendingCapsule::Processing);
        assert!(has_active_session(&state, &dm_text(10, 1, "secret")));
        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, 10, "private", MENU_DATA),
        )
        .await
        .unwrap();
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 2, "second-secret"))
                .await
                .unwrap()
        );
        assert!(is_processing(&state, 10));

        {
            let _guard = ProcessingGuard::new(&state.recap_capsules.sessions, session_key(10));
        }
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn active_session_handles_non_text_slash_and_cancel() {
        let (_dir, state) = test_state("capsule-cancel").await;
        let server = TestServer::new(vec![
            send_dm_expect(10, "请发送纯文字内容"),
            delete_expect(),
            send_dm_expect(10, "当前正在填写时光胶囊"),
            send_dm_expect(10, "已取消时光胶囊操作"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());

        store_session(
            &state,
            10,
            PendingCapsule::Note {
                mode: CapsuleMode::Passphrase,
                expected: ExpectedCapsule::Absent,
            },
        );
        assert!(try_handle_dm_input(&bot, &state, &dm_photo(10, 1))
            .await
            .unwrap());
        assert_eq!(state.recap_capsules.sessions.count(), 1);

        store_session(&state, 10, PendingCapsule::UnlockPassphrase);
        assert!(try_handle_dm_input(&bot, &state, &dm_text(10, 2, "/help"))
            .await
            .unwrap());
        assert_eq!(state.recap_capsules.sessions.count(), 1);

        store_session(
            &state,
            10,
            PendingCapsule::Note {
                mode: CapsuleMode::Passphrase,
                expected: ExpectedCapsule::Absent,
            },
        );
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 3, "/cancel"))
                .await
                .unwrap()
        );
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn delete_confirmation_is_single_use_and_revision_bound() {
        let (_dir, state) = test_state("capsule-del-rev").await;
        let v1 = CapsuleRecord {
            year: CAPSULE_YEAR,
            user_id: 10,
            mode: MODE_SERVER.into(),
            kdf_salt: None,
            kdf_params: None,
            nonce: vec![1; 12],
            ciphertext: vec![2; 32],
            sealed_at: "2026-12-26T00:00:00Z".into(),
            open_after: CAPSULE_OPEN_AFTER.into(),
            failed_unlocks: 0,
            locked_until: None,
        };
        assert!(state
            .recaps
            .save_capsule_if_expected(&v1, None)
            .await
            .unwrap());
        let token = "tok_rev_1".to_owned();
        state.recap_capsules.deletes.insert(
            token.clone(),
            PendingDelete {
                user_id: 10,
                sealed_at: v1.sealed_at.clone(),
                nonce: v1.nonce.clone(),
            },
        );
        // User replaces capsule with v2 before tapping the stale confirmation button.
        let v2 = CapsuleRecord {
            nonce: vec![9; 12],
            ciphertext: vec![8; 32],
            sealed_at: "2026-12-26T01:00:00Z".into(),
            ..v1.clone()
        };
        assert!(state
            .recaps
            .save_capsule_if_expected(&v2, Some((&v1.sealed_at, &v1.nonce)))
            .await
            .unwrap());

        let server = TestServer::new(vec![
            answer_expect(),
            send_dm_expect(10, "已被更新或删除"),
            answer_expect(),
            send_dm_expect(10, "已过期或已使用"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let data = format!("{DELETE_CONFIRM_PREFIX}{token}");
        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, 10, "private", &data),
        )
        .await
        .unwrap();
        callback(
            bot,
            state.clone(),
            callback_query(10, false, 10, "private", &data),
        )
        .await
        .unwrap();

        assert_eq!(
            state.recaps.get_capsule(CAPSULE_YEAR, 10).await.unwrap(),
            Some(v2)
        );
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn passphrase_seal_persistent_lockout_and_too_fast_delete() {
        let (_dir, state) = test_state("capsule-pass-flow").await;
        let note = "给 2027 年的秘密备忘录";
        let pass = "winter-2026-pass";
        let server = TestServer::new(vec![
            delete_expect(),
            send_dm_expect(10, "4–256 个字符"),
            delete_expect(),
            send_dm_expect(10, "口令加密模式"),
            // Unlock success
            delete_expect(),
            send_dm_expect(10, note),
            // Wrong attempt #1
            delete_expect(),
            send_dm_expect(10, "还剩 2 次机会"),
            // Too fast -> deletes passphrase msg and does not burn attempt
            delete_expect(),
            send_dm_expect(10, "尝试过快"),
            // Wrong attempt #2
            delete_expect(),
            send_dm_expect(10, "还剩 1 次机会"),
            // Reopen menu succeeds while only 2 failures recorded
            answer_expect(),
            send_dm_expect(10, "剩余 1 次机会"),
            // Wrong attempt #3 after reopening triggers persistent lockout
            delete_expect(),
            send_dm_expect(10, "暂时锁定至"),
            // Reopening menu is now blocked by persistent locked_until
            answer_expect(),
            send_dm_expect(10, "暂时锁定至"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());

        // Step 1 & 2: seal via passphrase
        store_session(
            &state,
            10,
            PendingCapsule::Note {
                mode: CapsuleMode::Passphrase,
                expected: ExpectedCapsule::Absent,
            },
        );
        assert!(try_handle_dm_input(&bot, &state, &dm_text(10, 1, note))
            .await
            .unwrap());
        assert!(try_handle_dm_input(&bot, &state, &dm_text(10, 2, pass))
            .await
            .unwrap());
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        // Unlock with right passphrase
        store_session(&state, 10, PendingCapsule::UnlockPassphrase);
        assert!(try_handle_dm_input(&bot, &state, &dm_text(10, 3, pass))
            .await
            .unwrap());
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        // Reset throttle so wrong-attempt #1 runs immediately.
        state.recap_capsules.unlock_throttle.lock().remove(&10);

        // Wrong attempt #1
        store_session(&state, 10, PendingCapsule::UnlockPassphrase);
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 4, "wrong-1"))
                .await
                .unwrap()
        );
        // Immediate retry hits persistent throttle AND deletes message.
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 5, "wrong-fast"))
                .await
                .unwrap()
        );
        assert_eq!(
            state
                .recaps
                .get_capsule(CAPSULE_YEAR, 10)
                .await
                .unwrap()
                .unwrap()
                .failed_unlocks,
            1
        );

        // Wrong attempt #2
        state.recap_capsules.unlock_throttle.lock().remove(&10);
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 6, "wrong-2"))
                .await
                .unwrap()
        );
        // Reopen unlock menu: counter MUST persist (shows 1 remaining, not 3).
        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, 10, "private", "recap:cap:peek"),
        )
        .await
        .unwrap();

        // Wrong attempt #3 -> persistent lockout
        state.recap_capsules.unlock_throttle.lock().remove(&10);
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 7, "wrong-3"))
                .await
                .unwrap()
        );
        let locked = state
            .recaps
            .get_capsule(CAPSULE_YEAR, 10)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(locked.failed_unlocks, 3);
        assert!(locked.locked_until.is_some());

        // Reopening menu stays blocked until locked_until expires.
        callback(
            bot,
            state.clone(),
            callback_query(10, false, 10, "private", "recap:cap:peek"),
        )
        .await
        .unwrap();
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn callback_rejects_non_private_bot_and_mismatched_sender() {
        let (_dir, state) = test_state("capsule-cb-auth").await;
        let server = TestServer::new(vec![
            answer_expect().with_body_fragment(br#""show_alert":true"#),
            answer_expect().with_body_fragment(br#""show_alert":true"#),
            answer_expect().with_body_fragment(br#""show_alert":true"#),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());

        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, -100, "group", MENU_DATA),
        )
        .await
        .unwrap();
        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, true, 10, "private", MENU_DATA),
        )
        .await
        .unwrap();
        callback(
            bot,
            state.clone(),
            callback_query(10, false, 11, "private", MENU_DATA),
        )
        .await
        .unwrap();

        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn processing_state_detaches_original_input_deadline() {
        let (_dir, state) = test_state("capsule-proc-deadline").await;
        state.recap_capsules.sessions.insert_with_timeout(
            session_key(10),
            PendingCapsule::Note {
                mode: CapsuleMode::Passphrase,
                expected: ExpectedCapsule::Absent,
            },
            Duration::from_millis(25),
            |_| async {},
        );
        let claimed = {
            let key = session_key(10);
            let mut entry = state.recap_capsules.sessions.entry(&key);
            entry.replace_without_timeout(PendingCapsule::Processing)
        };
        assert!(claimed.is_some());
        tokio::time::sleep(Duration::from_millis(75)).await;
        assert!(is_processing(&state, 10));
        assert_eq!(state.recap_capsules.sessions.count(), 1);

        {
            let _guard = ProcessingGuard::new(&state.recap_capsules.sessions, session_key(10));
        }
        assert_eq!(state.recap_capsules.sessions.count(), 0);
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn stale_creation_and_replace_buttons_never_overwrite_existing_capsule() {
        let (_dir, state) = test_state("capsule-stale-create-rep").await;
        let v1 = CapsuleRecord {
            year: CAPSULE_YEAR,
            user_id: 10,
            mode: MODE_SERVER.into(),
            kdf_salt: None,
            kdf_params: None,
            nonce: vec![1; 12],
            ciphertext: vec![2; 32],
            sealed_at: "2026-12-26T00:00:00Z".into(),
            open_after: CAPSULE_OPEN_AFTER.into(),
            failed_unlocks: 0,
            locked_until: None,
        };
        assert!(state
            .recaps
            .save_capsule_if_expected(&v1, None)
            .await
            .unwrap());

        let token = "tok_rep_1".to_owned();
        state.recap_capsules.replaces.insert(
            token.clone(),
            PendingReplace {
                user_id: 10,
                revision: CapsuleRevision {
                    sealed_at: v1.sealed_at.clone(),
                    nonce: v1.nonce.clone(),
                },
            },
        );
        let v2 = CapsuleRecord {
            nonce: vec![9; 12],
            ciphertext: vec![8; 32],
            sealed_at: "2026-12-26T01:00:00Z".into(),
            ..v1.clone()
        };
        assert!(state
            .recaps
            .save_capsule_if_expected(&v2, Some((&v1.sealed_at, &v1.nonce)))
            .await
            .unwrap());

        let server = TestServer::new(vec![
            answer_expect(),
            send_dm_expect(10, "旧的新建按钮已失效"),
            answer_expect(),
            send_dm_expect(10, "已被更新或删除"),
            answer_expect(),
            send_dm_expect(10, "已过期或已使用"),
            // Mid-entry conflict on passphrase replacement preserves v2 and deletes messages.
            delete_expect(),
            send_dm_expect(10, "4–256 个字符"),
            delete_expect(),
            send_dm_expect(10, "未覆盖最新记录"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, 10, "private", "recap:cap:new:pass"),
        )
        .await
        .unwrap();
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        let rep_data = format!("{REPLACE_PASS_PREFIX}{token}");
        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, 10, "private", &rep_data),
        )
        .await
        .unwrap();
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, 10, "private", &rep_data),
        )
        .await
        .unwrap();

        store_session(
            &state,
            10,
            PendingCapsule::Note {
                mode: CapsuleMode::Passphrase,
                expected: ExpectedCapsule::Revision(CapsuleRevision {
                    sealed_at: v1.sealed_at,
                    nonce: v1.nonce,
                }),
            },
        );
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 1, "stale note"))
                .await
                .unwrap()
        );
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(10, 2, "new-pass-123"))
                .await
                .unwrap()
        );
        assert_eq!(state.recap_capsules.sessions.count(), 0);
        assert_eq!(
            state.recaps.get_capsule(CAPSULE_YEAR, 10).await.unwrap(),
            Some(v2)
        );

        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn failed_prompt_delivery_leaves_no_active_session() {
        let (_dir, state) = test_state("capsule-prompt-fail").await;
        let record = capsule_crypto::seal_passphrase(
            "winter-2026-pass",
            CAPSULE_YEAR,
            10,
            "secret note",
            Utc::now(),
        )
        .unwrap();
        assert!(state
            .recaps
            .save_capsule_if_expected(&record, None)
            .await
            .unwrap());

        let fail_send = || {
            ExpectedRequest::new(
                "POST",
                "/bot123:test/SendMessage",
                response_with_status(
                    500,
                    br#"{"ok":false,"error_code":500,"description":"Internal Server Error"}"#
                        .to_vec(),
                ),
            )
        };
        let server = TestServer::new(vec![
            // peek prompt fails
            answer_expect(),
            fail_send(),
            // new:pass prompt fails (user 11 has no capsule)
            answer_expect(),
            fail_send(),
            // Note -> NewPassphrase prompt fails
            delete_expect(),
            fail_send(),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());

        assert!(callback(
            bot.clone(),
            state.clone(),
            callback_query(10, false, 10, "private", "recap:cap:peek"),
        )
        .await
        .is_err());
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        assert!(callback(
            bot.clone(),
            state.clone(),
            callback_query(11, false, 11, "private", "recap:cap:new:pass"),
        )
        .await
        .is_err());
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        store_session(
            &state,
            11,
            PendingCapsule::Note {
                mode: CapsuleMode::Passphrase,
                expected: ExpectedCapsule::Absent,
            },
        );
        assert!(
            try_handle_dm_input(&bot, &state, &dm_text(11, 1, "note for later"))
                .await
                .is_err()
        );
        assert_eq!(state.recap_capsules.sessions.count(), 0);

        server.join().unwrap();
        state.db.shutdown().await;
    }
}
