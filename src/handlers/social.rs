//! Native polls, chat quizzes, and private catch-up summaries.

mod catchup;
mod quiz;
pub(crate) mod scores;
mod vote;

pub(crate) use catchup::{catchup_callback, catchup_handler, PendingCatchup};
pub(crate) use quiz::quiz_handler;
pub(crate) use vote::{digest_vote, vote_callback, vote_handler, PendingSocialVote};

use std::collections::HashSet;
use std::time::Duration;

use anyhow::{ensure, Result};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use teloxide::payloads::SendPoll;
use teloxide::prelude::*;
use teloxide::requests::MultipartRequest;
use teloxide::types::{
    Chat, ChatMemberKind, ChatPermissions, InputPollOption, MessageId, ReplyParameters, ThreadId,
};
use tokio::time::timeout;

use crate::db::social::DiscussionMessage;
use crate::handlers::access::{check_access_control, check_command_access_and_rate_limit};
use crate::llm::audit::create_command_audit_context;
use crate::llm::media::MediaFile;
use crate::llm::text_model::{call_configured_text_model, TextCallRequest};
use crate::state::AppState;
use crate::utils::telegram::{message_text_or_caption, retry_after_only};
use crate::utils::text::truncate_to_chars;

pub(crate) const API_TIMEOUT: Duration = Duration::from_secs(12);
const MODEL_TIMEOUT: Duration = Duration::from_secs(90);
const MAX_INSTRUCTIONS: usize = 1_000;

async fn requester(bot: &Bot, message: &Message, command: &str) -> Result<Option<UserId>> {
    if !check_access_control(bot, message, command).await {
        return Ok(None);
    }
    if message.sender_chat.is_some() || message.from.as_ref().is_none_or(|user| user.is_bot) {
        notice(
            bot,
            message,
            "This command needs a personal Telegram account.",
        )
        .await?;
        return Ok(None);
    }
    if check_command_access_and_rate_limit(bot, message, command)
        .await
        .is_none()
    {
        return Ok(None);
    }
    Ok(message.from.as_ref().map(|user| user.id))
}

fn same_chat_reply(message: &Message) -> Option<&Message> {
    message
        .reply_to_message()
        .filter(|reply| reply.chat.id == message.chat.id)
}

async fn notice(bot: &Bot, message: &Message, text: &str) -> Result<Message> {
    let request = bot
        .send_message(message.chat.id, text)
        .protect_content(
            message.has_protected_content()
                || same_chat_reply(message).is_some_and(Message::has_protected_content),
        )
        .reply_parameters(ReplyParameters::new(message.id).allow_sending_without_reply());
    let request = match topic(message) {
        Some(thread) => request.message_thread_id(thread),
        None => request,
    };
    Ok(timeout(API_TIMEOUT, request).await??)
}

fn topic(message: &Message) -> Option<ThreadId> {
    message.thread_id.filter(|_| message.is_topic_message)
}

#[derive(Clone, Copy)]
pub(crate) struct PollTarget {
    pub(crate) chat: ChatId,
    pub(crate) thread: Option<ThreadId>,
    pub(crate) command: MessageId,
}

impl PollTarget {
    pub(crate) fn from_message(message: &Message) -> Self {
        Self {
            chat: message.chat.id,
            thread: topic(message),
            command: message.id,
        }
    }

    pub(crate) fn request(
        self,
        bot: &Bot,
        question: String,
        options: Vec<InputPollOption>,
    ) -> MultipartRequest<SendPoll> {
        let request = bot
            .send_poll(self.chat, question, options)
            .is_anonymous(true)
            .reply_parameters(ReplyParameters::new(self.command).allow_sending_without_reply());
        match self.thread {
            Some(thread) => request.message_thread_id(thread),
            None => request,
        }
    }
}

pub(crate) async fn send_poll_confirmed(request: MultipartRequest<SendPoll>) -> Option<Message> {
    match timeout(
        API_TIMEOUT,
        retry_after_only("send social poll", || request.clone()),
    )
    .await
    {
        Ok(Ok(message)) => Some(message),
        Ok(Err(error)) => {
            let kind = match error {
                teloxide::RequestError::RetryAfter(_) => "flood control",
                teloxide::RequestError::Api(_) => "API rejection",
                teloxide::RequestError::Network(_) => "network",
                teloxide::RequestError::Io(_) => "I/O",
                _ => "response",
            };
            tracing::warn!(kind, "Telegram did not confirm poll delivery");
            None
        }
        Err(_) => {
            tracing::warn!("Telegram poll delivery timed out");
            None
        }
    }
}

pub(crate) async fn poll_permission(bot: &Bot, chat: &Chat, owner: UserId) -> Result<bool> {
    if chat.is_private() {
        return Ok(true);
    }
    if !chat.is_group() && !chat.is_supergroup() {
        return Ok(false);
    }
    let member = timeout(API_TIMEOUT, bot.get_chat_member(chat.id, owner)).await??;
    match member.kind {
        ChatMemberKind::Owner(_) | ChatMemberKind::Administrator(_) => Ok(true),
        ChatMemberKind::Restricted(restricted) => {
            Ok(restricted.is_member && restricted.can_send_polls)
        }
        ChatMemberKind::Member(_) => {
            use crate::utils::ttl_cache::TtlCache;
            use parking_lot::Mutex;
            use std::sync::LazyLock;
            static CHAT_PERMS: LazyLock<Mutex<TtlCache<ChatId, ChatPermissions>>> =
                LazyLock::new(|| Mutex::new(TtlCache::new(Duration::from_secs(30), 128)));
            let cached = CHAT_PERMS.lock().get(&chat.id);
            let permissions = match cached {
                Some(permissions) => Some(permissions),
                None => {
                    let full_chat = timeout(API_TIMEOUT, bot.get_chat(chat.id)).await??;
                    let perms = full_chat.permissions();
                    if let Some(perms) = perms.clone() {
                        CHAT_PERMS.lock().insert(chat.id, perms);
                    }
                    perms
                }
            };
            Ok(permissions
                .is_some_and(|permissions| permissions.contains(ChatPermissions::SEND_POLLS)))
        }
        ChatMemberKind::Left | ChatMemberKind::Banned(_) => Ok(false),
    }
}

pub(crate) async fn can_start_poll(bot: &Bot, message: &Message, owner: UserId) -> Result<bool> {
    let text = match poll_permission(bot, &message.chat, owner).await {
        Ok(true) => return Ok(true),
        Ok(false) => "Telegram's permissions for your account in this chat do not allow polls.",
        Err(_) => "Could not verify your permission to post polls. Try again in a moment.",
    };
    notice(bot, message, text).await?;
    Ok(false)
}

fn discussion_json(rows: &[DiscussionMessage]) -> Vec<Value> {
    rows.iter()
        .map(|row| json!({"id": row.id, "author": row.author, "text": row.text}))
        .collect()
}

fn direct_reply_text(message: &Message, limit: usize) -> Option<&str> {
    same_chat_reply(message)
        .and_then(message_text_or_caption)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(|text| truncate_to_chars(text, limit))
}

async fn generate<T: DeserializeOwned>(
    state: &AppState,
    message: &Message,
    command: &str,
    system_prompt: &str,
    input: Value,
    media_files: Option<Vec<MediaFile>>,
) -> Result<T> {
    let audit = create_command_audit_context(state, message, command).await;
    generate_audited(
        state,
        command,
        system_prompt,
        input,
        media_files,
        audit.as_ref(),
    )
    .await
}

async fn generate_audited<T: DeserializeOwned>(
    state: &AppState,
    command: &str,
    system_prompt: &str,
    input: Value,
    media_files: Option<Vec<MediaFile>>,
    audit: Option<&crate::llm::audit::LlmAuditContext>,
) -> Result<T> {
    let user_content = input.to_string();
    let (text, _) = {
        let _permit = state.acquire_heavy_command_permit().await;
        timeout(
            MODEL_TIMEOUT,
            call_configured_text_model(TextCallRequest {
                system_prompt,
                user_content: &user_content,
                response_title: command,
                tools_enabled: false,
                use_pro: false,
                media_files,
                prompt_name: Some(command),
                audit_context: audit,
            }),
        )
        .await??
    };
    parse_model_json(&text)
}

fn parse_model_json<T: DeserializeOwned>(text: &str) -> Result<T> {
    ensure!(text.len() <= 32_000, "Generated response is too large");
    let text = text.trim();
    let payload = if let Some(rest) = text.strip_prefix("```").and_then(|s| s.strip_suffix("```")) {
        let rest = rest.trim_start();
        match rest.split_once(char::is_whitespace) {
            Some((tag, body)) if tag.eq_ignore_ascii_case("json") => body,
            _ => rest,
        }
    } else {
        text
    };
    serde_json::from_str(payload.trim())
        .map_err(|_| anyhow::anyhow!("Generated response is not valid JSON"))
}

fn validate_options(options: &mut [String], max: usize) -> Result<()> {
    ensure!((2..=max).contains(&options.len()), "Invalid option count");
    let mut seen = HashSet::new();
    for option in options {
        *option = one_line(option);
        ensure!(valid_length(option, 100), "Invalid option length");
        ensure!(seen.insert(option.to_lowercase()), "Duplicate option");
    }
    Ok(())
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn valid_length(text: &str, max: usize) -> bool {
    !text.trim().is_empty() && text.encode_utf16().count() <= max
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_json_allows_code_fence_but_no_unstructured_text() {
        let expected = json!({"ok": true});
        assert_eq!(
            parse_model_json::<Value>("```json\n{\"ok\":true}\n```").unwrap(),
            expected
        );
        assert!(parse_model_json::<Value>("Sure! {\"ok\":true}").is_err());
    }

    #[test]
    fn options_reject_duplicates_and_overlong_utf16() {
        assert!(validate_options(&mut ["Yes ".into(), "YES".into()], 4).is_err());
        assert!(validate_options(&mut ["🙂".repeat(51), "No".into()], 4).is_err());
        assert!(validate_options(&mut ["A".into(), "B".into()], 4).is_ok());
    }
}
