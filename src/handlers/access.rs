use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use teloxide::prelude::*;
use teloxide::types::ReplyParameters;
use tracing::{info, warn};

use crate::config::CONFIG;

struct RateLimitState {
    last_seen: HashMap<i64, Instant>,
    last_prune: Instant,
}

static RATE_LIMITS: LazyLock<Mutex<RateLimitState>> = LazyLock::new(|| {
    Mutex::new(RateLimitState {
        last_seen: HashMap::new(),
        last_prune: Instant::now(),
    })
});
static WHITELIST_CACHE: OnceLock<Option<HashSet<i64>>> = OnceLock::new();
static ACCESS_CONTROLLED_COMMANDS: LazyLock<Vec<String>> = LazyLock::new(|| {
    CONFIG
        .access
        .access_controlled_commands
        .iter()
        .map(|entry| normalize_command_name(entry))
        .filter(|entry| !entry.is_empty())
        .collect()
});

/// Throttle panel creation separately from expensive model requests so
/// opening a result does not prevent immediately using its actions.
pub(crate) fn panel_open_limited(user: UserId) -> bool {
    use crate::utils::ttl_cache::TtlCache;
    static OPENED: LazyLock<Mutex<TtlCache<UserId, ()>>> =
        LazyLock::new(|| Mutex::new(TtlCache::new(Duration::from_secs(2), 512)));
    let mut recent = OPENED.lock();
    if recent.get(&user).is_some() {
        return true;
    }
    recent.insert(user, ());
    false
}

pub(crate) fn is_rate_limited_peek(user_id: i64) -> bool {
    let state = RATE_LIMITS.lock();
    let window = Duration::from_secs(CONFIG.access.rate_limit_seconds);
    state
        .last_seen
        .get(&user_id)
        .is_some_and(|last| last.elapsed() < window)
}

pub(crate) fn record_rate_limit(user_id: i64) {
    let mut state = RATE_LIMITS.lock();
    let now = Instant::now();
    let ttl = Duration::from_secs(CONFIG.access.rate_limit_seconds.saturating_mul(4).max(60));
    if state.last_seen.len() >= 128 && now.duration_since(state.last_prune) >= ttl {
        state
            .last_seen
            .retain(|_, last_seen| now.duration_since(*last_seen) <= ttl);
        state.last_prune = now;
    }
    state.last_seen.insert(user_id, now);
}

pub fn is_rate_limited(user_id: i64) -> bool {
    let mut state = RATE_LIMITS.lock();
    let now = Instant::now();
    let window = Duration::from_secs(CONFIG.access.rate_limit_seconds);
    let ttl = Duration::from_secs(CONFIG.access.rate_limit_seconds.saturating_mul(4).max(60));

    if state.last_seen.len() >= 128 && now.duration_since(state.last_prune) >= ttl {
        state
            .last_seen
            .retain(|_, last_seen| now.duration_since(*last_seen) <= ttl);
        state.last_prune = now;
    }

    if let Some(last) = state.last_seen.get(&user_id) {
        if now.duration_since(*last) < window {
            return true;
        }
    }

    state.last_seen.insert(user_id, now);
    false
}

fn whitelist() -> Option<&'static HashSet<i64>> {
    WHITELIST_CACHE
        .get_or_init(|| {
            let path = &CONFIG.access.whitelist_file_path;
            match std::fs::read_to_string(path) {
                Ok(content) => {
                    let ids = content
                        .lines()
                        .map(str::trim)
                        .filter(|line| !line.is_empty() && !line.starts_with('#'))
                        .filter_map(|line| match line.parse::<i64>() {
                            Ok(id) => Some(id),
                            Err(_) => {
                                warn!("Ignoring invalid whitelist entry '{}'", line);
                                None
                            }
                        })
                        .collect::<HashSet<_>>();
                    info!("Loaded whitelist file {}", path);
                    Some(ids)
                }
                Err(err) => {
                    warn!(
                        "Whitelist file {} not found or failed to read: {}",
                        path, err
                    );
                    None
                }
            }
        })
        .as_ref()
}

pub fn load_whitelist() {
    let _ = whitelist();
}

/// Never grant reload privileges through a whitelisted group. With a shared
/// user whitelist the operator must identify the owner explicitly.
pub(crate) fn recap_owner(user: i64) -> bool {
    let Some(ids) = whitelist() else { return false };
    user > 0
        && ids.contains(&user)
        && match CONFIG.access.recap_owner_id {
            Some(owner) => user == owner,
            None => ids.iter().filter(|id| **id > 0).count() == 1,
        }
}

pub(crate) fn message_user_id(message: &Message) -> i64 {
    message
        .from
        .as_ref()
        .and_then(|user| i64::try_from(user.id.0).ok())
        .unwrap_or_default()
}

fn is_access_allowed(user_id: i64, chat_id: i64) -> bool {
    match whitelist() {
        None => true,
        Some(list) => list.contains(&user_id) || list.contains(&chat_id),
    }
}

fn normalize_command_name(command: &str) -> String {
    command.trim().trim_start_matches('/').to_ascii_lowercase()
}

fn requires_access_control(command: &str) -> bool {
    if ACCESS_CONTROLLED_COMMANDS.is_empty() {
        return false;
    }
    let command = command.trim().trim_start_matches('/');
    ACCESS_CONTROLLED_COMMANDS
        .iter()
        .any(|entry| entry.eq_ignore_ascii_case(command))
}

pub(crate) fn command_access_allowed(user_id: i64, chat_id: i64, command: &str) -> bool {
    !requires_access_control(command) || is_access_allowed(user_id, chat_id)
}

pub async fn check_access_control(bot: &Bot, message: &Message, command: &str) -> bool {
    if !requires_access_control(command) {
        return true;
    }

    let user_id = message_user_id(message);
    let chat_id = message.chat.id.0;

    if !is_access_allowed(user_id, chat_id) {
        let _ = bot
            .send_message(
                message.chat.id,
                "You are not authorized to use this command. Please contact the administrator.",
            )
            .reply_parameters(ReplyParameters::new(message.id))
            .await;
        return false;
    }

    true
}

pub(crate) async fn check_rate_limited(bot: &Bot, message: &Message, user_id: i64) -> bool {
    if !is_rate_limited(user_id) {
        return false;
    }
    let _ = bot
        .send_message(
            message.chat.id,
            "Rate limit exceeded. Please wait a moment before trying again.",
        )
        .reply_parameters(ReplyParameters::new(message.id))
        .await;
    true
}

pub(crate) async fn check_command_access_and_rate_limit(
    bot: &Bot,
    message: &Message,
    command: &str,
) -> Option<i64> {
    if !check_access_control(bot, message, command).await {
        return None;
    }

    let user_id = message_user_id(message);
    if check_rate_limited(bot, message, user_id).await {
        return None;
    }

    Some(user_id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodexAdminAccessDecision {
    Allowed,
    WhitelistUnavailable,
    PrivateChatRequired,
    MissingUser,
    UserNotWhitelisted,
}

fn codex_admin_access_decision(
    whitelist: Option<&HashSet<i64>>,
    user_id: Option<i64>,
    is_private_chat: bool,
) -> CodexAdminAccessDecision {
    let Some(whitelist) = whitelist else {
        return CodexAdminAccessDecision::WhitelistUnavailable;
    };
    if !is_private_chat {
        return CodexAdminAccessDecision::PrivateChatRequired;
    }
    let Some(user_id) = user_id else {
        return CodexAdminAccessDecision::MissingUser;
    };
    if !whitelist.contains(&user_id) {
        return CodexAdminAccessDecision::UserNotWhitelisted;
    }
    CodexAdminAccessDecision::Allowed
}

pub async fn check_codex_admin_access(bot: &Bot, message: &Message, command: &str) -> bool {
    let user_id = message
        .from
        .as_ref()
        .and_then(|user| i64::try_from(user.id.0).ok());
    let decision = codex_admin_access_decision(whitelist(), user_id, message.chat.is_private());

    let denial_message = match decision {
        CodexAdminAccessDecision::Allowed => return true,
        CodexAdminAccessDecision::WhitelistUnavailable => {
            "Codex admin commands are unavailable because no whitelist is configured. Add your user ID to the whitelist file and try again in a private chat."
        }
        CodexAdminAccessDecision::PrivateChatRequired => {
            "For security, Codex account commands can only be used in a private chat with the bot."
        }
        CodexAdminAccessDecision::MissingUser | CodexAdminAccessDecision::UserNotWhitelisted => {
            "This Codex command is restricted to whitelisted administrators."
        }
    };

    let _ = bot
        .send_message(message.chat.id, denial_message)
        .reply_parameters(ReplyParameters::new(message.id))
        .await;
    warn!("Codex admin command '{}' denied: {:?}", command, decision);
    false
}

/// Whether `user_id` may run the admin `command` from `chat_id`. Most admin
/// commands accept a whitelisted chat, but `/diagnose` exposes log tails,
/// account details and file paths, so it requires the *user* to be
/// whitelisted; membership in a whitelisted group is not enough.
fn admin_access_decision(
    whitelist: &HashSet<i64>,
    user_id: i64,
    chat_id: i64,
    command: &str,
) -> bool {
    let user_listed = user_id != 0 && whitelist.contains(&user_id);
    if command
        .trim()
        .trim_start_matches('/')
        .eq_ignore_ascii_case("diagnose")
    {
        return user_listed;
    }
    user_listed || whitelist.contains(&chat_id)
}

pub async fn check_admin_access(bot: &Bot, message: &Message, command: &str) -> bool {
    let Some(whitelist) = whitelist() else {
        let _ = bot
            .send_message(
                message.chat.id,
                "Admin command is unavailable because no whitelist is configured. Add trusted user/chat IDs to the whitelist file and try again.",
            )
            .reply_parameters(ReplyParameters::new(message.id))
            .await;
        warn!(
            "Admin command '{}' denied because whitelist file is unavailable",
            command
        );
        return false;
    };

    let user_id = message_user_id(message);
    let chat_id = message.chat.id.0;

    if !admin_access_decision(whitelist, user_id, chat_id, command) {
        let _ = bot
            .send_message(
                message.chat.id,
                "This command is restricted to administrators.",
            )
            .reply_parameters(ReplyParameters::new(message.id))
            .await;
        return false;
    }

    true
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{codex_admin_access_decision, normalize_command_name, CodexAdminAccessDecision};

    #[test]
    fn diagnose_requires_a_whitelisted_user_not_just_a_whitelisted_chat() {
        let chat_only: HashSet<i64> = [-100_i64].into_iter().collect();
        assert!(!super::admin_access_decision(
            &chat_only, 5, -100, "diagnose"
        ));
        assert!(!super::admin_access_decision(
            &chat_only, 0, -100, "diagnose"
        ));
        // Other admin commands keep accepting a whitelisted chat.
        assert!(super::admin_access_decision(&chat_only, 5, -100, "status"));
        assert!(super::admin_access_decision(
            &chat_only,
            5,
            -100,
            "token_stats"
        ));

        let user_listed: HashSet<i64> = [5_i64].into_iter().collect();
        assert!(super::admin_access_decision(
            &user_listed,
            5,
            -100,
            "diagnose"
        ));
        assert!(super::admin_access_decision(
            &user_listed,
            5,
            -100,
            "status"
        ));
        assert!(!super::admin_access_decision(
            &user_listed,
            6,
            -100,
            "status"
        ));
    }

    #[test]
    fn normalize_command_name_trims_slash_and_case() {
        assert_eq!(normalize_command_name("/ProfileMe "), "profileme");
        assert_eq!(normalize_command_name("mysong"), "mysong");
    }

    #[test]
    fn codex_admin_requires_whitelisted_user_in_private_chat() {
        let whitelist = HashSet::from([42, -100_123]);

        assert_eq!(
            codex_admin_access_decision(Some(&whitelist), Some(42), true),
            CodexAdminAccessDecision::Allowed
        );
        assert_eq!(
            codex_admin_access_decision(Some(&whitelist), Some(42), false),
            CodexAdminAccessDecision::PrivateChatRequired
        );
        assert_eq!(
            codex_admin_access_decision(Some(&whitelist), Some(7), true),
            CodexAdminAccessDecision::UserNotWhitelisted
        );
    }

    #[test]
    fn codex_admin_does_not_accept_chat_only_whitelist_entry() {
        let whitelist = HashSet::from([-100_123]);

        assert_eq!(
            codex_admin_access_decision(Some(&whitelist), Some(42), true),
            CodexAdminAccessDecision::UserNotWhitelisted
        );
        assert_eq!(
            codex_admin_access_decision(Some(&whitelist), None, true),
            CodexAdminAccessDecision::MissingUser
        );
        assert_eq!(
            codex_admin_access_decision(None, Some(42), true),
            CodexAdminAccessDecision::WhitelistUnavailable
        );
    }
}
