//! Annual 2026 recap quiz launcher backed by native Telegram quiz polls.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::LazyLock;

use anyhow::Result;
use parking_lot::Mutex;
use teloxide::prelude::*;
use teloxide::types::{
    InlineKeyboardButton, InlineKeyboardMarkup, InputPollOption, MessageId, PollType,
    ReplyParameters,
};
use teloxide::{ApiError, RequestError};
use tokio::time::timeout;

use crate::handlers::access::{check_rate_limited, command_access_allowed};
use crate::handlers::social::{can_start_poll, scores, PollTarget, API_TIMEOUT};
use crate::recaps::QuizQuestion;
use crate::state::AppState;
use crate::utils::telegram::{retry_telegram, strip_flag};

const DEFAULT_QUESTIONS: usize = 3;
const MAX_QUESTIONS: usize = 5;
const MAX_RECENT: usize = 64;
const MAX_TRACKED_CHATS: usize = 512;

static RECENT: LazyLock<Mutex<HashMap<i64, VecDeque<i64>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn parse_guess_options(arg: &str) -> Option<(bool, usize)> {
    let mut ranked = false;
    let mut count = None;
    let mut rest = arg.trim();
    while !rest.is_empty() {
        if let Some(after) = strip_flag(rest, "ranked") {
            if ranked {
                return None;
            }
            ranked = true;
            rest = after;
        } else {
            let token = rest.split_whitespace().next()?;
            if !token.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            let n = token.parse::<usize>().ok()?;
            if !(1..=MAX_QUESTIONS).contains(&n) || count.is_some() {
                return None;
            }
            count = Some(n);
            rest = rest[token.len()..].trim_start();
        }
    }
    Some((ranked, count.unwrap_or(DEFAULT_QUESTIONS)))
}

fn shuffle<T>(items: &mut [T]) {
    if items.len() < 2 {
        return;
    }
    for i in (1..items.len()).rev() {
        let mut buf = [0u8; 8];
        if getrandom::fill(&mut buf).is_err() {
            return;
        }
        let j = (u64::from_le_bytes(buf) % (i as u64 + 1)) as usize;
        items.swap(i, j);
    }
}

fn select_questions(
    questions: &[QuizQuestion],
    count: usize,
    recent: &mut VecDeque<i64>,
) -> Vec<QuizQuestion> {
    if questions.is_empty() || count == 0 {
        return Vec::new();
    }
    let valid: HashSet<i64> = questions.iter().map(|q| q.question_index).collect();
    recent.retain(|idx| valid.contains(idx));
    while recent.len() >= questions.len() {
        recent.pop_front();
    }

    let take = count.min(questions.len());
    let recent_set: HashSet<i64> = recent.iter().copied().collect();
    let mut fresh = Vec::new();
    let mut stale = Vec::new();
    for q in questions {
        if recent_set.contains(&q.question_index) {
            stale.push(q);
        } else {
            fresh.push(q);
        }
    }
    shuffle(&mut fresh);
    shuffle(&mut stale);

    let chosen: Vec<QuizQuestion> = fresh.into_iter().chain(stale).take(take).cloned().collect();
    let cap = questions.len().saturating_sub(1).min(MAX_RECENT);
    for q in &chosen {
        recent.retain(|idx| *idx != q.question_index);
        if cap > 0 {
            while recent.len() >= cap {
                recent.pop_front();
            }
            recent.push_back(q.question_index);
        }
    }
    chosen
}

pub(crate) async fn command(bot: Bot, state: AppState, msg: Message, arg: String) -> Result<()> {
    let Some(user) = super::caller(&msg) else {
        return Ok(());
    };
    let chat = msg.chat.id;
    if chat.0 >= 0 {
        return super::notice(&bot, chat, "请在对应的群聊中发送 /guess2026 开启年度竞猜。").await;
    }
    if !(command_access_allowed(user, chat.0, "recap")
        && command_access_allowed(user, chat.0, "guess2026"))
    {
        return super::notice(&bot, chat, "当前无法使用此竞猜功能。").await;
    }
    let Some((ranked, count)) = parse_guess_options(&arg) else {
        return super::notice(
            &bot,
            chat,
            "用法：/guess2026 [1-5] [--ranked]，例如 /guess2026 3 或 /guess2026 --ranked 3。",
        )
        .await;
    };
    if check_rate_limited(&bot, &msg, user).await {
        return Ok(());
    }
    if !can_start_poll(&bot, &msg, UserId(user as u64)).await? {
        return Ok(());
    }
    launch(&bot, &state, PollTarget::from_message(&msg), count, ranked).await
}

/// Callers from callback menus should enforce `access::is_rate_limited` once before invoking this.
pub(super) async fn launch_from_menu(
    bot: &Bot,
    state: &AppState,
    msg: &Message,
    user: i64,
) -> Result<()> {
    let chat = msg.chat.id;
    if chat.0 >= 0 {
        return super::notice(bot, chat, "请在对应的群聊中发送 /guess2026 开启年度竞猜。").await;
    }
    if !(command_access_allowed(user, chat.0, "recap")
        && command_access_allowed(user, chat.0, "guess2026"))
    {
        return super::notice(bot, chat, "当前无法使用此竞猜功能。").await;
    }
    let Some(owner) = u64::try_from(user).ok().filter(|&id| id > 0).map(UserId) else {
        return Ok(());
    };
    if !can_start_poll(bot, msg, owner).await? {
        return Ok(());
    }
    launch(
        bot,
        state,
        PollTarget::from_message(msg),
        DEFAULT_QUESTIONS,
        false,
    )
    .await
}

async fn launch(
    bot: &Bot,
    state: &AppState,
    target: PollTarget,
    count: usize,
    ranked: bool,
) -> Result<()> {
    let Some((edition_id, questions)) = state
        .recaps
        .quiz_questions_with_edition(target.chat.0)
        .await?
    else {
        return send_target_text(bot, target, "本群暂未发布可用的 2026 年度竞猜题库。").await;
    };
    if questions.is_empty() {
        return send_target_text(bot, target, "本群暂未发布可用的 2026 年度竞猜题库。").await;
    }
    let selected = {
        let mut tracker = RECENT.lock();
        if tracker.len() >= MAX_TRACKED_CHATS && !tracker.contains_key(&target.chat.0) {
            if let Some(evict) = tracker.keys().next().copied() {
                tracker.remove(&evict);
            }
        }
        let recent = tracker.entry(target.chat.0).or_default();
        select_questions(&questions, count, recent)
    };
    if selected.is_empty() {
        return send_target_text(bot, target, "本群暂未发布可用的 2026 年度竞猜题库。").await;
    }

    let status_id = if ranked {
        let sent = send_target_message(
            bot,
            target,
            "🎯 本群 2026 年度竞猜已开始（公开计分，榜单保留 30 分钟）…",
        )
        .await?;
        Some(sent.id)
    } else {
        None
    };

    let total = selected.len();
    let (sent, skipped) =
        send_quiz_polls(bot, state, &edition_id, target, selected, status_id).await;
    if let Some(status) = status_id {
        if sent == 0 {
            scores::discard(target.chat, status);
            let _ = edit_status(
                bot,
                target.chat,
                status,
                "本群竞猜已暂停或相关题目已撤回。",
                false,
            )
            .await;
            return Ok(());
        }
        let summary = if skipped > 0 {
            format!("已发布 {sent} 道 2026 年度竞猜题目（另有 {skipped} 道因撤回或暂停未发送）。")
        } else if sent < total {
            format!("Telegram 已确认发送 {sent}/{total} 道年度竞猜题目，请检查群聊后再试。")
        } else {
            format!("已发布 {total} 道 2026 年度竞猜题目。")
        };
        let show_board = sent + skipped == total && scores::has_all(target.chat, status, sent);
        let text = if show_board {
            format!("{summary} 公开计分，榜单保留 30 分钟。")
        } else {
            format!("{summary} 本次暂不提供排行榜。")
        };
        let edited = edit_status(bot, target.chat, status, &text, show_board).await;
        if !(edited.is_ok() && show_board) {
            scores::discard(target.chat, status);
        }
        if edited.is_err() {
            let fallback = format!("{summary} 本次暂不提供排行榜。");
            let _ = send_target_text(bot, target, &fallback).await;
        }
    } else if skipped > 0 {
        let text = format!("已发送 {sent} 道年度竞猜题目（另有 {skipped} 道因撤回或暂停未发送）。");
        send_target_text(bot, target, &text).await?;
    } else if sent < total {
        let text = format!("Telegram 已确认发送 {sent}/{total} 道年度竞猜题目，请检查群聊后再试。");
        send_target_text(bot, target, &text).await?;
    }
    Ok(())
}

enum PollSendOutcome {
    Sent(Box<Message>),
    Withdrawn,
    Failed,
}

async fn send_quiz_poll_checked(
    state: &AppState,
    chat_id: i64,
    edition_id: &str,
    subject_user_id: Option<i64>,
    request: teloxide::requests::MultipartRequest<teloxide::payloads::SendPoll>,
) -> PollSendOutcome {
    let mut attempts = 0;
    let result = timeout(API_TIMEOUT, async {
        loop {
            if !state
                .recaps
                .quiz_question_allowed(chat_id, edition_id, subject_user_id)
                .await
                .unwrap_or(false)
            {
                return PollSendOutcome::Withdrawn;
            }
            attempts += 1;
            match request.clone().await {
                Ok(message) => return PollSendOutcome::Sent(Box::new(message)),
                Err(RequestError::RetryAfter(wait)) if attempts < 3 => {
                    tracing::warn!(
                        attempt = attempts,
                        "send guess2026 poll rate limited; waiting before retry"
                    );
                    tokio::time::sleep(wait.duration()).await;
                }
                Err(error) => {
                    let kind = match error {
                        RequestError::RetryAfter(_) => "flood control",
                        RequestError::Api(_) => "API rejection",
                        RequestError::Network(_) => "network",
                        RequestError::Io(_) => "I/O",
                        _ => "response",
                    };
                    tracing::warn!(kind, "Telegram did not confirm poll delivery");
                    return PollSendOutcome::Failed;
                }
            }
        }
    })
    .await;
    match result {
        Ok(outcome) => outcome,
        Err(_) => {
            tracing::warn!("Telegram poll delivery timed out");
            PollSendOutcome::Failed
        }
    }
}

async fn send_quiz_polls(
    bot: &Bot,
    state: &AppState,
    edition_id: &str,
    target: PollTarget,
    questions: Vec<QuizQuestion>,
    board: Option<MessageId>,
) -> (usize, usize) {
    let ranked = board.is_some();
    let mut sent = 0;
    let mut skipped = 0;
    let mut iter = questions.into_iter();
    while let Some(q) = iter.next() {
        let allowed = state
            .recaps
            .quiz_question_allowed(target.chat.0, edition_id, q.subject_user_id)
            .await
            .unwrap_or(false);
        if !allowed {
            let group_ok = state
                .recaps
                .quiz_question_allowed(target.chat.0, edition_id, None)
                .await
                .unwrap_or(false);
            if !group_ok {
                skipped += 1 + iter.count();
                return (sent, skipped);
            }
            skipped += 1;
            continue;
        }
        let correct_index = q.correct_index;
        let subject_user_id = q.subject_user_id;
        let options = q.options.into_iter().map(InputPollOption::new).collect();
        let request = target
            .request(bot, q.question, options)
            .type_(PollType::Quiz)
            .correct_option_ids([correct_index])
            .explanation(q.explanation)
            .is_anonymous(!ranked)
            .shuffle_options(!ranked);
        let message = match send_quiz_poll_checked(
            state,
            target.chat.0,
            edition_id,
            subject_user_id,
            request,
        )
        .await
        {
            PollSendOutcome::Sent(message) => message,
            PollSendOutcome::Withdrawn => {
                let group_ok = state
                    .recaps
                    .quiz_question_allowed(target.chat.0, edition_id, None)
                    .await
                    .unwrap_or(false);
                if !group_ok {
                    skipped += 1 + iter.count();
                    return (sent, skipped);
                }
                skipped += 1;
                continue;
            }
            PollSendOutcome::Failed => return (sent, skipped),
        };
        sent += 1;
        if let Some(status) = board {
            if let Some(poll) = message.poll().filter(|poll| !poll.is_anonymous) {
                scores::register(
                    target.chat,
                    status,
                    poll.id.clone(),
                    correct_index,
                    "guess2026",
                );
            }
        }
    }
    (sent, skipped)
}

async fn send_target_message(bot: &Bot, target: PollTarget, text: &str) -> Result<Message> {
    let mut request = bot
        .send_message(target.chat, text)
        .reply_parameters(ReplyParameters::new(target.command).allow_sending_without_reply());
    if let Some(thread) = target.thread {
        request = request.message_thread_id(thread);
    }
    Ok(timeout(API_TIMEOUT, request).await??)
}

async fn send_target_text(bot: &Bot, target: PollTarget, text: &str) -> Result<()> {
    send_target_message(bot, target, text).await?;
    Ok(())
}

async fn edit_status(
    bot: &Bot,
    chat: ChatId,
    id: MessageId,
    text: &str,
    show_board: bool,
) -> Result<()> {
    let edited = timeout(
        API_TIMEOUT,
        retry_telegram("edit guess2026 status", || {
            let request = bot.edit_message_text(chat, id).text(text);
            if show_board {
                request.reply_markup(InlineKeyboardMarkup::new([[
                    InlineKeyboardButton::callback("🏆 查看排行榜", "quiz:scores"),
                ]]))
            } else {
                request
            }
        }),
    )
    .await;
    match edited {
        Ok(Ok(_) | Err(RequestError::Api(ApiError::MessageNotModified))) => Ok(()),
        _ => anyhow::bail!("Telegram did not confirm the guess2026 status edit"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

    fn sample_question(index: i64, text: &str) -> QuizQuestion {
        QuizQuestion {
            chat_id: -23,
            question_index: index,
            kind: "stats".into(),
            question: text.into(),
            options: vec!["甲".into(), "乙".into(), "丙".into()],
            correct_index: 1,
            explanation: "来自 2026 年度统计。".into(),
            subject_user_id: None,
        }
    }

    #[test]
    fn parse_guess_options_accepts_valid_orders_and_rejects_invalid_inputs() {
        assert_eq!(parse_guess_options(""), Some((false, 3)));
        assert_eq!(parse_guess_options("   "), Some((false, 3)));
        assert_eq!(parse_guess_options("1"), Some((false, 1)));
        assert_eq!(parse_guess_options("5"), Some((false, 5)));
        assert_eq!(parse_guess_options("--ranked"), Some((true, 3)));
        assert_eq!(parse_guess_options("--ranked 3"), Some((true, 3)));
        assert_eq!(parse_guess_options("3 --ranked"), Some((true, 3)));
        assert_eq!(parse_guess_options("3 —ranked"), Some((true, 3)));
        assert_eq!(parse_guess_options("3 –RANKED"), Some((true, 3)));

        for invalid in [
            "0",
            "6",
            "-1",
            "+3",
            "foo",
            "3 foo",
            "--ranked foo",
            "3 2",
            "--ranked --ranked",
            "999999999999999999999999999",
        ] {
            assert_eq!(parse_guess_options(invalid), None, "input={invalid:?}");
        }
    }

    #[test]
    fn select_questions_cycles_without_immediate_repeats_and_clamps_count() {
        let bank: Vec<QuizQuestion> = (0..4)
            .map(|i| sample_question(i, &format!("Q{i}")))
            .collect();
        let mut recent = VecDeque::new();

        // Pull 1 question at a time: all 4 unique questions must appear before any repeats.
        let mut seen = HashSet::new();
        for _ in 0..4 {
            let picked = select_questions(&bank, 1, &mut recent);
            assert_eq!(picked.len(), 1);
            assert!(seen.insert(picked[0].question_index));
        }
        assert_eq!(recent.len(), 3);

        // Next pick must be the oldest rolled-off question (not in the 3 most recent).
        let recent_snapshot: HashSet<i64> = recent.iter().copied().collect();
        let fifth = select_questions(&bank, 1, &mut recent);
        assert_eq!(fifth.len(), 1);
        assert!(!recent_snapshot.contains(&fifth[0].question_index));

        // Requesting more than available returns all questions exactly once.
        let all = select_questions(&bank, 10, &mut recent);
        assert_eq!(all.len(), 4);
        let all_ids: HashSet<i64> = all.iter().map(|q| q.question_index).collect();
        assert_eq!(all_ids.len(), 4);
        assert!(recent.len() <= 3);

        // Stale indices from an older edition are pruned cleanly.
        recent.extend([99, 100, 101, 102]);
        let refreshed = select_questions(&bank, 2, &mut recent);
        assert_eq!(refreshed.len(), 2);
        assert!(recent.iter().all(|idx| (0..4).contains(idx)));
    }

    #[tokio::test]
    async fn send_quiz_polls_sends_native_quiz_and_stops_on_first_failure() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("guess-send-stop").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir.path().to_owned()));
        let mut q0 = sample_question(0, "Question one?");
        q0.chat_id = -1;
        let mut q1 = sample_question(1, "Question two?");
        q1.chat_id = -1;
        let mut q2 = sample_question(2, "Question three?");
        q2.chat_id = -1;
        crate::recaps::tests::publish_with_quiz(
            dir.path(),
            "qtest",
            "Quiz",
            None,
            &[q0.clone(), q1.clone(), q2.clone()],
        )
        .await;
        state.recaps.reload().await.unwrap();

        let server = TestServer::new(vec![
            ExpectedRequest::new(
                "POST",
                "/bot123:test/SendPoll",
                response_with_status(
                    200,
                    br#"{"ok":true,"result":{"message_id":51,"date":1,"chat":{"id":-1,"type":"group","title":"Fixture"},"text":"fixture"}}"#.to_vec(),
                ),
            )
            .with_body_fragment(b"name=\"type\"\r\n\r\nquiz")
            .with_body_fragment(b"name=\"correct_option_ids\"\r\n\r\n[1]")
            .with_body_fragment("name=\"explanation\"\r\n\r\n来自 2026 年度统计。".as_bytes())
            .with_body_fragment(b"name=\"is_anonymous\"\r\n\r\ntrue")
            .with_body_fragment(b"name=\"shuffle_options\"\r\n\r\ntrue")
            .with_body_fragment(b"name=\"message_thread_id\"\r\n\r\n12"),
            ExpectedRequest::new(
                "POST",
                "/bot123:test/SendPoll",
                response_with_status(
                    400,
                    br#"{"ok":false,"error_code":400,"description":"Bad Request: fixture"}"#.to_vec(),
                ),
            )
            .with_body_fragment(b"Question two?"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let target = PollTarget {
            chat: ChatId(-1),
            thread: Some(teloxide::types::ThreadId(MessageId(12))),
            command: MessageId(34),
        };
        let (confirmed, skipped) =
            send_quiz_polls(&bot, &state, "qtest", target, vec![q0, q1, q2], None).await;
        assert_eq!((confirmed, skipped), (1, 0));
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn send_quiz_polls_skips_withdrawn_user_and_halts_on_group_suspension() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("guess-withdraw").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir.path().to_owned()));
        let q0 = QuizQuestion {
            chat_id: -1,
            question_index: 0,
            kind: "who_said_it".into(),
            question: "Withdrawn user?".into(),
            options: vec!["A".into(), "B".into()],
            correct_index: 0,
            explanation: "Skipped.".into(),
            subject_user_id: Some(1),
        };
        let q1 = QuizQuestion {
            chat_id: -1,
            question_index: 1,
            kind: "stats".into(),
            question: "Group question?".into(),
            options: vec!["A".into(), "B".into()],
            correct_index: 0,
            explanation: "Allowed.".into(),
            subject_user_id: None,
        };
        crate::recaps::tests::publish_with_quiz(
            dir.path(),
            "qw",
            "Quiz",
            None,
            &[q0.clone(), q1.clone()],
        )
        .await;
        state.recaps.reload().await.unwrap();
        state
            .recaps
            .withdraw(crate::recaps::Key {
                scope_kind: crate::recaps::Scope::UserGroup,
                chat_id: -1,
                user_id: 1,
            })
            .await
            .unwrap();

        let server = TestServer::new(vec![ExpectedRequest::new(
            "POST",
            "/bot123:test/SendPoll",
            response_with_status(
                200,
                br#"{"ok":true,"result":{"message_id":52,"date":1,"chat":{"id":-1,"type":"group","title":"Fixture"},"text":"fixture"}}"#.to_vec(),
            ),
        )
        .with_body_fragment(b"Group question?")]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let target = PollTarget {
            chat: ChatId(-1),
            thread: None,
            command: MessageId(34),
        };
        let (confirmed, skipped) = send_quiz_polls(
            &bot,
            &state,
            "qw",
            target,
            vec![q0.clone(), q1.clone()],
            None,
        )
        .await;
        assert_eq!((confirmed, skipped), (1, 1));

        state
            .recaps
            .withdraw(crate::recaps::Key {
                scope_kind: crate::recaps::Scope::Group,
                chat_id: -1,
                user_id: 0,
            })
            .await
            .unwrap();
        let (confirmed2, skipped2) =
            send_quiz_polls(&bot, &state, "qw", target, vec![q0, q1], None).await;
        assert_eq!((confirmed2, skipped2), (0, 2));
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn send_quiz_polls_stops_on_withdrawal_during_retry_after() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("guess-retry-withdraw").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir.path().to_owned()));
        let q0 = QuizQuestion {
            chat_id: -1,
            question_index: 0,
            kind: "who_said_it".into(),
            question: "Retry question?".into(),
            options: vec!["A".into(), "B".into()],
            correct_index: 0,
            explanation: "Stopped.".into(),
            subject_user_id: Some(1),
        };
        crate::recaps::tests::publish_with_quiz(
            dir.path(),
            "qw_retry",
            "Quiz",
            None,
            std::slice::from_ref(&q0),
        )
        .await;
        state.recaps.reload().await.unwrap();

        let server = TestServer::new(vec![ExpectedRequest::new(
            "POST",
            "/bot123:test/SendPoll",
            response_with_status(
                429,
                br#"{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 1","parameters":{"retry_after":1}}"#.to_vec(),
            ),
        )]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let target = PollTarget {
            chat: ChatId(-1),
            thread: None,
            command: MessageId(34),
        };
        let withdraw_state = state.clone();
        let withdraw_task = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            withdraw_state
                .recaps
                .withdraw(crate::recaps::Key {
                    scope_kind: crate::recaps::Scope::UserGroup,
                    chat_id: -1,
                    user_id: 1,
                })
                .await
                .unwrap();
        });
        let (confirmed, skipped) =
            send_quiz_polls(&bot, &state, "qw_retry", target, vec![q0], None).await;
        withdraw_task.await.unwrap();
        assert_eq!((confirmed, skipped), (0, 1));
        server.join().unwrap();
        state.db.shutdown().await;
    }
}
