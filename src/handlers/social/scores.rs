//! Short-lived scoreboards for explicitly non-anonymous quizzes only.
//! Telegram poll IDs identify answers. Never store the selected option.
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};
use teloxide::{
    prelude::*,
    types::{MaybeAnonymousUser, MessageId, PollAnswer, PollId},
};

use crate::handlers::access::command_access_allowed;
use crate::utils::text::truncate_with_ellipsis;

const TTL: Duration = Duration::from_secs(1800);
const MAX_BOARDS: usize = 64;
const MAX_PLAYERS: usize = 2000;
static BOARDS: Mutex<VecDeque<Board>> = Mutex::new(VecDeque::new());

struct Board {
    chat: ChatId,
    status: MessageId,
    command: &'static str,
    start: Instant,
    questions: Vec<(PollId, u8)>,
    players: HashMap<UserId, Player>,
    cleanup: Option<tokio::task::AbortHandle>,
}

impl Drop for Board {
    fn drop(&mut self) {
        if let Some(handle) = self.cleanup.take() {
            handle.abort();
        }
    }
}

struct Player {
    name: String,
    answered: u8,
    correct: u8,
}

impl Board {
    fn vote(&mut self, answer: &PollAnswer) -> bool {
        let MaybeAnonymousUser::User(user) = &answer.voter else {
            return false;
        };
        let Some((index, (_, correct))) = self
            .questions
            .iter()
            .enumerate()
            .find(|(_, (id, _))| id == &answer.poll_id)
        else {
            return false;
        };
        if self.players.len() >= MAX_PLAYERS && !self.players.contains_key(&user.id) {
            return true;
        }
        let mask = 1u8 << index;
        let player = self.players.entry(user.id).or_insert_with(|| Player {
            name: truncate_with_ellipsis(
                &user
                    .full_name()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                12,
            ),
            answered: 0,
            correct: 0,
        });
        player.correct &= !mask;
        if answer.option_ids.is_empty() {
            player.answered &= !mask;
            if player.answered == 0 {
                self.players.remove(&user.id);
            }
        } else {
            player.answered |= mask;
            if answer.option_ids.as_slice() == [*correct] {
                player.correct |= mask;
            }
        }
        true
    }

    fn standings(&self) -> String {
        if self.players.is_empty() {
            return "No votes recorded yet.".into();
        }
        let mut players: Vec<_> = self.players.values().collect();
        players
            .sort_by_key(|player| (std::cmp::Reverse(player.correct.count_ones()), &player.name));
        let mut lines = vec![format!("Top scores · {} players", players.len())];
        for player in players.into_iter().take(5) {
            lines.push(format!(
                "{}   {}/{}",
                player.name,
                player.correct.count_ones(),
                self.questions.len()
            ));
        }
        lines.join("\n")
    }
}

pub(crate) fn register(
    chat: ChatId,
    status: MessageId,
    poll: PollId,
    correct: u8,
    command: &'static str,
) {
    let mut boards = BOARDS.lock();
    boards.retain(|b| b.start.elapsed() < TTL);
    if let Some(board) = boards
        .iter_mut()
        .find(|b| b.chat == chat && b.status == status)
    {
        if board.questions.len() >= 8 {
            return;
        }
        board.questions.push((poll, correct));
        return;
    }
    if boards.len() >= MAX_BOARDS {
        boards.pop_front();
    }
    let cleanup = tokio::spawn(async move {
        tokio::time::sleep(TTL).await;
        BOARDS.lock().retain(|b| b.start.elapsed() < TTL);
    })
    .abort_handle();
    boards.push_back(Board {
        chat,
        status,
        command,
        start: Instant::now(),
        questions: vec![(poll, correct)],
        players: HashMap::new(),
        cleanup: Some(cleanup),
    });
}

pub(crate) fn has_all(chat: ChatId, status: MessageId, count: usize) -> bool {
    BOARDS.lock().iter().any(|board| {
        board.chat == chat
            && board.status == status
            && board.start.elapsed() < TTL
            && board.questions.len() == count
    })
}

pub(crate) fn discard(chat: ChatId, status: MessageId) {
    BOARDS
        .lock()
        .retain(|board| board.chat != chat || board.status != status);
}

pub(crate) async fn record(answer: PollAnswer) -> crate::HandlerResult {
    for board in BOARDS.lock().iter_mut().filter(|b| b.start.elapsed() < TTL) {
        if board.vote(&answer) {
            break;
        }
    }
    Ok(())
}

pub(crate) async fn show(bot: Bot, query: CallbackQuery) -> anyhow::Result<()> {
    let scores = query.message.as_ref().and_then(|msg| {
        let chat = msg.chat().id;
        let user_id = i64::try_from(query.from.id.0).ok()?;
        BOARDS
            .lock()
            .iter()
            .find(|b| b.chat == chat && b.status == msg.id() && b.start.elapsed() < TTL)
            .filter(|b| command_access_allowed(user_id, chat.0, b.command))
            .map(Board::standings)
    });
    let _ = tokio::time::timeout(
        super::API_TIMEOUT,
        bot.answer_callback_query(query.id)
            .text(scores.unwrap_or_else(|| "Scores are no longer available.".into()))
            .show_alert(true),
    )
    .await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vote_changes_and_retractions_are_idempotent_and_poll_scoped() {
        let mut board = Board {
            chat: ChatId(-1),
            status: MessageId(1),
            command: "quiz",
            start: Instant::now(),
            questions: vec![("one".into(), 1), ("two".into(), 0)],
            players: HashMap::new(),
            cleanup: None,
        };
        let answer = |poll: &str, opts: &[u8]| {
            serde_json::from_value(serde_json::json!({"poll_id":poll,"user":{"id":2,"first_name":"Ada","is_bot":false},"option_ids":opts})).unwrap()
        };
        board.vote(&answer("other", &[1]));
        assert!(board.players.is_empty());
        board.vote(&answer("one", &[1]));
        board.vote(&answer("one", &[1]));
        board.vote(&answer("two", &[0]));
        assert!(board.standings().contains("2/2"));
        board.vote(&answer("one", &[0]));
        assert!(board.standings().contains("1/2"));
        board.vote(&answer("two", &[]));
        assert!(board.standings().contains("0/2"));
        board.vote(&answer("one", &[]));
        assert!(board.players.is_empty());
    }
}
