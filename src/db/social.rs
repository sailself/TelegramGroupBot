use anyhow::Result;
use chrono::{DateTime, Utc};
use sqlx::FromRow;

use crate::db::database::Database;

const CATCHUP_SCAN_LIMIT: usize = 400;
const DISCUSSION_LIMIT: i64 = 40;

#[derive(Debug, FromRow)]
pub(crate) struct DiscussionMessage {
    pub id: i64,
    pub author: Option<String>,
    pub text: String,
    pub replies_to_requester: bool,
}

pub(crate) struct CatchupHistory {
    pub last_activity: DateTime<Utc>,
    pub messages: Vec<DiscussionMessage>,
    pub capped: bool,
}

impl Database {
    pub(crate) async fn catchup_history(
        &self,
        chat_id: i64,
        user_id: i64,
        command_id: i64,
        bot_user_id: i64,
    ) -> Result<Option<CatchupHistory>> {
        self.flush_pending_writes().await?;
        let mut transaction = self.pool.begin().await?;
        let last_activity = sqlx::query_as::<_, (i64, DateTime<Utc>)>(
            "SELECT message_id, date FROM messages
             WHERE chat_id = ? AND user_id = ? AND message_id < ? AND is_synthetic_record = 0
             ORDER BY message_id DESC LIMIT 1",
        )
        .bind(chat_id)
        .bind(user_id)
        .bind(command_id)
        .fetch_optional(&mut *transaction)
        .await?;
        let Some((last_id, last_activity)) = last_activity else {
            return Ok(None);
        };

        let mut messages = sqlx::query_as::<_, DiscussionMessage>(
            "SELECT m.message_id AS id, substr(m.username, 1, 80) AS author,
                    substr(m.text, 1, 800) AS text,
                    coalesce(parent.user_id = ?, 0) AS replies_to_requester
             FROM messages m
             LEFT JOIN messages parent ON parent.chat_id = m.chat_id
                                       AND parent.message_id = m.reply_to_message_id
             WHERE m.chat_id = ? AND m.message_id > ? AND m.message_id < ?
                   AND m.is_command = 0 AND m.is_synthetic_record = 0
                   AND m.user_id IS NOT ? AND m.user_id IS NOT ?
                   AND trim(m.text) <> ''
             ORDER BY m.message_id DESC LIMIT ?",
        )
        .bind(user_id)
        .bind(chat_id)
        .bind(last_id)
        .bind(command_id)
        .bind(user_id)
        .bind(bot_user_id)
        .bind(CATCHUP_SCAN_LIMIT as i64 + 1)
        .fetch_all(&mut *transaction)
        .await?;
        transaction.commit().await?;
        let capped = messages.len() > CATCHUP_SCAN_LIMIT;
        messages.truncate(CATCHUP_SCAN_LIMIT);
        Ok(Some(CatchupHistory {
            last_activity,
            messages,
            capped,
        }))
    }

    /// Returns the latest discussion at or before the chosen message, oldest first.
    pub(crate) async fn social_discussion(
        &self,
        chat_id: i64,
        anchor_id: i64,
        bot_user_id: i64,
    ) -> Result<Vec<DiscussionMessage>> {
        self.flush_pending_writes().await?;
        let mut messages = sqlx::query_as::<_, DiscussionMessage>(
            "SELECT message_id AS id, substr(username, 1, 80) AS author,
                    substr(text, 1, 400) AS text, 0 AS replies_to_requester
             FROM messages WHERE chat_id = ? AND message_id <= ? AND trim(text) <> ''
                    AND is_command = 0 AND is_synthetic_record = 0 AND user_id IS NOT ?
             ORDER BY message_id DESC LIMIT ?",
        )
        .bind(chat_id)
        .bind(anchor_id)
        .bind(bot_user_id)
        .bind(DISCUSSION_LIMIT)
        .fetch_all(&self.pool)
        .await?;
        messages.reverse();
        Ok(messages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::messages::build_message_insert;
    use crate::db::test_support::init_test_db;

    #[tokio::test]
    async fn catchup_stops_at_command_and_only_follows_in_chat_users_and_replies() {
        let db = init_test_db("social-catchup").await;
        for (chat, id, user, parent, command, synthetic) in [
            (1, 1, 12, None, false, false),
            (2, 2, 12, None, false, false),
            (1, 3, 13, Some(2), false, false),
            (1, 4, 13, Some(1), false, false),
            (1, 5, 14, None, false, true),
            (1, 6, 77, None, false, false),
            (1, 7, 12, None, true, false),
            (1, 8, 15, None, false, false),
        ] {
            db.queue_message_insert(build_message_insert(
                Some(user),
                None,
                Some("discussion".into()),
                None,
                Utc::now(),
                parent,
                Some(chat),
                Some(id),
                None,
                false,
                None,
                command,
                synthetic,
            ))
            .await
            .unwrap();
        }

        let history = db.catchup_history(1, 12, 7, 77).await.unwrap().unwrap();
        let replies: Vec<_> = history
            .messages
            .iter()
            .map(|row| (row.id, row.replies_to_requester))
            .collect();
        assert_eq!(replies, [(4, true), (3, false)]);
        assert!(!history.capped);
        assert!(db.catchup_history(1, 99, 7, 77).await.unwrap().is_none());
        assert_eq!(
            db.social_discussion(1, 7, 77)
                .await
                .unwrap()
                .into_iter()
                .map(|row| row.id)
                .collect::<Vec<_>>(),
            [1, 3, 4]
        );
        db.shutdown().await;
    }
}
