//! Explicit local-only test runner for a single group cover. No production
//! dispatcher, membership exceptions, public replies or private portraits.
use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use teloxide::dispatching::UpdateFilterExt;
use teloxide::prelude::*;
use teloxide::types::InputRichMessage;
use teloxide::RequestError;

use super::{access, caller, delivery, group};
use crate::config::CONFIG;
use crate::recaps::{CachedMedia, RecapStore, Report};
use crate::utils::telegram::polling::safe_polling;
use crate::utils::telegram::retry_telegram;
use crate::Command;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    owner_id: i64,
    bot_id: i64,
    group_id: i64,
    edition_id: String,
}

struct Preview {
    target: Target,
    store: RecapStore,
    report: Report,
}

impl Preview {
    async fn load(root: &Path, bot_id: i64) -> Result<Self> {
        let target: Target =
            serde_json::from_slice(&tokio::fs::read(root.join("target.json")).await?)?;
        ensure!(
            target.bot_id == bot_id
                && bot_id > 0
                && target.group_id < 0
                && access::recap_owner(target.owner_id),
            "preview bot or owner mismatch"
        );
        let store = RecapStore::new(root.to_owned());
        ensure!(
            store.reload().await? == 1,
            "stage just one reviewed group report"
        );
        let report = store
            .lookup(group(target.group_id))
            .await?
            .context("missing preview report")?;
        ensure!(
            report.edition_id == target.edition_id,
            "preview edition mismatch"
        );
        Ok(Self {
            target,
            store,
            report,
        })
    }

    async fn card(&self) -> Result<InputRichMessage> {
        let png = self
            .store
            .art(&self.report)
            .await?
            .context("missing or withdrawn preview artwork")?;
        delivery::preview_card(&self.report.content, png)
    }

    async fn send(&self, bot: &Bot) -> Result<()> {
        let owner = ChatId(self.target.owner_id);
        let bot_id = self.target.bot_id as u64;
        let _guard = self.store.lock(&self.report).await;
        let cached = self.store.cached(&self.report, bot_id).await?;
        let mut reuse = cached.is_some();
        let mut card = match cached {
            Some(media) => delivery::cached_preview(&self.report, media),
            None => self.card().await?,
        };
        let mut retries = 0;
        let sent = loop {
            ensure!(self.store.current(&self.report).await?, "preview withdrawn");
            match bot
                .send_rich_message(owner, card.clone())
                .protect_content(true)
                .await
            {
                Ok(message) => break message,
                Err(err) if reuse && delivery::invalid_photo(&err) => {
                    reuse = false;
                    card = self.card().await?;
                }
                Err(err) => {
                    // The remote end might already have accepted a timed-out upload.
                    // Retry only a failed connection or an explicit flood rejection.
                    let reason = failure_kind(&err);
                    tracing::warn!(reason, reuse, retries, "Yearbook send failed");
                    let Some(delay) = delivery::safe_retry_delay(&err, retries) else {
                        anyhow::bail!("Preview delivery unconfirmed ({reason})");
                    };
                    retries += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        };
        ensure!(
            sent.chat.id == owner && sent.rich_message().is_some(),
            "unexpected preview response"
        );
        if !reuse {
            if let Some(file_id) = delivery::photo_id(&sent) {
                let media = CachedMedia {
                    file_id,
                    legend: self.report.content.motifs.clone(),
                };
                if self
                    .store
                    .cache(&self.report, bot_id, &media)
                    .await
                    .is_err()
                {
                    tracing::warn!("Could not save preview photo reference");
                }
            }
        }
        tracing::info!(reuse, "Telegram confirmed private group yearbook preview");
        Ok(())
    }
}

fn failure_kind(err: &RequestError) -> &'static str {
    match err {
        RequestError::Network(e) if e.is_connect() => "connect",
        RequestError::Network(e) if e.is_timeout() => "timeout",
        RequestError::Network(_) => "transport",
        RequestError::Api(_) => "api rejection",
        RequestError::InvalidJson { .. } => "response decoding",
        RequestError::RetryAfter(_) => "flood control",
        RequestError::Io(_) => "file IO",
        RequestError::MigrateToChatId(_) => "migration",
    }
}

fn owner_request(msg: &Message, owner: i64) -> bool {
    msg.chat.is_private() && msg.chat.id.0 == owner && caller(msg) == Some(owner)
}

async fn show(bot: Bot, preview: Arc<Preview>, msg: Message, cmd: Command) -> crate::HandlerResult {
    if !owner_request(&msg, preview.target.owner_id) {
        return Ok(());
    }
    match cmd {
        Command::Group2026 => {
            if access::panel_open_limited(UserId(preview.target.owner_id as u64)) {
                return Ok(());
            }
            if let Err(error) = preview.send(&bot).await {
                let _ = bot.send_message(msg.chat.id, super::FAILURE).await;
                return Err(error.into());
            }
        }
        Command::Start(_) | Command::Recap | Command::My2026(_) => {
            bot.send_message(
                msg.chat.id,
                "本地预览模式 · 发送 /group2026 查看已审核的群聊样稿。此模式不提供个人画像。",
            )
            .await?;
        }
        _ => {}
    }
    Ok(())
}

pub(crate) async fn run(check_only: bool) -> Result<()> {
    let bot = Bot::new(CONFIG.telegram.bot_token.clone());
    let id = CONFIG
        .telegram
        .bot_token
        .split_once(':')
        .context("invalid test bot token")?
        .0
        .parse::<i64>()?;
    let preview = Preview::load(Path::new("data/recap-preview"), id).await?;
    let card = preview.card().await?;
    ensure!(card
        .blocks
        .as_ref()
        .is_some_and(|blocks| !blocks.is_empty()));
    if check_only {
        println!("Owner binding, edition, artwork and rich blocks verified offline.");
        return Ok(());
    }
    ensure!(
        retry_telegram("preview bot identity", || bot.get_me())
            .await?
            .id
            .0
            == id as u64,
        "wrong test bot"
    );
    ensure!(
        retry_telegram("preview webhook check", || bot.get_webhook_info())
            .await?
            .url
            .is_none(),
        "preview requires a dedicated polling bot"
    );
    let listener = safe_polling(bot.clone()).await;
    let handler = Update::filter_message()
        .filter_command::<Command>()
        .endpoint(show);
    tracing::info!(
        "Preview only. Send /group2026 in the owner's test-bot DM. Ctrl+C stops polling."
    );
    Dispatcher::builder(bot, handler)
        .dependencies(dptree::deps![Arc::new(preview)])
        .default_handler(|_| async {})
        .enable_ctrlc_handler()
        .build()
        .dispatch_with_listener(
            listener,
            LoggingErrorHandler::with_custom_text("Preview polling error"),
        )
        .await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

    #[tokio::test]
    async fn cached_send_retries_flood_rejection_but_never_replays_uncertain_result() {
        let dir = tempfile::tempdir().unwrap();
        crate::recaps::tests::publish(dir.path(), "preview", "Tea", None).await;
        let store = RecapStore::new(dir.path().to_owned());
        store.reload().await.unwrap();
        let report = store.lookup(group(-1)).await.unwrap().unwrap();
        store
            .cache(
                &report,
                123,
                &CachedMedia {
                    file_id: "cached-cover".into(),
                    legend: vec![],
                },
            )
            .await
            .unwrap();
        let preview = Preview {
            store,
            report,
            target: Target {
                owner_id: 1,
                bot_id: 123,
                group_id: -1,
                edition_id: "preview".into(),
            },
        };
        let expected = |status, body: &str| {
            ExpectedRequest::new(
                "POST",
                "/bot123:test/SendRichMessage",
                response_with_status(status, body.as_bytes().to_vec()),
            )
            .with_body_fragment(b"cached-cover")
            .with_body_fragment(b"name=\"chat_id\"\r\n\r\n1\r\n")
        };
        let server = TestServer::new(vec![
            expected(
                429,
                r#"{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 1","parameters":{"retry_after":1}}"#,
            ),
            expected(
                200,
                r#"{"ok":true,"result":{"message_id":10,"date":100,"chat":{"id":1,"type":"private","first_name":"Test"},"rich_message":{"blocks":[{"type":"paragraph","text":"Tea"}]}}}"#,
            ),
            expected(200, r#"{"ok":true,"result":{}}"#),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        preview.send(&bot).await.unwrap();
        assert!(preview
            .send(&bot)
            .await
            .unwrap_err()
            .to_string()
            .contains("response decoding"));
        server.join().unwrap();
    }

    #[test]
    fn no_group_or_other_dm_can_select_an_owner_preview() {
        for (chat, user, kind, expected) in [
            (-9, 1, "group", false),
            (2, 2, "private", false),
            (1, 2, "private", false),
            (1, 1, "private", true),
        ] {
            let msg:Message=serde_json::from_value(serde_json::json!({
                "message_id":1,"date":100,"chat":{"id":chat,"type":kind,"title":"Chat","first_name":"Test"},
                "from":{"id":user,"is_bot":false,"first_name":"Test"},"text":"/group2026"
            })).unwrap();
            assert_eq!(owner_request(&msg, 1), expected);
        }
    }
}
