//! Telegram private-chat answer drafts and their Stop lifecycle.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use teloxide::prelude::*;
use teloxide::types::{DraftId, MessageGenerationStopped, MessageId, ThreadId};
use teloxide::RequestError;
use tokio::sync::watch;
use tokio::time::{self, Instant};
use tracing::debug;

use crate::llm::answer_preview::with_preview;
use crate::state::AppState;

const DRAFT_UPDATE_INTERVAL: Duration = Duration::from_millis(750);
const DRAFT_SEND_TIMEOUT: Duration = Duration::from_secs(4);
const DRAFT_REFRESH_INTERVAL: Duration = Duration::from_secs(20);
const DRAFT_MAX_CONSECUTIVE_RETRIES: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DraftKey {
    chat_id: ChatId,
    thread_id: Option<ThreadId>,
    draft_id: DraftId,
}

#[derive(Clone, Default)]
pub(crate) struct DraftRegistry {
    active: Arc<Mutex<HashMap<DraftKey, watch::Sender<bool>>>>,
}

impl DraftRegistry {
    fn register(&self, key: DraftKey) -> ActiveDraft {
        let (sender, stopped) = watch::channel(false);
        self.active.lock().insert(key, sender);
        ActiveDraft {
            registry: self.clone(),
            key,
            stopped,
        }
    }

    fn stop(&self, key: DraftKey) {
        // Publish the signal under the registry lock so sealing a completed
        // request cannot race with withdrawing its entry.
        let mut active = self.active.lock();
        if let Some(sender) = active.remove(&key) {
            sender.send_replace(true);
        }
    }
}

struct ActiveDraft {
    registry: DraftRegistry,
    key: DraftKey,
    stopped: watch::Receiver<bool>,
}

impl Drop for ActiveDraft {
    fn drop(&mut self) {
        self.registry.active.lock().remove(&self.key);
    }
}

pub(crate) async fn stop_message_generation(
    state: AppState,
    event: MessageGenerationStopped,
) -> crate::HandlerResult {
    if event.chat.is_private() {
        state.answer_drafts.stop(DraftKey {
            chat_id: event.chat.id,
            thread_id: event.message_thread_id,
            draft_id: event.draft_id,
        });
    }
    Ok(())
}

pub(crate) enum Generation<T> {
    Finished { result: T, draft_sent: bool },
    Stopped,
}

/// Race only generation against Stop. The caller delivers its persistent
/// answer or a cancellation status after this function has drained the draft
/// sender and removed the Stop registration.
pub(crate) async fn run_private_generation<T>(
    bot: &Bot,
    registry: &DraftRegistry,
    chat_id: ChatId,
    thread_id: Option<ThreadId>,
    status_message_id: MessageId,
    work: impl Future<Output = T>,
) -> Generation<T> {
    // A status message is unique within the chat and survives bot restarts.
    let draft_id = DraftId(i64::from(status_message_id.0));
    let key = DraftKey {
        chat_id,
        thread_id,
        draft_id,
    };
    let mut draft = registry.register(key);
    let (preview, updates) = watch::channel(String::new());
    let (done, shutdown) = watch::channel(false);
    let sender = send_updates(bot, key, updates, shutdown);
    let generate = async {
        let result = tokio::select! {
            biased;
            _ = draft.stopped.wait_for(|stopped| *stopped) => None,
            result = with_preview(preview, work) => Some(result),
        };
        done.send_replace(true);
        result
    };
    let (result, draft_sent) = tokio::join!(generate, sender);
    // Stop arriving while the final Telegram draft update was in flight
    // still takes effect. Later Stop events cannot cancel final delivery.
    let stopped = {
        let mut active = registry.active.lock();
        active.remove(&key);
        *draft.stopped.borrow()
    };
    match result {
        Some(result) if !stopped => Generation::Finished { result, draft_sent },
        _ => Generation::Stopped,
    }
}

async fn send_updates(
    bot: &Bot,
    key: DraftKey,
    mut updates: watch::Receiver<String>,
    mut done: watch::Receiver<bool>,
) -> bool {
    // An interrupted Telegram reply is ambiguous. Flush a potentially
    // visible draft with a persistent answer in that case too.
    let mut possibly_published = false;
    let mut retries = 0;
    let mut next_send = Instant::now();
    loop {
        tokio::select! {
            biased;
            _ = done.wait_for(|done| *done) => return possibly_published,
            _ = time::sleep_until(next_send) => {}
        }
        let text = updates.borrow_and_update().clone();
        let mut request = bot
            .send_message_draft(key.chat_id, key.draft_id)
            .text(if text.trim().is_empty() {
                String::new()
            } else {
                text
            })
            .can_stop(true)
            .keep_on_stop(false);
        if let Some(thread_id) = key.thread_id {
            request = request.message_thread_id(thread_id);
        }
        let retry_after = match time::timeout(DRAFT_SEND_TIMEOUT, request).await {
            Ok(Ok(_)) => {
                possibly_published = true;
                retries = 0;
                None
            }
            Ok(Err(RequestError::RetryAfter(wait))) => {
                Some(wait.duration().max(DRAFT_UPDATE_INTERVAL))
            }
            Ok(Err(RequestError::Network(_) | RequestError::Io(_))) | Err(_) => {
                possibly_published = true;
                Some(DRAFT_UPDATE_INTERVAL)
            }
            Ok(Err(err)) => {
                debug!("Telegram answer draft unavailable: {err}");
                return possibly_published;
            }
        };
        if let Some(delay) = retry_after {
            if retries == DRAFT_MAX_CONSECUTIVE_RETRIES {
                debug!("Telegram answer draft reached its transient retry limit");
                return possibly_published;
            }
            retries += 1;
            next_send = Instant::now() + delay;
            continue;
        }
        next_send = Instant::now() + DRAFT_UPDATE_INTERVAL;
        tokio::select! {
            biased;
            _ = done.wait_for(|done| *done) => return possibly_published,
            changed = updates.changed() => if changed.is_err() { return possibly_published; },
            _ = time::sleep(DRAFT_REFRESH_INTERVAL) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

    static OBSERVED_DRAFTS: AtomicUsize = AtomicUsize::new(0);

    fn acknowledge_mock_draft(_: &[u8]) -> Vec<u8> {
        OBSERVED_DRAFTS.fetch_add(1, Ordering::Release);
        response_with_status(200, br#"{"ok":true,"result":true}"#.to_vec())
    }

    async fn wait_for_mock_drafts(count: usize) {
        time::timeout(Duration::from_secs(5), async {
            while OBSERVED_DRAFTS.load(Ordering::Acquire) < count {
                time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("mock Telegram received draft");
    }

    #[tokio::test]
    async fn publishes_partial_text_then_stop_drops_in_flight_work() {
        let server = TestServer::new(vec![
            ExpectedRequest::new("POST", "/bot123:test/SendMessageDraft", Vec::new())
                .with_body_fragment(br#""draft_id":9"#)
                .with_body_fragment(br#""message_thread_id":6"#)
                .with_body_fragment(br#""can_stop":true"#)
                .with_body_fragment(br#""text":"""#)
                .with_response_from_body(acknowledge_mock_draft),
            ExpectedRequest::new("POST", "/bot123:test/SendMessageDraft", Vec::new())
                .with_body_fragment(br#""draft_id":9"#)
                .with_body_fragment(br#""text":"Partial answer""#)
                .with_response_from_body(acknowledge_mock_draft),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let registry = DraftRegistry::default();
        let chat_id = ChatId(8);
        let thread_id = Some(ThreadId(MessageId(6)));
        let (work_dropped, dropped) = watch::channel(false);
        struct WorkGuard(watch::Sender<bool>);
        impl Drop for WorkGuard {
            fn drop(&mut self) {
                self.0.send_replace(true);
            }
        }
        let (result, ()) = tokio::join!(
            run_private_generation(&bot, &registry, chat_id, thread_id, MessageId(9), async {
                let _guard = WorkGuard(work_dropped);
                wait_for_mock_drafts(1).await;
                crate::llm::answer_preview::PreviewText::begin()
                    .unwrap()
                    .push("Partial answer");
                std::future::pending::<()>().await;
            }),
            async {
                wait_for_mock_drafts(2).await;
                registry.stop(DraftKey {
                    chat_id,
                    thread_id,
                    draft_id: DraftId(9),
                });
            },
        );
        assert!(matches!(result, Generation::Stopped));
        assert!(*dropped.borrow());
        assert!(registry.active.lock().is_empty());
        server.join().unwrap();
    }

    #[test]
    fn stop_is_scoped_to_the_registered_chat_thread_and_draft() {
        let registry = DraftRegistry::default();
        let key = DraftKey {
            chat_id: ChatId(8),
            thread_id: Some(ThreadId(MessageId(6))),
            draft_id: DraftId(4),
        };
        let guard = registry.register(key);
        registry.stop(DraftKey {
            chat_id: ChatId(9),
            ..key
        });
        registry.stop(DraftKey {
            thread_id: None,
            ..key
        });
        registry.stop(DraftKey {
            draft_id: DraftId(5),
            ..key
        });
        assert!(!*guard.stopped.borrow());
        registry.stop(key);
        assert!(*guard.stopped.borrow());
        assert!(registry.active.lock().is_empty());
    }

    #[test]
    fn dropping_generation_removes_the_stop_registration() {
        let registry = DraftRegistry::default();
        let key = DraftKey {
            chat_id: ChatId(7),
            thread_id: None,
            draft_id: DraftId(3),
        };
        drop(registry.register(key));
        assert!(registry.active.lock().is_empty());
    }
}
