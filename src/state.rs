use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};
use teloxide::types::{ChatId, FileId, MediaGroupId, MessageId};
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore};
use tokio::task::AbortHandle;

use crate::config::CONFIG;
use crate::db::database::Database;
use crate::handlers::agent_model_picker::PendingAgentModelRequest;
use crate::handlers::enrichment::Enrichment;
use crate::handlers::video::selection::Vid2MenuCallbacks;
use crate::llm::openai_codex::{CodexReasoningEffortOption, CodexRemoteModel};
use crate::utils::timing::CommandTimer;

static NEXT_PENDING_GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QaCommandMode {
    Standard,
    Quick,
    ChatContext,
    ChatSearch,
}

impl QaCommandMode {
    pub fn requires_custom_tools(self) -> bool {
        matches!(self, Self::ChatContext | Self::ChatSearch)
    }

    pub fn requires_chat_search_index(self) -> bool {
        matches!(self, Self::ChatContext | Self::ChatSearch)
    }
}

#[derive(Debug)]
pub struct PendingQRequest {
    pub message_thread_id: Option<teloxide::types::ThreadId>,
    pub is_private: bool,
    pub user_id: i64,
    /// The question every model but Gemini reads: YouTube links stay in the text.
    pub query: String,
    /// Chronological reply history frozen at intake for standard /q requests.
    pub reply_context: Option<Vec<crate::db::models::MessageRow>>,
    pub telegram_language_code: Option<String>,
    /// Media, YouTube inputs and fetched link content for this request. The
    /// fetched text is structured, never pre-spliced into `query`: it reaches
    /// the prompt only through `handlers::enrichment::render_sources`.
    pub enrichment: Enrichment,
    /// Gemini's version of `query` when it carries YouTube links. It replaces
    /// `query` only once Gemini is known to answer, so a request still waiting
    /// on the picker or its timeout keeps the links every other model needs.
    pub gemini_youtube: Option<GeminiYoutubeInput>,
    pub chat_id: i64,
    pub message_id: i64,
    pub selection_message_id: i64,
    pub llm_invocation_id: Option<i64>,
    pub timestamp: i64,
    pub command_timer: Option<CommandTimer>,
    pub mode: QaCommandMode,
}

/// A question as Gemini reads it: its YouTube links lifted out of the text
/// (each left as a `YouTube_<id>` marker) and attached as video inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiYoutubeInput {
    pub query: String,
    pub urls: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageGenerationModel {
    Gemini,
    CodexGptImage2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingImageCommand {
    Img,
    Image,
    Paintme,
    Portraitme,
}

impl PendingImageCommand {
    /// Commands whose interactive menu only asks for the image model before running.
    pub fn is_single_step_model_picker(self) -> bool {
        matches!(self, Self::Img | Self::Paintme | Self::Portraitme)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageSelectionStage {
    Model,
    Resolution,
    AspectRatio,
    CodexSize,
}

#[derive(Debug, Clone)]
pub struct PendingImageRequest {
    pub selection_gate: Arc<AsyncMutex<()>>,
    pub stage: ImageSelectionStage,
    pub deadline: tokio::time::Instant,

    pub user_id: i64,
    pub chat_id: i64,
    pub message_id: i64,
    pub command: PendingImageCommand,
    pub prompt: String,
    pub image_urls: Vec<String>,
    pub link_context: String,
    pub selection_message_id: i64,
    pub llm_invocation_id: Option<i64>,
    pub model: Option<ImageGenerationModel>,
    pub codex_size: Option<String>,
    pub resolution: Option<String>,
    pub aspect_ratio: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PendingCodexModelRequest {
    pub admin_user_id: i64,
    pub account_id: String,
    pub chat_id: i64,
    pub selection_message_id: i64,
    pub timestamp: i64,
    pub page: usize,
    pub etag: Option<String>,
    pub models: Vec<CodexRemoteModel>,
}

#[derive(Debug, Clone)]
pub struct PendingCodexReasoningRequest {
    pub admin_user_id: i64,
    pub account_id: String,
    pub model_slug: String,
    pub chat_id: i64,
    pub selection_message_id: i64,
    pub timestamp: i64,
    pub supported_levels: Vec<CodexReasoningEffortOption>,
}

#[derive(Debug, Clone)]
pub struct ActiveCodexLogin {
    pub admin_user_id: i64,
    pub chat_id: i64,
    pub status_message_id: i64,
    pub verification_url: String,
    pub user_code: String,
    pub started_at: i64,
    pub cancel_flag: Arc<AtomicBool>,
}

struct PendingEntry<T> {
    generation: u64,
    request: T,
    /// Handle of the timeout task armed by [`PendingRequests`].
    timeout: Option<AbortHandle>,
}

impl<T> PendingEntry<T> {
    fn cancel_timeout(self) -> T {
        if let Some(timeout) = self.timeout {
            timeout.abort();
        }
        self.request
    }
}

/// Interactive requests waiting on a user's inline-keyboard choice, keyed by
/// the selection message. Each entry may carry a timeout task that removes
/// the request and hands it to a fallback once the user stops responding;
/// resolving the request through [`PendingEntryGuard::take`] cancels that
/// task so a late timeout can never double-process a request.
pub struct PendingRequests<T> {
    entries: Arc<Mutex<HashMap<String, PendingEntry<T>>>>,
}

impl<T> Clone for PendingRequests<T> {
    fn clone(&self) -> Self {
        Self {
            entries: Arc::clone(&self.entries),
        }
    }
}

impl<T> Default for PendingRequests<T> {
    fn default() -> Self {
        Self {
            entries: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl<T> PendingRequests<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store `request` under `key` with no deadline. Replaces (and cancels the
    /// timeout of) any request already stored under the same key.
    #[cfg(test)]
    pub fn insert(&self, key: String, request: T) {
        let generation = NEXT_PENDING_GENERATION.fetch_add(1, Ordering::Relaxed);
        let previous = self.entries.lock().insert(
            key,
            PendingEntry {
                generation,
                request,
                timeout: None,
            },
        );
        if let Some(previous) = previous {
            previous.cancel_timeout();
        }
    }

    fn insert_and_arm<F>(&self, key: String, request: T, spawn_timeout: F)
    where
        F: FnOnce(Arc<Mutex<HashMap<String, PendingEntry<T>>>>, String, u64) -> AbortHandle,
    {
        let generation = NEXT_PENDING_GENERATION.fetch_add(1, Ordering::Relaxed);
        let previous = self.entries.lock().insert(
            key.clone(),
            PendingEntry {
                generation,
                request,
                timeout: None,
            },
        );
        if let Some(previous) = previous {
            previous.cancel_timeout();
        }
        let handle = spawn_timeout(Arc::clone(&self.entries), key.clone(), generation);
        let mut entries = self.entries.lock();
        if let Some(entry) = entries.get_mut(&key) {
            if entry.generation == generation {
                entry.timeout = Some(handle);
                return;
            }
        }
        handle.abort();
    }

    /// Store `request` under `key` and, unless it is taken first, remove it
    /// after `timeout` and pass it to `on_timeout`.
    pub fn insert_with_timeout<F, Fut>(
        &self,
        key: String,
        request: T,
        timeout: Duration,
        on_timeout: F,
    ) where
        T: Send + 'static,
        F: FnOnce(T) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.insert_and_arm(key, request, move |shared, task_key, generation| {
            tokio::spawn(async move {
                tokio::time::sleep(timeout).await;
                let expired = {
                    let mut entries = shared.lock();
                    if entries
                        .get(&task_key)
                        .is_some_and(|entry| entry.generation == generation)
                    {
                        entries.remove(&task_key).map(|entry| entry.request)
                    } else {
                        None
                    }
                };
                if let Some(request) = expired {
                    on_timeout(request).await;
                }
            })
            .abort_handle()
        });
    }

    pub fn insert_with_deadline<F, Fut>(
        &self,
        key: String,
        request: T,
        deadline: fn(&T) -> tokio::time::Instant,
        on_timeout: F,
    ) where
        T: Send + 'static,
        F: FnOnce(T) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.insert_and_arm(key, request, move |shared, task_key, generation| {
            tokio::spawn(async move {
                loop {
                    let next = {
                        let entries = shared.lock();
                        match entries.get(&task_key) {
                            Some(entry) if entry.generation == generation => {
                                deadline(&entry.request)
                            }
                            _ => return,
                        }
                    };
                    tokio::time::sleep_until(next).await;
                    let expired = {
                        let mut entries = shared.lock();
                        match entries.get(&task_key) {
                            Some(entry) if entry.generation == generation => {
                                if deadline(&entry.request) <= tokio::time::Instant::now() {
                                    entries.remove(&task_key).map(|entry| entry.request)
                                } else {
                                    None
                                }
                            }
                            _ => return,
                        }
                    };
                    if let Some(request) = expired {
                        on_timeout(request).await;
                        return;
                    }
                }
            })
            .abort_handle()
        });
    }

    /// Lock the entry under `key` for inspection, mutation, or removal.
    pub fn entry<'a>(&'a self, key: &'a str) -> PendingEntryGuard<'a, T> {
        PendingEntryGuard {
            key,
            entries: self.entries.lock(),
        }
    }

    /// Number of requests currently waiting on a selection.
    pub fn count(&self) -> usize {
        self.entries.lock().len()
    }
}

/// Locked view of one pending request; holds the map lock until dropped, so
/// a read-decide-take sequence is atomic with respect to other callbacks.
pub struct PendingEntryGuard<'a, T> {
    key: &'a str,
    entries: MutexGuard<'a, HashMap<String, PendingEntry<T>>>,
}

impl<T> PendingEntryGuard<'_, T> {
    pub fn get(&self) -> Option<&T> {
        self.entries.get(self.key).map(|entry| &entry.request)
    }

    pub fn get_mut(&mut self) -> Option<&mut T> {
        self.entries
            .get_mut(self.key)
            .map(|entry| &mut entry.request)
    }

    /// Remove the request, cancelling its timeout task.
    pub fn take(&mut self) -> Option<T> {
        self.entries
            .remove(self.key)
            .map(PendingEntry::cancel_timeout)
    }

    /// Replace an existing request while cancelling and detaching any armed timeout.
    /// Does not insert if the key is absent.
    pub fn replace_without_timeout(&mut self, replacement: T) -> Option<T> {
        let slot = self.entries.get_mut(self.key)?;
        slot.generation = NEXT_PENDING_GENERATION.fetch_add(1, Ordering::Relaxed);
        if let Some(timeout) = slot.timeout.take() {
            timeout.abort();
        }
        Some(std::mem::replace(&mut slot.request, replacement))
    }
}

#[derive(Debug, Clone)]
pub struct MediaGroupItem {
    /// For a Live Photo, the motion file and optional MIME hint. When the
    /// still is missing, file_id equals the motion ID and image paths skip it.
    pub motion: Option<(FileId, Option<String>)>,
    pub message_id: MessageId,
    pub file_id: FileId,
    pub is_document: bool,
}

#[derive(Debug, Clone)]
struct MediaGroupState {
    items: Vec<MediaGroupItem>,
    last_updated: Instant,
}

#[derive(Clone)]
pub struct AppState {
    pub(crate) recaps: Arc<crate::recaps::RecapStore>,
    pub(crate) recap_requests: PendingRequests<crate::handlers::recap::Pending>,
    pub(crate) recap_capsules: crate::handlers::recap::capsule::CapsuleSessions,
    pub(crate) picker_menus: PendingRequests<crate::handlers::picker::SharedMenu>,
    pub(crate) answer_drafts: crate::handlers::answer_draft::DraftRegistry,
    pub(crate) pending_social_catchups: PendingRequests<crate::handlers::social::PendingCatchup>,
    pub(crate) pending_social_votes: PendingRequests<crate::handlers::social::PendingSocialVote>,
    pub db: Database,
    pub bot_user_id: i64,
    pub bot_username_lower: String,
    pub pending_q_requests: PendingRequests<PendingQRequest>,
    pub pending_image_requests: PendingRequests<PendingImageRequest>,
    pub pending_agent_model_requests: PendingRequests<PendingAgentModelRequest>,
    pub pending_vid2_menus: PendingRequests<Vid2MenuCallbacks>,
    pub pending_codex_model_requests: PendingRequests<PendingCodexModelRequest>,
    pub pending_codex_reasoning_requests: PendingRequests<PendingCodexReasoningRequest>,
    pub active_codex_login: Arc<Mutex<Option<ActiveCodexLogin>>>,
    pub codex_auth_flow_lock: Arc<AsyncMutex<()>>,
    media_groups: Arc<Mutex<HashMap<(ChatId, MediaGroupId), MediaGroupState>>>,
    heavy_command_semaphore: Arc<Semaphore>,
    heavy_command_waiters: Arc<AtomicUsize>,
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl AppState {
    pub fn new(db: Database, bot_user_id: i64, bot_username_lower: String) -> Self {
        AppState {
            recaps: Arc::new(crate::recaps::RecapStore::new(
                CONFIG.db.recap_dir.clone().into(),
            )),
            recap_requests: PendingRequests::new(),
            recap_capsules: crate::handlers::recap::capsule::CapsuleSessions::default(),
            db,
            bot_user_id,
            bot_username_lower,
            picker_menus: PendingRequests::new(),
            answer_drafts: Default::default(),
            pending_social_catchups: PendingRequests::new(),
            pending_social_votes: PendingRequests::new(),
            pending_q_requests: PendingRequests::new(),
            pending_image_requests: PendingRequests::new(),
            pending_agent_model_requests: PendingRequests::new(),
            pending_vid2_menus: PendingRequests::new(),
            pending_codex_model_requests: PendingRequests::new(),
            pending_codex_reasoning_requests: PendingRequests::new(),
            active_codex_login: Arc::new(Mutex::new(None)),
            codex_auth_flow_lock: Arc::new(AsyncMutex::new(())),
            media_groups: Arc::new(Mutex::new(HashMap::new())),
            heavy_command_semaphore: Arc::new(Semaphore::new(
                CONFIG.limits.heavy_command_max_concurrency,
            )),
            heavy_command_waiters: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub async fn acquire_heavy_command_permit(&self) -> OwnedSemaphorePermit {
        self.heavy_command_waiters.fetch_add(1, Ordering::Relaxed);
        let _guard = WaiterGuard(&self.heavy_command_waiters);
        self.heavy_command_semaphore
            .clone()
            .acquire_owned()
            .await
            .expect("heavy command semaphore should remain open")
    }

    /// Reuse a permit the caller already holds, or acquire a fresh one. Lets a
    /// handler that throttled its own preparation hand the same permit to the
    /// request processor instead of taking a second slot (which could exhaust
    /// the semaphore and deadlock the heavy-command lane).
    pub async fn reuse_or_acquire_heavy_permit(
        &self,
        existing: Option<OwnedSemaphorePermit>,
    ) -> OwnedSemaphorePermit {
        match existing {
            Some(permit) => permit,
            None => self.acquire_heavy_command_permit().await,
        }
    }

    pub fn heavy_command_active(&self) -> usize {
        CONFIG
            .limits
            .heavy_command_max_concurrency
            .saturating_sub(self.heavy_command_semaphore.available_permits())
    }

    pub fn heavy_command_waiting(&self) -> usize {
        self.heavy_command_waiters.load(Ordering::Relaxed)
    }

    pub fn store_media_group_item(
        &self,
        chat_id: ChatId,
        media_group_id: &MediaGroupId,
        item: MediaGroupItem,
    ) {
        let now = Instant::now();
        let mut groups = self.media_groups.lock();
        if let Some(entry) = groups.get_mut(&(chat_id, media_group_id.clone())) {
            entry.last_updated = now;
            let at = entry
                .items
                .partition_point(|other| other.message_id.0 <= item.message_id.0);
            entry.items.insert(at, item);
            return;
        }
        let max_items = CONFIG.telegram.media_group_max_items;
        if max_items == 0 {
            return;
        }
        while groups.len() >= max_items {
            let Some(oldest_key) = groups
                .iter()
                .min_by_key(|(_, group)| group.last_updated)
                .map(|(group_id, _)| group_id.clone())
            else {
                break;
            };
            groups.remove(&oldest_key);
        }
        groups.insert(
            (chat_id, media_group_id.clone()),
            MediaGroupState {
                items: vec![item],
                last_updated: now,
            },
        );
    }

    pub fn media_group_items(
        &self,
        chat_id: ChatId,
        media_group_id: &MediaGroupId,
    ) -> Vec<MediaGroupItem> {
        self.album_images(chat_id, media_group_id, false)
    }

    pub fn album_images(
        &self,
        chat_id: ChatId,
        media_group_id: &MediaGroupId,
        include_documents: bool,
    ) -> Vec<MediaGroupItem> {
        self.album_items(chat_id, media_group_id, include_documents, false)
    }

    pub fn album_inputs(
        &self,
        chat_id: ChatId,
        media_group_id: &MediaGroupId,
    ) -> Vec<MediaGroupItem> {
        self.album_items(chat_id, media_group_id, false, true)
    }

    fn album_items(
        &self,
        chat_id: ChatId,
        media_group_id: &MediaGroupId,
        include_documents: bool,
        allow_motion: bool,
    ) -> Vec<MediaGroupItem> {
        let mut groups = self.media_groups.lock();
        groups
            .get_mut(&(chat_id, media_group_id.clone()))
            .map(|group| {
                group.last_updated = Instant::now();
                group
                    .items
                    .iter()
                    .filter(|item| include_documents || !item.is_document)
                    .filter(|item| {
                        allow_motion
                            || item
                                .motion
                                .as_ref()
                                .is_none_or(|(id, _)| *id != item.file_id)
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn media_group_count(&self) -> usize {
        self.media_groups.lock().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn test_state(name: &str) -> AppState {
        let db = crate::db::test_support::init_test_db(name).await;
        AppState::new(db, 1, "test_bot".to_string())
    }

    #[tokio::test(start_paused = true)]
    async fn dynamic_deadlines_keep_saved_choices_and_replacements() {
        let pending = PendingRequests::new();
        let (send, mut recv) = tokio::sync::mpsc::unbounded_channel();
        let now = tokio::time::Instant::now();
        let output = send.clone();
        pending.insert_with_deadline(
            "key".into(),
            (now + Duration::from_secs(10), 1),
            |r| r.0,
            move |r| async move {
                output.send(r.1).unwrap();
            },
        );
        tokio::time::advance(Duration::from_secs(9)).await;
        pending.entry("key").get_mut().unwrap().0 = now + Duration::from_secs(19);
        tokio::time::advance(Duration::from_secs(2)).await;
        assert_eq!(pending.count(), 1);
        let output = send.clone();
        pending.insert_with_deadline(
            "key".into(),
            (now + Duration::from_secs(25), 2),
            |r| r.0,
            move |r| async move {
                output.send(r.1).unwrap();
            },
        );
        tokio::time::advance(Duration::from_secs(9)).await;
        assert_eq!(pending.count(), 1);
        assert!(recv.try_recv().is_err());
        assert_eq!(recv.recv().await, Some(2));
        assert_eq!(pending.count(), 0);
        assert!(recv.try_recv().is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn dynamic_deadline_callback_claim_cancels_execution() {
        let pending = PendingRequests::new();
        pending.insert_with_deadline(
            "key".into(),
            tokio::time::Instant::now() + Duration::from_secs(10),
            |r| *r,
            |_| async {
                panic!("callback already claimed request");
            },
        );
        assert!(pending.entry("key").take().is_some());
        tokio::time::advance(Duration::from_secs(20)).await;
        tokio::task::yield_now().await;
        assert_eq!(pending.count(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn callback_and_expiring_timer_claim_execution_exactly_once() {
        let pending = PendingRequests::new();
        let claims = Arc::new(AtomicUsize::new(0));
        let (send, mut receive) = tokio::sync::mpsc::unbounded_channel();
        let timeout_claims = claims.clone();
        let timeout_send = send.clone();
        pending.insert_with_deadline(
            "key".into(),
            tokio::time::Instant::now(),
            |r| *r,
            move |_| async move {
                timeout_claims.fetch_add(1, Ordering::SeqCst);
                timeout_send.send(()).unwrap();
            },
        );
        let callback_claims = claims.clone();
        let callback_pending = pending.clone();
        let callback = tokio::spawn(async move {
            if callback_pending.entry("key").take().is_some() {
                callback_claims.fetch_add(1, Ordering::SeqCst);
                send.send(()).unwrap();
            }
        });
        callback.await.unwrap();
        receive.recv().await.unwrap();
        tokio::task::yield_now().await;
        assert_eq!(claims.load(Ordering::SeqCst), 1);
        assert_eq!(pending.count(), 0);
        assert!(receive.try_recv().is_err());
    }

    #[tokio::test]
    async fn reusing_a_held_permit_does_not_take_a_second_slot() {
        let state = test_state("reuse-permit").await;
        let held = state.acquire_heavy_command_permit().await;
        assert_eq!(state.heavy_command_active(), 1);

        let reused = state.reuse_or_acquire_heavy_permit(Some(held)).await;
        assert_eq!(state.heavy_command_active(), 1, "no second permit taken");

        let fresh = state.reuse_or_acquire_heavy_permit(None).await;
        assert_eq!(state.heavy_command_active(), 2);

        drop(reused);
        drop(fresh);
        assert_eq!(state.heavy_command_active(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn pending_request_times_out_with_its_request_when_nobody_resolves_it() {
        let pending: PendingRequests<u32> = PendingRequests::new();
        let fired = Arc::new(Mutex::new(Vec::new()));
        let sink = fired.clone();
        pending.insert_with_timeout(
            "k".to_string(),
            7,
            Duration::from_secs(30),
            move |request| async move {
                sink.lock().push(request);
            },
        );
        assert_eq!(pending.count(), 1);

        tokio::time::sleep(Duration::from_secs(31)).await;
        tokio::task::yield_now().await;

        assert_eq!(*fired.lock(), vec![7]);
        assert_eq!(pending.count(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn taking_a_pending_request_cancels_its_timeout() {
        let pending: PendingRequests<u32> = PendingRequests::new();
        let fired = Arc::new(AtomicBool::new(false));
        let flag = fired.clone();
        pending.insert_with_timeout(
            "k".to_string(),
            7,
            Duration::from_secs(30),
            move |_| async move {
                flag.store(true, Ordering::SeqCst);
            },
        );

        assert_eq!(pending.entry("k").take(), Some(7));
        assert_eq!(pending.entry("k").take(), None);

        tokio::time::sleep(Duration::from_secs(31)).await;
        tokio::task::yield_now().await;
        assert!(
            !fired.load(Ordering::SeqCst),
            "timeout must not fire after the request was resolved"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn re_inserting_a_key_cancels_the_previous_timeout() {
        let pending: PendingRequests<u32> = PendingRequests::new();
        let fired = Arc::new(Mutex::new(Vec::new()));
        let first = fired.clone();
        pending.insert_with_timeout(
            "k".to_string(),
            1,
            Duration::from_secs(10),
            move |request| async move {
                first.lock().push(request);
            },
        );
        let second = fired.clone();
        pending.insert_with_timeout(
            "k".to_string(),
            2,
            Duration::from_secs(20),
            move |request| async move {
                second.lock().push(request);
            },
        );

        tokio::time::sleep(Duration::from_secs(21)).await;
        tokio::task::yield_now().await;
        assert_eq!(*fired.lock(), vec![2]);
    }

    #[tokio::test]
    async fn entry_guard_reads_mutates_and_takes_in_place() {
        let pending: PendingRequests<String> = PendingRequests::new();
        pending.insert("k".to_string(), "a".to_string());
        {
            let mut entry = pending.entry("k");
            assert_eq!(entry.get().map(String::as_str), Some("a"));
            entry.get_mut().unwrap().push('b');
        }
        assert_eq!(pending.entry("k").take(), Some("ab".to_string()));
        assert!(pending.entry("k").get().is_none());
        assert_eq!(pending.count(), 0);
    }
}
