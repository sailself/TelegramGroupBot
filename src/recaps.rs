//! Approved annual reports and mutable delivery state live outside the chat database.
pub(crate) mod capsule_crypto;
mod edition;
mod runtime;
#[cfg(test)]
pub(crate) mod tests;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Weak};

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sqlx::SqlitePool;
use tokio::sync::{Mutex, OwnedMutexGuard};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Scope {
    Group,
    UserGroup,
    UserPrivate,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Key {
    pub(crate) scope_kind: Scope,
    pub(crate) chat_id: i64,
    pub(crate) user_id: i64,
}

impl Key {
    fn valid(self) -> bool {
        match self.scope_kind {
            Scope::Group => self.chat_id < 0 && self.user_id == 0,
            Scope::UserGroup => self.chat_id < 0 && self.user_id > 0,
            Scope::UserPrivate => self.chat_id > 0 && self.chat_id == self.user_id,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Report {
    pub(crate) key: Key,
    pub(crate) edition_id: String,
    pub(crate) content: Content,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedMedia {
    pub(crate) file_id: String,
    pub(crate) legend: Vec<Motif>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CachedOst {
    pub(crate) file_id: String,
    pub(crate) is_audio: bool,
    pub(crate) lyrics_text: String,
    pub(crate) notes_text: String,
    pub(crate) model_used: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QuizQuestion {
    pub(crate) chat_id: i64,
    pub(crate) question_index: i64,
    pub(crate) kind: String,
    pub(crate) question: String,
    pub(crate) options: Vec<String>,
    pub(crate) correct_index: u8,
    pub(crate) explanation: String,
    pub(crate) subject_user_id: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CapsuleRecord {
    pub(crate) year: i64,
    pub(crate) user_id: i64,
    pub(crate) mode: String,
    pub(crate) kdf_salt: Option<Vec<u8>>,
    pub(crate) kdf_params: Option<String>,
    pub(crate) nonce: Vec<u8>,
    pub(crate) ciphertext: Vec<u8>,
    pub(crate) sealed_at: String,
    pub(crate) open_after: String,
    pub(crate) failed_unlocks: i64,
    pub(crate) locked_until: Option<String>,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum LockKey {
    Art { key: Key, style: String },
    Ost { chat_id: i64 },
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Content {
    pub(crate) title: String,
    pub(crate) intro: String,
    pub(crate) highlight: Option<Highlight>,
    pub(crate) sections: Vec<Section>,
    pub(crate) closing: String,
    pub(crate) cutoff: String,
    pub(crate) image_prompt: String,
    pub(crate) scene_core: Option<String>,
    pub(crate) song_prompt: Option<String>,
    pub(crate) motifs: Vec<Motif>,
    pub(crate) art_sha256: Option<String>,
    /// Explicit editorial opt-in required before a `user_group` portrait may be
    /// delivered publicly in a group chat. Older editions default to `false`.
    #[serde(default)]
    pub(crate) group_public: bool,
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Section {
    pub(crate) title: String,
    pub(crate) body: String,
    #[serde(default)]
    pub(crate) open: bool,
    /// Header followed by data rows. Older editions are paragraph-only.
    #[serde(default)]
    pub(crate) table: Vec<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Highlight {
    pub(crate) text: String,
    pub(crate) credit: String,
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Motif {
    pub(crate) object: String,
    pub(crate) meaning: String,
}

#[derive(Default)]
struct State {
    edition: Option<edition::Edition>,
    runtime: Option<SqlitePool>,
}

impl State {
    async fn ensure_runtime(&mut self, root: &std::path::Path) -> Result<SqlitePool> {
        match self.runtime.as_ref() {
            Some(runtime) => Ok(runtime.clone()),
            None => {
                tokio::fs::create_dir_all(root).await?;
                let pool = runtime::open(&root.join("runtime.sqlite")).await?;
                self.runtime = Some(pool.clone());
                Ok(pool)
            }
        }
    }

    async fn current(&self, report: &Report) -> Result<bool> {
        let (Some(edition), Some(runtime)) = (&self.edition, &self.runtime) else {
            return Ok(false);
        };
        Ok(edition.id == report.edition_id
            && edition.reports.get(&report.key) == Some(&report.content)
            && !runtime::withdrawn(runtime, report.key, Some(&edition.id)).await?)
    }
}

pub(crate) struct RecapStore {
    root: PathBuf,
    reload: Mutex<()>,
    // Keep the final freshness check and a cache write in the same critical section.
    active: Mutex<State>,
    jobs: parking_lot::Mutex<HashMap<LockKey, Weak<Mutex<()>>>>,
}

impl RecapStore {
    pub(crate) fn new(root: PathBuf) -> Self {
        Self {
            root,
            reload: Mutex::new(()),
            active: Mutex::new(State::default()),
            jobs: parking_lot::Mutex::new(HashMap::new()),
        }
    }

    pub(crate) async fn reload(&self) -> Result<usize> {
        let _reload = self.reload.lock().await;
        let edition = edition::load(&self.root.join("2026")).await?;
        let count = edition.reports.len();
        let mut active = self.active.lock().await;
        let runtime = active.ensure_runtime(&self.root).await?;
        runtime::register(&runtime, &edition).await?;
        active.edition = Some(edition);
        Ok(count)
    }

    pub(crate) async fn lookup(&self, key: Key) -> Result<Option<Report>> {
        let active = self.active.lock().await;
        let (Some(edition), Some(runtime)) = (&active.edition, &active.runtime) else {
            return Ok(None);
        };
        let Some(content) = edition.reports.get(&key) else {
            return Ok(None);
        };
        if runtime::withdrawn(runtime, key, Some(&edition.id)).await? {
            return Ok(None);
        }
        Ok(Some(Report {
            key,
            edition_id: edition.id.clone(),
            content: content.clone(),
        }))
    }

    pub(crate) async fn current(&self, report: &Report) -> Result<bool> {
        self.active.lock().await.current(report).await
    }

    pub(crate) async fn art(&self, report: &Report) -> Result<Option<Vec<u8>>> {
        let Some(hash) = &report.content.art_sha256 else {
            return Ok(None);
        };
        if !self.current(report).await? {
            return Ok(None);
        }
        let folder = self.root.join("2026").join(&report.edition_id);
        let bytes = edition::read_art(&folder, hash).await?;
        Ok(self.current(report).await?.then_some(bytes))
    }

    pub(crate) async fn cached(&self, report: &Report, bot_id: u64) -> Result<Option<CachedMedia>> {
        self.cached_style(report, bot_id, "default").await
    }

    pub(crate) async fn cache(
        &self,
        report: &Report,
        bot_id: u64,
        media: &CachedMedia,
    ) -> Result<()> {
        self.cache_style(report, bot_id, "default", media).await
    }

    pub(crate) async fn cached_style(
        &self,
        report: &Report,
        bot_id: u64,
        style: &str,
    ) -> Result<Option<CachedMedia>> {
        let active = self.active.lock().await;
        let Some(runtime) = active.runtime.as_ref() else {
            return Ok(None);
        };
        if !active.current(report).await? {
            return Ok(None);
        }
        runtime::cached_style(runtime, report, bot_id, style).await
    }

    pub(crate) async fn cache_style(
        &self,
        report: &Report,
        bot_id: u64,
        style: &str,
        media: &CachedMedia,
    ) -> Result<()> {
        let active = self.active.lock().await;
        let Some(runtime) = active.runtime.as_ref() else {
            anyhow::bail!("no active recap edition");
        };
        ensure!(active.current(report).await?, "recap is no longer current");
        runtime::cache_style(runtime, report, bot_id, style, media).await
    }

    pub(crate) async fn cached_styles(
        &self,
        report: &Report,
        bot_id: u64,
    ) -> Result<HashSet<String>> {
        let active = self.active.lock().await;
        let Some(runtime) = active.runtime.as_ref() else {
            return Ok(HashSet::new());
        };
        if !active.current(report).await? {
            return Ok(HashSet::new());
        }
        runtime::cached_styles(runtime, report, bot_id).await
    }

    pub(crate) async fn cached_ost(
        &self,
        report: &Report,
        bot_id: u64,
    ) -> Result<Option<CachedOst>> {
        let active = self.active.lock().await;
        let Some(runtime) = active.runtime.as_ref() else {
            return Ok(None);
        };
        if report.key.scope_kind != Scope::Group || !active.current(report).await? {
            return Ok(None);
        }
        runtime::cached_ost(runtime, report, bot_id).await
    }

    pub(crate) async fn cache_ost(
        &self,
        report: &Report,
        bot_id: u64,
        ost: &CachedOst,
    ) -> Result<()> {
        ensure!(
            report.key.scope_kind == Scope::Group,
            "OST cache is only valid for groups"
        );
        let active = self.active.lock().await;
        let Some(runtime) = active.runtime.as_ref() else {
            anyhow::bail!("no active recap edition");
        };
        ensure!(active.current(report).await?, "recap is no longer current");
        runtime::cache_ost(runtime, report, bot_id, ost).await
    }

    pub(crate) async fn quiz_questions(&self, chat_id: i64) -> Result<Vec<QuizQuestion>> {
        Ok(self
            .quiz_questions_with_edition(chat_id)
            .await?
            .map(|(_, qs)| qs)
            .unwrap_or_default())
    }

    pub(crate) async fn quiz_questions_with_edition(
        &self,
        chat_id: i64,
    ) -> Result<Option<(String, Vec<QuizQuestion>)>> {
        if chat_id >= 0 {
            return Ok(None);
        }
        let active = self.active.lock().await;
        let (Some(edition), Some(runtime)) = (&active.edition, &active.runtime) else {
            return Ok(None);
        };
        let group_key = Key {
            scope_kind: Scope::Group,
            chat_id,
            user_id: 0,
        };
        if runtime::withdrawn(runtime, group_key, Some(&edition.id)).await? {
            return Ok(None);
        }
        let Some(questions) = edition.quiz_questions.get(&chat_id) else {
            return Ok(Some((edition.id.clone(), Vec::new())));
        };
        let withdrawn_users = runtime::withdrawn_users_for_chat(runtime, chat_id).await?;
        let eligible = questions
            .iter()
            .filter(|q| {
                q.subject_user_id
                    .is_none_or(|uid| !withdrawn_users.contains(&uid))
            })
            .cloned()
            .collect();
        Ok(Some((edition.id.clone(), eligible)))
    }

    pub(crate) async fn quiz_question_allowed(
        &self,
        chat_id: i64,
        edition_id: &str,
        subject_user_id: Option<i64>,
    ) -> Result<bool> {
        if chat_id >= 0 {
            return Ok(false);
        }
        let active = self.active.lock().await;
        let (Some(edition), Some(runtime)) = (&active.edition, &active.runtime) else {
            return Ok(false);
        };
        if edition.id != edition_id {
            return Ok(false);
        }
        let group_key = Key {
            scope_kind: Scope::Group,
            chat_id,
            user_id: 0,
        };
        if runtime::withdrawn(runtime, group_key, Some(&edition.id)).await? {
            return Ok(false);
        }
        if let Some(uid) = subject_user_id {
            if runtime::user_withdrawn(runtime, chat_id, uid).await? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) async fn get_capsule(
        &self,
        year: i64,
        user_id: i64,
    ) -> Result<Option<CapsuleRecord>> {
        ensure!(user_id > 0, "invalid capsule user ID");
        let mut active = self.active.lock().await;
        let runtime = active.ensure_runtime(&self.root).await?;
        runtime::get_capsule(&runtime, year, user_id).await
    }

    pub(crate) async fn save_capsule_if_expected(
        &self,
        record: &CapsuleRecord,
        expected: Option<(&str, &[u8])>,
    ) -> Result<bool> {
        ensure!(record.user_id > 0, "invalid capsule user ID");
        let mut active = self.active.lock().await;
        let runtime = active.ensure_runtime(&self.root).await?;
        runtime::save_capsule_if_expected(&runtime, record, expected).await
    }

    pub(crate) async fn delete_capsule_if_matches(
        &self,
        year: i64,
        user_id: i64,
        expected_sealed_at: &str,
        expected_nonce: &[u8],
    ) -> Result<bool> {
        ensure!(user_id > 0, "invalid capsule user ID");
        let mut active = self.active.lock().await;
        let runtime = active.ensure_runtime(&self.root).await?;
        runtime::delete_capsule_if_matches(
            &runtime,
            year,
            user_id,
            expected_sealed_at,
            expected_nonce,
        )
        .await
    }

    pub(crate) async fn record_capsule_unlock_failure(
        &self,
        year: i64,
        user_id: i64,
        failed_unlocks: i64,
        locked_until: Option<&str>,
        expected_sealed_at: &str,
        expected_nonce: &[u8],
    ) -> Result<()> {
        ensure!(user_id > 0, "invalid capsule user ID");
        let mut active = self.active.lock().await;
        let runtime = active.ensure_runtime(&self.root).await?;
        runtime::record_capsule_unlock_failure(
            &runtime,
            year,
            user_id,
            failed_unlocks,
            locked_until,
            expected_sealed_at,
            expected_nonce,
        )
        .await
    }

    pub(crate) async fn clear_capsule_unlock_failures(
        &self,
        year: i64,
        user_id: i64,
        expected_sealed_at: &str,
        expected_nonce: &[u8],
    ) -> Result<()> {
        ensure!(user_id > 0, "invalid capsule user ID");
        let mut active = self.active.lock().await;
        let runtime = active.ensure_runtime(&self.root).await?;
        runtime::clear_capsule_unlock_failures(
            &runtime,
            year,
            user_id,
            expected_sealed_at,
            expected_nonce,
        )
        .await
    }

    async fn lock_key(&self, lock_key: LockKey) -> OwnedMutexGuard<()> {
        let job = {
            let mut jobs = self.jobs.lock();
            jobs.retain(|_, job| job.strong_count() > 0);
            jobs.get(&lock_key)
                .and_then(Weak::upgrade)
                .unwrap_or_else(|| {
                    let job = Arc::new(Mutex::new(()));
                    jobs.insert(lock_key, Arc::downgrade(&job));
                    job
                })
        };
        job.lock_owned().await
    }

    pub(crate) async fn lock(&self, report: &Report) -> OwnedMutexGuard<()> {
        self.lock_art(report.key, "default").await
    }

    pub(crate) async fn lock_art(&self, key: Key, style: &str) -> OwnedMutexGuard<()> {
        self.lock_key(LockKey::Art {
            key,
            style: style.to_owned(),
        })
        .await
    }

    pub(crate) async fn lock_ost(&self, chat_id: i64) -> OwnedMutexGuard<()> {
        self.lock_key(LockKey::Ost { chat_id }).await
    }

    pub(crate) async fn withdraw(&self, key: Key) -> Result<()> {
        ensure!(key.valid(), "invalid recap scope");
        let mut active = self.active.lock().await;
        let runtime = active.ensure_runtime(&self.root).await?;
        let edition_id = active.edition.as_ref().map(|e| e.id.as_str());
        runtime::withdraw(&runtime, key, edition_id).await
    }

    pub(crate) async fn resume_group(&self, chat_id: i64, edition_id: &str) -> Result<bool> {
        ensure!(chat_id < 0, "invalid group ID");
        let active = self.active.lock().await;
        let (Some(edition), Some(runtime)) = (&active.edition, &active.runtime) else {
            anyhow::bail!("no active recap edition");
        };
        ensure!(
            edition.id == edition_id,
            "active edition does not match requested edition"
        );
        ensure!(
            edition.reports.keys().any(|k| k.chat_id == chat_id),
            "group is not present in the active edition"
        );
        runtime::resume_group(runtime, chat_id, edition_id).await
    }
}
