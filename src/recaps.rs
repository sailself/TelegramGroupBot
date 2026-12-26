//! Approved annual reports and mutable delivery state live outside the chat database.
mod edition;
mod runtime;
#[cfg(test)]
pub(crate) mod tests;

use std::collections::HashMap;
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
    pub(crate) motifs: Vec<Motif>,
    pub(crate) art_sha256: Option<String>,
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
    jobs: parking_lot::Mutex<HashMap<Key, Weak<Mutex<()>>>>,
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
        let runtime = match active.runtime.as_ref() {
            Some(runtime) => runtime.clone(),
            None => {
                let pool = runtime::open(&self.root.join("runtime.sqlite")).await?;
                active.runtime = Some(pool.clone());
                pool
            }
        };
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
        let active = self.active.lock().await;
        let Some(runtime) = active.runtime.as_ref() else {
            return Ok(None);
        };
        if !active.current(report).await? {
            return Ok(None);
        }
        runtime::cached(runtime, report, bot_id).await
    }

    pub(crate) async fn cache(
        &self,
        report: &Report,
        bot_id: u64,
        media: &CachedMedia,
    ) -> Result<()> {
        let active = self.active.lock().await;
        let Some(runtime) = active.runtime.as_ref() else {
            anyhow::bail!("no active recap edition");
        };
        ensure!(active.current(report).await?, "recap is no longer current");
        runtime::cache(runtime, report, bot_id, media).await
    }

    pub(crate) async fn lock(&self, report: &Report) -> OwnedMutexGuard<()> {
        let job = {
            let mut jobs = self.jobs.lock();
            jobs.retain(|_, job| job.strong_count() > 0);
            jobs.get(&report.key)
                .and_then(Weak::upgrade)
                .unwrap_or_else(|| {
                    let job = Arc::new(Mutex::new(()));
                    jobs.insert(report.key, Arc::downgrade(&job));
                    job
                })
        };
        job.lock_owned().await
    }

    pub(crate) async fn withdraw(&self, key: Key) -> Result<()> {
        ensure!(key.valid(), "invalid recap scope");
        let mut active = self.active.lock().await;
        let runtime = match active.runtime.as_ref() {
            Some(runtime) => runtime.clone(),
            None => {
                tokio::fs::create_dir_all(&self.root).await?;
                let pool = runtime::open(&self.root.join("runtime.sqlite")).await?;
                active.runtime = Some(pool.clone());
                pool
            }
        };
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
