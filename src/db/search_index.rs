//! Staged full-text search retrieval and the background FTS rebuild.

use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;

use crate::db::database::Database;
use crate::db::models::ChatSearchHit;
use crate::db::schema::set_search_schema_version;
use crate::db::search::{
    build_and_match_expression, clean_text_for_display, normalize_message_document,
    normalize_search_query, SearchMatchStage, SearchProvenance, CURRENT_SEARCH_SCHEMA_VERSION,
    SEARCH_INDEX_REBUILDING_ERROR,
};
use crate::utils::telegram::build_message_link;
use anyhow::{anyhow, Result};
use sqlx::{FromRow, SqlitePool};
use tracing::{info, warn};

const SEARCH_LIMIT_MAX: i64 = 20;
const SEARCH_OFFSET_MAX: i64 = 250;
pub(super) const WINDOW_LIMIT_MAX: i64 = 5;
const SNIPPET_LIMIT: usize = 140;
const SEARCH_REBUILD_BATCH_SIZE: i64 = 5_000;
const SEARCH_REBUILD_TX_CHUNK_SIZE: usize = 500;

#[derive(Debug, Clone, FromRow)]
struct SearchRow {
    message_id: i64,
    chat_id: i64,
    user_id: Option<i64>,
    username: Option<String>,
    text: Option<String>,
    date: chrono::DateTime<chrono::Utc>,
    asks_ai: bool,
    ai_command: Option<String>,
    is_synthetic_record: bool,
    score: f64,
}

struct PendingHit {
    row: SearchRow,
    text: String,
    match_stage: SearchMatchStage,
}

#[derive(Debug, Clone, FromRow)]
struct RebuildRow {
    id: i64,
    chat_id: i64,
    text: Option<String>,
    asks_ai: bool,
    ai_command: Option<String>,
    is_command: bool,
    is_synthetic_record: bool,
}

fn snippet_matcher(terms: &[String]) -> Option<regex::Regex> {
    let pattern = terms
        .iter()
        .filter(|term| !term.is_empty())
        .map(|term| regex::escape(term))
        .collect::<Vec<_>>()
        .join("|");
    if pattern.is_empty() {
        return None;
    }
    regex::RegexBuilder::new(&pattern)
        .case_insensitive(true)
        .build()
        .ok()
}

fn build_snippet(text: &str, matcher: Option<&regex::Regex>) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return String::new();
    }

    if normalized.chars().count() <= SNIPPET_LIMIT {
        return normalized;
    }

    let start = matcher
        .and_then(|matcher| matcher.find(&normalized))
        .map_or(0, |found| found.start());
    let prefix_char_count = normalized[..start.min(normalized.len())].chars().count();
    let snippet_start = prefix_char_count.saturating_sub(SNIPPET_LIMIT / 3);
    let snippet_body: String = normalized
        .chars()
        .skip(snippet_start)
        .take(SNIPPET_LIMIT)
        .collect();
    let mut snippet = snippet_body.trim().to_string();

    if snippet_start > 0 {
        snippet.insert_str(0, "...");
    }
    if snippet_start + snippet_body.chars().count() < normalized.chars().count() {
        snippet.push_str("...");
    }

    snippet
}

impl Database {
    pub fn is_search_ready(&self) -> bool {
        self.search_ready.load(Ordering::Relaxed)
    }

    pub async fn search_chat_messages(
        &self,
        chat_id: i64,
        query: &str,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<ChatSearchHit>> {
        if !self.is_search_ready() {
            return Err(anyhow!(SEARCH_INDEX_REBUILDING_ERROR));
        }

        let query_spec = normalize_search_query(query);
        self.search_normalized(chat_id, query_spec, limit, offset)
            .await
    }

    /// Similar-message search needs a short, selective set of terms from a
    /// potentially long message. Keep tokenization off Tokio and reuse it.
    pub(crate) async fn similar_chat_messages(
        &self,
        chat_id: i64,
        text: String,
        limit: i64,
    ) -> Result<Vec<ChatSearchHit>> {
        if !self.is_search_ready() {
            return Err(anyhow!(SEARCH_INDEX_REBUILDING_ERROR));
        }
        let query = tokio::task::spawn_blocking(move || similarity_terms(&text)).await?;
        if query.semantic_tokens.is_empty() && query.tag_tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.search_normalized(chat_id, query, limit, 0).await
    }

    async fn search_normalized(
        &self,
        chat_id: i64,
        query_spec: crate::db::search::SearchQuery,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<ChatSearchHit>> {
        if query_spec.semantic_tokens.is_empty() && query_spec.tag_tokens.is_empty() {
            return Err(anyhow!("query must contain searchable text"));
        }

        let limit = limit.clamp(1, SEARCH_LIMIT_MAX);
        let offset = offset.clamp(0, SEARCH_OFFSET_MAX) as usize;
        let needed = offset + limit as usize;
        let stage_limit = (limit * 2).max(needed as i64);
        let mut merged = HashMap::new();

        if let Some(stage_query) = build_phrase_stage_query(&query_spec) {
            for hit in self
                .fetch_stage_hits(chat_id, stage_limit, &stage_query, SearchMatchStage::Phrase)
                .await?
            {
                insert_stage_hit(&mut merged, hit);
            }
        }

        if merged.len() < needed {
            if let Some(stage_query) = build_and_match_expression(&query_spec) {
                for hit in self
                    .fetch_stage_hits(chat_id, stage_limit, &stage_query, SearchMatchStage::And)
                    .await?
                {
                    insert_stage_hit(&mut merged, hit);
                }
            }
        }

        if merged.len() < needed {
            if let Some(stage_query) = build_or_prefix_stage_query(&query_spec) {
                for hit in self
                    .fetch_stage_hits(
                        chat_id,
                        stage_limit,
                        &stage_query,
                        SearchMatchStage::OrPrefix,
                    )
                    .await?
                {
                    insert_stage_hit(&mut merged, hit);
                }
            }
        }

        let mut pending = merged.into_values().collect::<Vec<_>>();
        pending.sort_by(|left, right| {
            left.match_stage
                .cmp(&right.match_stage)
                .then_with(|| {
                    left.row
                        .score
                        .partial_cmp(&right.row.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| right.row.date.cmp(&left.row.date))
                .then_with(|| right.row.message_id.cmp(&left.row.message_id))
        });

        let matcher = snippet_matcher(&query_spec.semantic_tokens);
        Ok(pending
            .into_iter()
            .skip(offset)
            .take(limit as usize)
            .map(|hit| {
                let snippet_source = clean_text_for_display(&hit.text, hit.row.is_synthetic_record);
                let snippet = build_snippet(&snippet_source, matcher.as_ref());
                let link = build_message_link(hit.row.chat_id, hit.row.message_id);
                ChatSearchHit {
                    message_id: hit.row.message_id,
                    chat_id: hit.row.chat_id,
                    user_id: hit.row.user_id,
                    username: hit.row.username,
                    text: hit.text,
                    date: hit.row.date,
                    snippet,
                    link,
                    score: hit.row.score,
                    asks_ai: hit.row.asks_ai,
                    ai_command: hit.row.ai_command,
                    is_synthetic_record: hit.row.is_synthetic_record,
                    match_stage: hit.match_stage,
                }
            })
            .collect())
    }

    async fn fetch_stage_hits(
        &self,
        chat_id: i64,
        limit: i64,
        stage_query: &str,
        match_stage: SearchMatchStage,
    ) -> Result<Vec<PendingHit>> {
        let rows = sqlx::query_as::<_, SearchRow>(
            "SELECT \
                 m.message_id, \
                 m.chat_id, \
                 m.user_id, \
                 m.username, \
                 m.text, \
                 m.date, \
                 m.asks_ai, \
                 m.ai_command, \
                 m.is_synthetic_record, \
                 bm25(messages_fts, 1.0, 0.2) AS score \
             FROM messages_fts \
             JOIN messages m ON m.id = messages_fts.rowid \
             WHERE m.chat_id = ? AND messages_fts MATCH ? \
             ORDER BY score ASC, m.date DESC, m.message_id DESC \
             LIMIT ?",
        )
        .bind(chat_id)
        .bind(crate::db::search::scope_match_expression(
            chat_id,
            stage_query,
        ))
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .filter_map(|mut row| {
                let text = row.text.take().unwrap_or_default();
                if text.trim().is_empty() {
                    return None;
                }
                Some(PendingHit {
                    row,
                    text,
                    match_stage,
                })
            })
            .collect())
    }
}

fn insert_stage_hit(merged: &mut HashMap<i64, PendingHit>, hit: PendingHit) {
    use std::collections::hash_map::Entry;
    match merged.entry(hit.row.message_id) {
        Entry::Vacant(slot) => {
            slot.insert(hit);
        }
        Entry::Occupied(mut slot) => {
            let existing = slot.get();
            let should_replace = hit.match_stage < existing.match_stage
                || (hit.match_stage == existing.match_stage && hit.row.score < existing.row.score)
                || (hit.match_stage == existing.match_stage
                    && (hit.row.score - existing.row.score).abs() < f64::EPSILON
                    && hit.row.date > existing.row.date);
            if should_replace {
                slot.insert(hit);
            }
        }
    }
}

fn similarity_terms(text: &str) -> crate::db::search::SearchQuery {
    let mut spec = normalize_search_query(text);
    spec.phrase_text = None;
    spec.phrase_eligible = false;
    let mut seen = std::collections::HashSet::new();
    spec.semantic_tokens.retain(|term| {
        term.chars().count() > 1
            && !matches!(
                term.as_str(),
                "the"
                    | "and"
                    | "to"
                    | "it"
                    | "for"
                    | "is"
                    | "in"
                    | "of"
                    | "that"
                    | "this"
                    | "with"
                    | "as"
                    | "on"
                    | "at"
                    | "be"
                    | "are"
                    | "was"
                    | "or"
                    | "an"
                    | "from"
                    | "you"
                    | "we"
                    | "my"
                    | "have"
                    | "has"
                    | "do"
                    | "not"
                    | "一个"
                    | "这个"
                    | "那个"
                    | "就是"
                    | "我们"
                    | "他们"
                    | "可以"
                    | "什么"
                    | "没有"
                    | "还是"
                    | "但是"
            )
            && seen.insert(term.clone())
    });
    spec.semantic_tokens.truncate(8);
    // Domain tags still make URL-only messages useful. Avoid a chat-wide
    // "has URL" match when the anchor has a more specific domain.
    spec.tag_tokens.retain(|tag| tag != "has_url");
    spec.tag_tokens.truncate(4);
    spec
}

#[cfg(test)]
mod similar_tests {
    use super::*;
    #[test]
    fn similarity_keeps_specific_terms_and_url_tags() {
        let spec = similarity_terms("is this the oak calibration of the oak");
        assert_eq!(spec.semantic_tokens, ["oak", "calibration"]);
        let spec = similarity_terms("https://example.com/article");
        assert!(!spec.tag_tokens.is_empty());
        assert!(!spec.tag_tokens.iter().any(|tag| tag == "has_url"));
    }
}

fn build_phrase_stage_query(query_spec: &crate::db::search::SearchQuery) -> Option<String> {
    if !query_spec.phrase_eligible {
        return None;
    }
    query_spec
        .phrase_text
        .as_ref()
        .map(|phrase| phrase.trim())
        .filter(|phrase| !phrase.is_empty())
        .map(|phrase| format!("search_text : \"{}\"", phrase.replace('"', "\"\"")))
}

fn build_or_prefix_stage_query(query_spec: &crate::db::search::SearchQuery) -> Option<String> {
    let mut terms = query_spec
        .semantic_tokens
        .iter()
        .map(|token| {
            if token.chars().count() >= 2 {
                format!("search_text : {token}*")
            } else {
                format!("search_text : {token}")
            }
        })
        .collect::<Vec<_>>();
    terms.extend(
        query_spec
            .tag_tokens
            .iter()
            .map(|token| format!("search_tags : {token}")),
    );
    if terms.is_empty() {
        return None;
    }
    Some(terms.join(" OR "))
}

#[cfg(test)]
fn sanitize_chat_search_query(query: &str) -> Option<String> {
    let query_spec = normalize_search_query(query);
    build_or_prefix_stage_query(&query_spec)
}

pub(super) fn spawn_search_rebuild(pool: SqlitePool, search_ready: Arc<AtomicBool>) {
    tokio::spawn(async move {
        if let Err(err) = rebuild_search_index(pool.clone(), search_ready.clone()).await {
            warn!("Search index rebuild failed: {err}");
            search_ready.store(false, Ordering::Relaxed);
        }
    });
}

fn retryable_search_error(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<sqlx::Error>()
        .and_then(|error| match error {
            sqlx::Error::Database(error) => error.code(),
            _ => None,
        })
        .and_then(|code| code.parse::<i32>().ok())
        .is_some_and(|code| matches!(code & 0xff, 5 | 6))
}

async fn rebuild_search_index(pool: SqlitePool, search_ready: Arc<AtomicBool>) -> Result<()> {
    search_ready.store(false, Ordering::Relaxed);
    let mut cursor = 0;
    let mut delay = Duration::from_millis(500);
    loop {
        match rebuild_search_batch(&pool, cursor, SEARCH_REBUILD_BATCH_SIZE).await {
            Ok(Some(last_id)) => {
                cursor = last_id;
                delay = Duration::from_millis(500);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Ok(None) => {
                // Include finalization in the retry boundary too.
                let finish = async {
                    if has_pending_search_rows(&pool).await? {
                        return Ok(false);
                    }
                    sqlx::query(
                        "INSERT INTO messages_fts(messages_fts, rank) VALUES('integrity-check', 1)",
                    )
                    .persistent(false)
                    .execute(&pool)
                    .await?;
                    set_search_schema_version(&pool, CURRENT_SEARCH_SCHEMA_VERSION).await?;
                    Ok::<_, anyhow::Error>(true)
                }
                .await;
                match finish {
                    Ok(true) => {
                        search_ready.store(true, Ordering::Relaxed);
                        info!("Search index rebuild completed");
                        return Ok(());
                    }
                    Ok(false) => {
                        cursor = 0;
                        continue;
                    }
                    Err(error) if retryable_search_error(&error) && !pool.is_closed() => {
                        warn!("Search rebuild finalization busy; retrying: {error}");
                    }
                    Err(error) => return Err(error),
                }
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(Duration::from_secs(30));
            }
            Err(error) if retryable_search_error(&error) && !pool.is_closed() => {
                warn!(
                    cursor,
                    ?delay,
                    "Search rebuild busy; retrying batch: {error}"
                );
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(Duration::from_secs(30));
            }
            Err(error) => return Err(error),
        }
    }
}

async fn rebuild_search_batch(
    pool: &SqlitePool,
    cursor: i64,
    batch_size: i64,
) -> Result<Option<i64>> {
    let rows = sqlx::query_as::<_, RebuildRow>(
        "SELECT id, chat_id, text, asks_ai, ai_command, is_command, is_synthetic_record FROM messages \
         WHERE id > ? AND search_version != ? ORDER BY id ASC LIMIT ?",
    )
    .bind(cursor)
    .bind(CURRENT_SEARCH_SCHEMA_VERSION)
    .bind(batch_size)
    .fetch_all(pool)
    .await?;
    let Some(last_id) = rows.last().map(|row| row.id) else {
        return Ok(None);
    };
    // Offload CPU normalization to a blocking worker thread outside any write transaction.
    let documents = tokio::task::spawn_blocking(move || {
        rows.into_iter()
            .map(|row| {
                let explicit = SearchProvenance {
                    asks_ai: row.asks_ai,
                    ai_command: row.ai_command,
                    is_command: row.is_command,
                    is_synthetic_record: row.is_synthetic_record,
                };
                (
                    row.id,
                    normalize_message_document(row.chat_id, row.text.as_deref(), None, &explicit),
                )
            })
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|err| anyhow!("search normalization task panicked: {err}"))?;
    write_search_documents(pool, &documents).await?;
    Ok(Some(last_id))
}

async fn write_search_documents(
    pool: &SqlitePool,
    documents: &[(i64, crate::db::search::SearchDocument)],
) -> Result<()> {
    for chunk in documents.chunks(SEARCH_REBUILD_TX_CHUNK_SIZE) {
        let mut tx = pool.begin().await?;
        for (id, document) in chunk {
            sqlx::query(
                "UPDATE messages SET search_text = ?, search_tags = ?, search_version = ?, \
                asks_ai = ?, ai_command = ?, is_command = ?, is_synthetic_record = ? \
                WHERE id = ? AND search_version != ?",
            )
            .persistent(false)
            .bind(document.search_text.as_deref())
            .bind(document.search_tags.as_deref())
            .bind(CURRENT_SEARCH_SCHEMA_VERSION)
            .bind(document.provenance.asks_ai)
            .bind(document.provenance.ai_command.as_deref())
            .bind(document.provenance.is_command)
            .bind(document.provenance.is_synthetic_record)
            .bind(id)
            .bind(CURRENT_SEARCH_SCHEMA_VERSION)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
    }
    Ok(())
}

pub(super) async fn has_pending_search_rows(pool: &SqlitePool) -> Result<bool> {
    let pending: i64 = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM messages WHERE search_version != ? LIMIT 1)",
    )
    .bind(CURRENT_SEARCH_SCHEMA_VERSION)
    .fetch_one(pool)
    .await?;
    Ok(pending != 0)
}

#[cfg(test)]
async fn count_pending_search_rows(pool: &SqlitePool) -> Result<i64> {
    sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM messages WHERE search_version != ?")
        .bind(CURRENT_SEARCH_SCHEMA_VERSION)
        .fetch_one(pool)
        .await
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::schema::reset_search_versions;
    use crate::db::test_support::{
        init_test_db, insert_legacy_message, queue_ai_request, queue_message, sqlite_url_for_path,
        test_db_path, wait_for_search_ready,
    };
    use sqlx::sqlite::SqlitePoolOptions;
    use std::sync::atomic::Ordering;

    #[test]
    fn sanitize_chat_search_query_removes_unsafe_operators() {
        assert_eq!(
            sanitize_chat_search_query("hello; DROP TABLE messages --"),
            Some(
                "search_text : hello* OR search_text : drop* OR search_text : table* OR search_text : messages*"
                    .to_string()
            )
        );
    }

    #[tokio::test]
    async fn search_chat_messages_stays_within_the_requested_chat() {
        let db = init_test_db("chat-scope").await;
        queue_message(&db, 1, -1001374348669, "alice", "Bitcoin treasury update").await;
        queue_message(&db, 2, -1001374348669, "bob", "Bitcoin treasury memo").await;
        queue_message(&db, 3, -1002631835259, "mallory", "Bitcoin treasury leak").await;

        let hits = db
            .search_chat_messages(-1001374348669, "bitcoin treasury", 10, 0)
            .await
            .expect("search should succeed");

        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|hit| hit.chat_id == -1001374348669));
        assert!(hits.iter().all(|hit| hit
            .link
            .as_deref()
            .unwrap_or_default()
            .starts_with("https://t.me/c/1374348669/")));
    }

    #[tokio::test]
    async fn staged_retrieval_orders_phrase_then_and_then_or_prefix() {
        let db = init_test_db("stage-order").await;
        queue_message(&db, 1, -1001374348669, "alice", "alpha beta exact phrase").await;
        queue_message(&db, 2, -1001374348669, "bob", "alpha noise beta context").await;
        queue_message(&db, 3, -1001374348669, "carol", "alpha only fallback").await;

        let hits = db
            .search_chat_messages(-1001374348669, "alpha beta", 10, 0)
            .await
            .expect("search should succeed");

        assert!(hits.len() >= 3);
        assert_eq!(hits[0].message_id, 1);
        assert_eq!(hits[0].match_stage, SearchMatchStage::Phrase);
        assert_eq!(hits[1].message_id, 2);
        assert_eq!(hits[1].match_stage, SearchMatchStage::And);
        assert_eq!(hits[2].message_id, 3);
        assert_eq!(hits[2].match_stage, SearchMatchStage::OrPrefix);
    }

    #[tokio::test]
    async fn staged_retrieval_applies_offset_after_merge() {
        let db = init_test_db("stage-offset").await;
        queue_message(&db, 1, -1001374348669, "alice", "alpha beta exact phrase").await;
        queue_message(&db, 2, -1001374348669, "bob", "alpha noise beta context").await;
        queue_message(&db, 3, -1001374348669, "carol", "alpha only fallback").await;

        let hits = db
            .search_chat_messages(-1001374348669, "alpha beta", 2, 1)
            .await
            .expect("search should succeed");

        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].message_id, 2);
        assert_eq!(hits[0].match_stage, SearchMatchStage::And);
        assert_eq!(hits[1].message_id, 3);
        assert_eq!(hits[1].match_stage, SearchMatchStage::OrPrefix);
    }

    #[tokio::test]
    async fn link_tag_queries_and_ai_provenance_are_searchable() {
        let db = init_test_db("tag-search").await;
        queue_message(
            &db,
            1,
            -1001374348669,
            "alice",
            "Shared this link https://x.com/example/status/123",
        )
        .await;
        queue_ai_request(
            &db,
            2,
            -1001374348669,
            "alice",
            "Ask about chat AI bot: Context from replied message: \"old\"\n\nQuestion: stocks",
            "Context from replied message: \"old\"\n\nQuestion: stocks",
            "qc",
        )
        .await;

        let twitter_hits = db
            .search_chat_messages(-1001374348669, "twitter links", 10, 0)
            .await
            .expect("tag search should succeed");
        assert!(twitter_hits.iter().any(|hit| hit.message_id == 1));

        let qc_hits = db
            .search_chat_messages(-1001374348669, "/qc", 10, 0)
            .await
            .expect("ai tag search should succeed");
        let hit = qc_hits
            .iter()
            .find(|hit| hit.message_id == 2)
            .expect("qc-tagged hit should exist");
        assert!(hit.asks_ai);
        assert_eq!(hit.ai_command.as_deref(), Some("qc"));
        assert!(!hit.snippet.to_lowercase().contains("ask about chat"));
    }

    #[tokio::test]
    async fn search_returns_rebuilding_error_when_index_is_not_ready() {
        let db = init_test_db("rebuilding-error").await;
        reset_search_versions(db.pool())
            .await
            .expect("search versions should reset");
        db.search_ready.store(false, Ordering::Relaxed);

        let err = db
            .search_chat_messages(-1001374348669, "alpha", 10, 0)
            .await
            .expect_err("search should fail while rebuilding");

        assert!(err.to_string().contains(SEARCH_INDEX_REBUILDING_ERROR));
    }

    #[tokio::test]
    async fn init_backfills_fts_for_existing_rows() {
        let path = test_db_path("fts-backfill");
        let url = sqlite_url_for_path(&path);
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect(&url)
            .await
            .expect("raw pool should initialize");

        sqlx::query(
            "CREATE TABLE messages (\
                id INTEGER PRIMARY KEY AUTOINCREMENT,\
                message_id INTEGER NOT NULL,\
                chat_id INTEGER NOT NULL,\
                user_id INTEGER,\
                username TEXT,\
                text TEXT,\
                language TEXT,\
                date TEXT NOT NULL,\
                reply_to_message_id INTEGER,\
                UNIQUE(chat_id, message_id)\
            );",
        )
        .execute(&pool)
        .await
        .expect("messages table should exist");
        insert_legacy_message(
            &pool,
            77,
            -1001374348669,
            "alice",
            "Retroactive FTS backfill works",
        )
        .await;
        pool.close().await;

        let db = Database::init(&url)
            .await
            .expect("database should initialize");
        wait_for_search_ready(&db).await;
        let hits = db
            .search_chat_messages(-1001374348669, "retroactive backfill", 10, 0)
            .await
            .expect("search should succeed");

        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].message_id, 77);
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;
    #[test]
    fn snippets_match_original_unicode_boundaries() {
        for prefix in ["K", "İ", "好😀"] {
            let text = format!("{}{}needle{}", "好".repeat(70), prefix, "好".repeat(150));
            let matcher = snippet_matcher(&["NEEDLE".to_string()]);
            let result = build_snippet(&text, matcher.as_ref());
            assert!(result.contains("needle"));
        }
    }
    #[tokio::test]
    async fn pagination_reaches_third_page_with_overlapping_stages() {
        use crate::db::test_support::{init_test_db, queue_message};
        let db = init_test_db("pagination-v2").await;
        for id in 1..=60 {
            queue_message(&db, id, -1001374348669, "alice", "alpha beta same text").await;
        }
        let hits = db
            .search_chat_messages(-1001374348669, "alpha beta", 20, 40)
            .await
            .unwrap();
        assert_eq!(hits.len(), 20);
        let first = db
            .search_chat_messages(-1001374348669, "alpha beta", 20, 0)
            .await
            .unwrap();
        assert!(!hits
            .iter()
            .any(|hit| first.iter().any(|other| other.message_id == hit.message_id)));
        db.shutdown().await;
    }
}

#[cfg(test)]
mod migration_regressions {
    use super::*;
    use crate::db::test_support::{init_test_db, queue_message, wait_for_search_ready};
    #[tokio::test]
    async fn interrupted_backfill_survives_writes_edits_and_deletes_without_stale_terms() {
        let db = init_test_db("external-writer-interleave").await;
        for id in 1..=4 {
            queue_message(&db, id, -123, "alice", "obsolete alpha").await;
        }
        crate::db::schema::reset_search_versions(db.pool())
            .await
            .unwrap();
        let cursor = rebuild_search_batch(db.pool(), 0, 1)
            .await
            .unwrap()
            .unwrap();
        queue_message(&db, 1, -123, "alice", "updated beta").await;
        queue_message(&db, 5, -123, "alice", "inserted gamma").await;
        // Delete one already indexed row and one not yet indexed row.
        sqlx::query("DELETE FROM messages WHERE message_id IN (2,5)")
            .execute(db.pool())
            .await
            .unwrap();
        assert!(rebuild_search_batch(db.pool(), cursor, 1)
            .await
            .unwrap()
            .is_some());
        rebuild_search_index(db.pool().clone(), db.search_ready.clone())
            .await
            .unwrap();
        sqlx::query("INSERT INTO messages_fts(messages_fts, rank) VALUES('integrity-check', 1)")
            .execute(db.pool())
            .await
            .unwrap();
        let obsolete = db
            .search_chat_messages(-123, "obsolete", 10, 0)
            .await
            .unwrap();
        assert_eq!(
            obsolete
                .iter()
                .map(|hit| hit.message_id)
                .collect::<std::collections::BTreeSet<_>>(),
            [3, 4].into_iter().collect()
        );
        assert_eq!(
            db.search_chat_messages(-123, "beta", 10, 0).await.unwrap()[0].message_id,
            1
        );
        assert!(db
            .search_chat_messages(-123, "gamma", 10, 0)
            .await
            .unwrap()
            .is_empty());
        assert!(db
            .search_chat_messages(123, "beta", 10, 0)
            .await
            .unwrap()
            .is_empty());
        db.shutdown().await;
    }

    #[tokio::test]
    async fn normalization_upgrade_resumes_without_resetting_completed_rows() {
        let db = init_test_db("normalization-resume").await;
        for id in 1..=3 {
            queue_message(&db, id, -100123, "alice", "原始中文消息计算机科学").await;
        }
        sqlx::query("UPDATE messages SET search_version = 1")
            .execute(db.pool())
            .await
            .unwrap();
        sqlx::query("UPDATE messages SET search_version = ?, search_text = 'completed sentinel' WHERE message_id = 1")
            .bind(CURRENT_SEARCH_SCHEMA_VERSION).execute(db.pool()).await.unwrap();
        set_search_schema_version(db.pool(), 1).await.unwrap();
        let first = rebuild_search_batch(db.pool(), 0, 1)
            .await
            .unwrap()
            .unwrap();
        assert!(first > 0);
        assert_eq!(count_pending_search_rows(db.pool()).await.unwrap(), 1);
        let path: String =
            sqlx::query_scalar("SELECT file FROM pragma_database_list WHERE name = 'main'")
                .fetch_one(db.pool())
                .await
                .unwrap();
        db.shutdown().await;
        let db = Database::init(&crate::db::test_support::sqlite_url_for_path(
            std::path::Path::new(&path),
        ))
        .await
        .unwrap();
        wait_for_search_ready(&db).await;
        let sentinel: String =
            sqlx::query_scalar("SELECT search_text FROM messages WHERE message_id = 1")
                .fetch_one(db.pool())
                .await
                .unwrap();
        assert_eq!(sentinel, "completed sentinel");
        assert_eq!(count_pending_search_rows(db.pool()).await.unwrap(), 0);
        let schema: i64 = sqlx::query_scalar("PRAGMA user_version")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(
            schema, 2,
            "external-content migration uses schema version 2"
        );
        // A missing index must rebuild even rows stamped as current.
        sqlx::query("DROP TABLE messages_fts")
            .persistent(false)
            .execute(db.pool())
            .await
            .unwrap();
        crate::db::schema::prepare_search_fts(db.pool())
            .await
            .unwrap();
        assert_eq!(count_pending_search_rows(db.pool()).await.unwrap(), 3);
        rebuild_search_index(db.pool().clone(), db.search_ready.clone())
            .await
            .unwrap();
        wait_for_search_ready(&db).await;
        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM messages_fts")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(count, 3);
        let texts: Vec<String> = sqlx::query_scalar("SELECT text FROM messages")
            .fetch_all(db.pool())
            .await
            .unwrap();
        assert!(texts.iter().all(|text| text == "原始中文消息计算机科学"));
        db.shutdown().await;
    }
    #[tokio::test]
    async fn long_chinese_message_retains_segmented_words() {
        let db = init_test_db("long-cjk-v2").await;
        let text = format!("计算机科学{}", "这是一个普通消息".repeat(650));
        queue_message(&db, 1, -100123, "alice", &text).await;
        assert!(!db
            .search_chat_messages(-100123, "计算机", 10, 0)
            .await
            .unwrap()
            .is_empty());
        let indexed: String = sqlx::query_scalar("SELECT search_text FROM messages")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert!(indexed.contains('\n'));
        assert!(indexed.chars().count() <= 12_001);
        db.shutdown().await;
    }
}

#[cfg(test)]
mod writer_race_tests {
    use super::*;
    use crate::db::test_support::{init_test_db, queue_message};
    #[tokio::test]
    async fn rebuild_commit_does_not_overwrite_a_newer_writer_document() {
        let db = init_test_db("rebuild-writer-race").await;
        queue_message(&db, 1, -100123, "alice", "old text").await;
        let id: i64 = sqlx::query_scalar("SELECT id FROM messages")
            .fetch_one(db.pool())
            .await
            .unwrap();
        let stale = normalize_message_document(
            -100123,
            Some("old text"),
            None,
            &SearchProvenance::default(),
        );
        // The normal writer has committed between our snapshot and batch write.
        sqlx::query("UPDATE messages SET text = 'new text', search_text = 'new indexed text', search_version = ?")
            .bind(CURRENT_SEARCH_SCHEMA_VERSION).execute(db.pool()).await.unwrap();
        write_search_documents(db.pool(), &[(id, stale)])
            .await
            .unwrap();
        let indexed: String = sqlx::query_scalar("SELECT search_text FROM messages")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(indexed, "new indexed text");
        db.shutdown().await;
    }
}

#[cfg(test)]
mod lock_recovery_tests {
    use super::*;
    use crate::db::test_support::{init_test_db, queue_message, sqlite_url_for_path};
    use crate::utils::log_capture::capture_json_events_on;
    use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
    use std::str::FromStr;
    #[tokio::test]
    async fn rebuild_recovers_after_sqlite_lock_without_restart() {
        let db = init_test_db("rebuild-lock").await;
        queue_message(&db, 1, -100123, "alice", "searchable text").await;
        sqlx::query("UPDATE messages SET search_version = 1")
            .execute(db.pool())
            .await
            .unwrap();
        let path: String =
            sqlx::query_scalar("SELECT file FROM pragma_database_list WHERE name = 'main'")
                .fetch_one(db.pool())
                .await
                .unwrap();
        let options =
            SqliteConnectOptions::from_str(&sqlite_url_for_path(std::path::Path::new(&path)))
                .unwrap()
                .busy_timeout(Duration::ZERO);
        let rebuild_pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(options)
            .await
            .unwrap();
        let mut lock = db.pool().acquire().await.unwrap();
        sqlx::query("BEGIN IMMEDIATE")
            .execute(&mut *lock)
            .await
            .unwrap();
        let seen_retry = Arc::new(tokio::sync::Notify::new());
        let release = async {
            tokio::time::timeout(Duration::from_secs(10), seen_retry.notified())
                .await
                .expect("rebuild must report a lock retry");
            sqlx::query("ROLLBACK").execute(&mut *lock).await.unwrap();
        };
        let run = capture_json_events_on(
            rebuild_search_index(rebuild_pool.clone(), db.search_ready.clone()),
            "retrying batch",
            seen_retry.clone(),
        );
        let ((result, events), ()) = tokio::join!(run, release);
        result.unwrap();
        assert!(db.is_search_ready());
        assert!(!has_pending_search_rows(db.pool()).await.unwrap());
        assert!(serde_json::to_string(&events)
            .unwrap()
            .contains("retrying batch"));
        drop(lock);
        rebuild_pool.close().await;
        db.shutdown().await;
    }
}

#[cfg(test)]
mod performance_measurement {
    use super::*;
    use crate::db::test_support::{sqlite_url_for_path, test_db_path};
    use sqlx::Row;

    /// Explicit opt-in: identical harness also runs on the 99621bf baseline.
    #[tokio::test]
    #[ignore = "synthetic performance measurement; run explicitly and serially"]
    async fn synthetic_search_measurement() {
        let path = test_db_path("search-measurement");
        let url = sqlite_url_for_path(&path);
        let db = Database::init(&url).await.unwrap();
        let date = chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let mut corpus = Vec::new();
        for chat in 1..=200 {
            for id in 1..=160 {
                let text = format!(
                    "alpha beta 计算机科学 café bitcoin Telegram multilingual message {id} {}",
                    "中文讨论 Rust search 日本語 français ".repeat((id % 5 + 1) as usize)
                );
                corpus.push(crate::db::messages::build_message_insert(
                    Some(id % 17),
                    Some(format!("user{}", id % 17)),
                    Some(text),
                    Some("mixed".into()),
                    date,
                    None,
                    Some(-1000 - chat),
                    Some(id),
                    None,
                    false,
                    None,
                    false,
                    false,
                ));
            }
        }
        let started = std::time::Instant::now();
        for message in corpus {
            db.queue_message_insert(message).await.unwrap();
        }
        db.shutdown().await;
        let insert_seconds = started.elapsed().as_secs_f64();
        let db = Database::init(&url).await.unwrap();
        assert!(db.is_search_ready());
        let page_count: i64 = sqlx::query_scalar("PRAGMA page_count")
            .fetch_one(db.pool())
            .await
            .unwrap();
        let freelist: i64 = sqlx::query_scalar("PRAGMA freelist_count")
            .fetch_one(db.pool())
            .await
            .unwrap();
        let page_size: i64 = sqlx::query_scalar("PRAGMA page_size")
            .fetch_one(db.pool())
            .await
            .unwrap();
        let mut query_metrics = Vec::new();
        for query in [
            "alpha beta",
            "计算机",
            "bitcoin",
            "café",
            "bitco",
            "missingterm",
        ] {
            let mut samples = Vec::new();
            let mut ids = Vec::new();
            for round in 0..27 {
                let started = std::time::Instant::now();
                let hits = db.search_chat_messages(-1001, query, 20, 40).await.unwrap();
                if round >= 2 {
                    samples.push(started.elapsed().as_secs_f64() * 1000.0);
                }
                ids = hits.iter().map(|hit| hit.message_id).collect();
                assert!(hits.iter().all(|hit| hit.chat_id == -1001));
            }
            samples.sort_by(f64::total_cmp);
            query_metrics.push(serde_json::json!({"query":query,"median_ms":samples[12],"p95_ms":samples[23],"returned_ids":ids}));
        }
        let expression = if CURRENT_SEARCH_SCHEMA_VERSION >= 3 {
            "search_tags : chatn1001 AND (search_text : bitcoin)"
        } else {
            "search_text : bitcoin"
        };
        let plan = sqlx::query("EXPLAIN QUERY PLAN SELECT m.message_id FROM messages_fts JOIN messages m ON m.id=messages_fts.rowid WHERE m.chat_id=? AND messages_fts MATCH ? ORDER BY bm25(messages_fts,1.0,0.2),m.date DESC,m.message_id DESC LIMIT 60").bind(-1001_i64).bind(expression).fetch_all(db.pool()).await.unwrap().iter().map(|row| row.get::<String,_>("detail")).collect::<Vec<_>>();
        sqlx::query("DROP TABLE messages_fts")
            .persistent(false)
            .execute(db.pool())
            .await
            .unwrap();
        crate::db::schema::prepare_search_fts(db.pool())
            .await
            .unwrap();
        let started = std::time::Instant::now();
        rebuild_search_index(db.pool().clone(), db.search_ready.clone())
            .await
            .unwrap();
        let rebuild_seconds = started.elapsed().as_secs_f64();
        let integrity = if CURRENT_SEARCH_SCHEMA_VERSION >= 3 {
            "INSERT INTO messages_fts(messages_fts,rank) VALUES('integrity-check',1)"
        } else {
            "INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')"
        };
        sqlx::query(integrity).execute(db.pool()).await.unwrap();
        let report = serde_json::json!({"normalization":CURRENT_SEARCH_SCHEMA_VERSION,"rows":32000,"chats":200,"samples_per_query":25,"insert_seconds":insert_seconds,"rows_per_second":32000.0/insert_seconds,"rebuild_seconds":rebuild_seconds,"page_count":page_count,"freelist_pages":freelist,"allocated_pages":page_count-freelist,"page_size":page_size,"query_plan":plan,"queries":query_metrics});
        std::fs::create_dir_all("agent_logs").unwrap();
        std::fs::write(
            "agent_logs/search_measurement.json",
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();
        println!("SEARCH_MEASUREMENT {report}");
        db.shutdown().await;
    }
}
