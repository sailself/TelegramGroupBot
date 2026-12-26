use std::path::Path;

use anyhow::{ensure, Result};
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use sqlx::SqlitePool;

use super::{edition::Edition, CachedMedia, Key, Report, Scope};

const APPLICATION_ID: i64 = 0x52433236; // RC26

pub(super) async fn open(path: &Path) -> Result<SqlitePool> {
    let options = SqliteConnectOptions::new()
        .filename(path)
        .create_if_missing(true)
        .pragma("secure_delete", "ON");
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect_with(options)
        .await?;
    let mut tx = pool.begin().await?;
    let application_id: i64 = sqlx::query_scalar("PRAGMA application_id")
        .fetch_one(&mut *tx)
        .await?;
    let version: i64 = sqlx::query_scalar("PRAGMA user_version")
        .fetch_one(&mut *tx)
        .await?;
    let tables: Vec<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY name",
    )
    .fetch_all(&mut *tx)
    .await?;
    if application_id == 0 && version == 0 && tables.is_empty() {
        sqlx::query(
            "CREATE TABLE editions (edition_id TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
             CREATE TABLE withdrawals (
                chat_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                PRIMARY KEY (chat_id, user_id)
             );
             CREATE TABLE cached_media (
                chat_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                edition_id TEXT NOT NULL REFERENCES editions(edition_id),
                bot_id TEXT NOT NULL,
                file_id TEXT NOT NULL,
                legend_json TEXT NOT NULL,
                PRIMARY KEY (chat_id, user_id, edition_id, bot_id)
             );
             CREATE TABLE suspended_editions (
                chat_id INTEGER NOT NULL,
                edition_id TEXT NOT NULL REFERENCES editions(edition_id),
                PRIMARY KEY (chat_id, edition_id)
             );
             PRAGMA user_version = 2",
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query(&format!("PRAGMA application_id = {APPLICATION_ID}"))
            .execute(&mut *tx)
            .await?;
    } else if application_id == APPLICATION_ID
        && version == 1
        && tables == ["cached_media", "editions", "withdrawals"]
    {
        sqlx::query(
            "SELECT edition_id, sha256 FROM editions LIMIT 0;
             SELECT chat_id, user_id FROM withdrawals LIMIT 0;
             SELECT chat_id, user_id, edition_id, bot_id, file_id, legend_json
             FROM cached_media LIMIT 0;
             CREATE TABLE suspended_editions (
                chat_id INTEGER NOT NULL,
                edition_id TEXT NOT NULL REFERENCES editions(edition_id),
                PRIMARY KEY (chat_id, edition_id)
             );
             PRAGMA user_version = 2",
        )
        .execute(&mut *tx)
        .await?;
    } else {
        ensure!(
            application_id == APPLICATION_ID
                && version == 2
                && tables
                    == [
                        "cached_media",
                        "editions",
                        "suspended_editions",
                        "withdrawals"
                    ],
            "unsupported recap runtime database"
        );
        sqlx::query(
            "SELECT edition_id, sha256 FROM editions LIMIT 0;
             SELECT chat_id, user_id FROM withdrawals LIMIT 0;
             SELECT chat_id, user_id, edition_id, bot_id, file_id, legend_json
             FROM cached_media LIMIT 0;
             SELECT chat_id, edition_id FROM suspended_editions LIMIT 0",
        )
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    Ok(pool)
}

// A published ID binds the entire report, including its art, generation brief and motifs.
pub(super) async fn register(pool: &SqlitePool, edition: &Edition) -> Result<()> {
    let sha256: String = sqlx::query_scalar(
        "INSERT INTO editions (edition_id, sha256) VALUES (?, ?)
         ON CONFLICT (edition_id) DO UPDATE SET edition_id = excluded.edition_id
         RETURNING sha256",
    )
    .bind(&edition.id)
    .bind(&edition.sha256)
    .fetch_one(pool)
    .await?;
    ensure!(sha256 == edition.sha256, "recap edition ID reused");
    Ok(())
}

// Validated chat and subject IDs uniquely identify the scope. Subject zero
// suspends the entire group, including its privately delivered portraits.
// Suspended editions stay blocked even if the group is later resumed on a new edition.
pub(super) async fn withdrawn(
    pool: &SqlitePool,
    key: Key,
    edition_id: Option<&str>,
) -> Result<bool> {
    let blocked: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM withdrawals WHERE chat_id = ? AND user_id IN (0, ?))",
    )
    .bind(key.chat_id)
    .bind(key.user_id)
    .fetch_one(pool)
    .await?;
    if blocked {
        return Ok(true);
    }
    let Some(edition_id) = edition_id else {
        return Ok(false);
    };
    let suspended: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM suspended_editions WHERE chat_id = ? AND edition_id = ?)",
    )
    .bind(key.chat_id)
    .bind(edition_id)
    .fetch_one(pool)
    .await?;
    Ok(suspended)
}

pub(super) async fn withdraw(
    pool: &SqlitePool,
    key: Key,
    active_edition_id: Option<&str>,
) -> Result<()> {
    let mut tx = pool.begin().await?;
    sqlx::query("INSERT OR IGNORE INTO withdrawals (chat_id, user_id) VALUES (?, ?)")
        .bind(key.chat_id)
        .bind(key.user_id)
        .execute(&mut *tx)
        .await?;
    if key.scope_kind == Scope::Group {
        if let Some(edition_id) = active_edition_id {
            sqlx::query(
                "INSERT OR IGNORE INTO suspended_editions (chat_id, edition_id) VALUES (?, ?)",
            )
            .bind(key.chat_id)
            .bind(edition_id)
            .execute(&mut *tx)
            .await?;
        }
    }
    sqlx::query("DELETE FROM cached_media WHERE chat_id = ? AND (? = 0 OR user_id = ?)")
        .bind(key.chat_id)
        .bind(key.user_id)
        .bind(key.user_id)
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(())
}

/// Resume a suspended group on a newer, non-suspended edition without touching
/// individual personal withdrawals (`user_id > 0`).
pub(super) async fn resume_group(
    pool: &SqlitePool,
    chat_id: i64,
    active_edition_id: &str,
) -> Result<bool> {
    ensure!(chat_id < 0, "expected group ID");
    let mut tx = pool.begin().await?;
    let suspended: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM suspended_editions WHERE chat_id = ? AND edition_id = ?)",
    )
    .bind(chat_id)
    .bind(active_edition_id)
    .fetch_one(&mut *tx)
    .await?;
    ensure!(!suspended, "cannot resume a suspended recap edition");
    let result = sqlx::query("DELETE FROM withdrawals WHERE chat_id = ? AND user_id = 0")
        .bind(chat_id)
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(result.rows_affected() > 0)
}

pub(super) async fn cached(
    pool: &SqlitePool,
    report: &Report,
    bot_id: u64,
) -> Result<Option<CachedMedia>> {
    let row: Option<(String, String)> = sqlx::query_as(
        "SELECT file_id, legend_json FROM cached_media
         WHERE chat_id = ? AND user_id = ? AND edition_id = ? AND bot_id = ?",
    )
    .bind(report.key.chat_id)
    .bind(report.key.user_id)
    .bind(&report.edition_id)
    .bind(bot_id.to_string())
    .fetch_optional(pool)
    .await?;
    let Some((file_id, legend)) = row else {
        return Ok(None);
    };
    Ok(Some(CachedMedia {
        file_id,
        legend: serde_json::from_str(&legend)?,
    }))
}

pub(super) async fn cache(
    pool: &SqlitePool,
    report: &Report,
    bot_id: u64,
    media: &CachedMedia,
) -> Result<()> {
    ensure!(
        !media.file_id.trim().is_empty(),
        "empty recap media reference"
    );
    let result = sqlx::query(
        "INSERT INTO cached_media (chat_id, user_id, edition_id, bot_id, file_id, legend_json)
         SELECT ?, ?, ?, ?, ?, ?
         WHERE NOT EXISTS (
            SELECT 1 FROM withdrawals WHERE chat_id = ? AND user_id IN (0, ?)
         )
         AND NOT EXISTS (
            SELECT 1 FROM suspended_editions WHERE chat_id = ? AND edition_id = ?
         )
         ON CONFLICT (chat_id, user_id, edition_id, bot_id)
         DO UPDATE SET file_id = excluded.file_id, legend_json = excluded.legend_json",
    )
    .bind(report.key.chat_id)
    .bind(report.key.user_id)
    .bind(&report.edition_id)
    .bind(bot_id.to_string())
    .bind(&media.file_id)
    .bind(serde_json::to_string(&media.legend)?)
    .bind(report.key.chat_id)
    .bind(report.key.user_id)
    .bind(report.key.chat_id)
    .bind(&report.edition_id)
    .execute(pool)
    .await?;
    ensure!(result.rows_affected() == 1, "recap has been withdrawn");
    Ok(())
}
