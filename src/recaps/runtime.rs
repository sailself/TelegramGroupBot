use std::collections::HashSet;
use std::path::Path;

use anyhow::{ensure, Result};
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use sqlx::SqlitePool;

use super::{edition::Edition, CachedMedia, CachedOst, CapsuleRecord, Key, Report, Scope};

const APPLICATION_ID: i64 = 0x52433236; // RC26

const CREATE_V4_EXTRA_TABLES: &str = "
    CREATE TABLE cached_ost (
        chat_id INTEGER NOT NULL,
        edition_id TEXT NOT NULL REFERENCES editions(edition_id),
        bot_id TEXT NOT NULL,
        file_id TEXT NOT NULL,
        is_audio INTEGER NOT NULL,
        lyrics_text TEXT NOT NULL,
        notes_text TEXT NOT NULL DEFAULT '',
        model_used TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (chat_id, edition_id, bot_id)
    );
    CREATE TABLE capsules (
        year INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        mode TEXT NOT NULL,
        kdf_salt BLOB,
        kdf_params TEXT,
        nonce BLOB NOT NULL,
        ciphertext BLOB NOT NULL,
        sealed_at TEXT NOT NULL,
        open_after TEXT NOT NULL,
        failed_unlocks INTEGER NOT NULL DEFAULT 0,
        locked_until TEXT,
        PRIMARY KEY (year, user_id)
    );";

const REBUILD_CACHED_MEDIA_TO_V3: &str = "
    ALTER TABLE cached_media RENAME TO cached_media_old;
    CREATE TABLE cached_media (
        chat_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        edition_id TEXT NOT NULL REFERENCES editions(edition_id),
        bot_id TEXT NOT NULL,
        style TEXT NOT NULL DEFAULT 'default',
        file_id TEXT NOT NULL,
        legend_json TEXT NOT NULL,
        PRIMARY KEY (chat_id, user_id, edition_id, bot_id, style)
    );
    INSERT INTO cached_media (chat_id, user_id, edition_id, bot_id, style, file_id, legend_json)
    SELECT chat_id, user_id, edition_id, bot_id, 'default', file_id, legend_json
    FROM cached_media_old;
    DROP TABLE cached_media_old;";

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
        sqlx::query(&format!(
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
                style TEXT NOT NULL DEFAULT 'default',
                file_id TEXT NOT NULL,
                legend_json TEXT NOT NULL,
                PRIMARY KEY (chat_id, user_id, edition_id, bot_id, style)
             );
             CREATE TABLE suspended_editions (
                chat_id INTEGER NOT NULL,
                edition_id TEXT NOT NULL REFERENCES editions(edition_id),
                PRIMARY KEY (chat_id, edition_id)
             );
             {CREATE_V4_EXTRA_TABLES}
             PRAGMA user_version = 4"
        ))
        .execute(&mut *tx)
        .await?;
        sqlx::query(&format!("PRAGMA application_id = {APPLICATION_ID}"))
            .execute(&mut *tx)
            .await?;
    } else if application_id == APPLICATION_ID
        && version == 1
        && tables == ["cached_media", "editions", "withdrawals"]
    {
        sqlx::query(&format!(
            "SELECT edition_id, sha256 FROM editions LIMIT 0;
             SELECT chat_id, user_id FROM withdrawals LIMIT 0;
             SELECT chat_id, user_id, edition_id, bot_id, file_id, legend_json
             FROM cached_media LIMIT 0;
             CREATE TABLE suspended_editions (
                chat_id INTEGER NOT NULL,
                edition_id TEXT NOT NULL REFERENCES editions(edition_id),
                PRIMARY KEY (chat_id, edition_id)
             );
             {REBUILD_CACHED_MEDIA_TO_V3}
             {CREATE_V4_EXTRA_TABLES}
             PRAGMA user_version = 4"
        ))
        .execute(&mut *tx)
        .await?;
    } else if application_id == APPLICATION_ID
        && version == 2
        && tables
            == [
                "cached_media",
                "editions",
                "suspended_editions",
                "withdrawals",
            ]
    {
        sqlx::query(&format!(
            "SELECT edition_id, sha256 FROM editions LIMIT 0;
             SELECT chat_id, user_id FROM withdrawals LIMIT 0;
             SELECT chat_id, user_id, edition_id, bot_id, file_id, legend_json
             FROM cached_media LIMIT 0;
             SELECT chat_id, edition_id FROM suspended_editions LIMIT 0;
             {REBUILD_CACHED_MEDIA_TO_V3}
             {CREATE_V4_EXTRA_TABLES}
             PRAGMA user_version = 4"
        ))
        .execute(&mut *tx)
        .await?;
    } else if application_id == APPLICATION_ID
        && version == 3
        && tables
            == [
                "cached_media",
                "cached_ost",
                "capsules",
                "editions",
                "suspended_editions",
                "withdrawals",
            ]
    {
        sqlx::query(
            "SELECT edition_id, sha256 FROM editions LIMIT 0;
             SELECT chat_id, user_id FROM withdrawals LIMIT 0;
             SELECT chat_id, user_id, edition_id, bot_id, style, file_id, legend_json
             FROM cached_media LIMIT 0;
             SELECT chat_id, edition_id FROM suspended_editions LIMIT 0;
             SELECT chat_id, edition_id, bot_id, file_id, is_audio, lyrics_text, notes_text, model_used
             FROM cached_ost LIMIT 0;
             SELECT year, user_id, mode, kdf_salt, kdf_params, nonce, ciphertext, sealed_at, open_after
             FROM capsules LIMIT 0;
             ALTER TABLE capsules ADD COLUMN failed_unlocks INTEGER NOT NULL DEFAULT 0;
             ALTER TABLE capsules ADD COLUMN locked_until TEXT;
             PRAGMA user_version = 4",
        )
        .execute(&mut *tx)
        .await?;
    } else {
        ensure!(
            application_id == APPLICATION_ID
                && version == 4
                && tables
                    == [
                        "cached_media",
                        "cached_ost",
                        "capsules",
                        "editions",
                        "suspended_editions",
                        "withdrawals"
                    ],
            "unsupported recap runtime database"
        );
        sqlx::query(
            "SELECT edition_id, sha256 FROM editions LIMIT 0;
             SELECT chat_id, user_id FROM withdrawals LIMIT 0;
             SELECT chat_id, user_id, edition_id, bot_id, style, file_id, legend_json
             FROM cached_media LIMIT 0;
             SELECT chat_id, edition_id FROM suspended_editions LIMIT 0;
             SELECT chat_id, edition_id, bot_id, file_id, is_audio, lyrics_text, notes_text, model_used
             FROM cached_ost LIMIT 0;
             SELECT year, user_id, mode, kdf_salt, kdf_params, nonce, ciphertext, sealed_at, open_after, failed_unlocks, locked_until
             FROM capsules LIMIT 0",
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

pub(super) async fn user_withdrawn(pool: &SqlitePool, chat_id: i64, user_id: i64) -> Result<bool> {
    let blocked: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM withdrawals WHERE chat_id = ? AND user_id = ?)",
    )
    .bind(chat_id)
    .bind(user_id)
    .fetch_one(pool)
    .await?;
    Ok(blocked)
}

pub(super) async fn withdrawn_users_for_chat(
    pool: &SqlitePool,
    chat_id: i64,
) -> Result<HashSet<i64>> {
    let users: Vec<i64> =
        sqlx::query_scalar("SELECT user_id FROM withdrawals WHERE chat_id = ? AND user_id > 0")
            .bind(chat_id)
            .fetch_all(pool)
            .await?;
    Ok(users.into_iter().collect())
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
    if key.user_id == 0 {
        sqlx::query("DELETE FROM cached_ost WHERE chat_id = ?")
            .bind(key.chat_id)
            .execute(&mut *tx)
            .await?;
    }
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

pub(super) async fn cached_style(
    pool: &SqlitePool,
    report: &Report,
    bot_id: u64,
    style: &str,
) -> Result<Option<CachedMedia>> {
    let row: Option<(String, String)> = sqlx::query_as(
        "SELECT file_id, legend_json FROM cached_media
         WHERE chat_id = ? AND user_id = ? AND edition_id = ? AND bot_id = ? AND style = ?",
    )
    .bind(report.key.chat_id)
    .bind(report.key.user_id)
    .bind(&report.edition_id)
    .bind(bot_id.to_string())
    .bind(style)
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

pub(super) async fn cached_styles(
    pool: &SqlitePool,
    report: &Report,
    bot_id: u64,
) -> Result<HashSet<String>> {
    let rows: Vec<String> = sqlx::query_scalar(
        "SELECT style FROM cached_media
         WHERE chat_id = ? AND user_id = ? AND edition_id = ? AND bot_id = ?",
    )
    .bind(report.key.chat_id)
    .bind(report.key.user_id)
    .bind(&report.edition_id)
    .bind(bot_id.to_string())
    .fetch_all(pool)
    .await?;
    Ok(rows.into_iter().collect())
}

pub(super) async fn cache_style(
    pool: &SqlitePool,
    report: &Report,
    bot_id: u64,
    style: &str,
    media: &CachedMedia,
) -> Result<()> {
    ensure!(!style.trim().is_empty(), "empty recap style identifier");
    ensure!(
        !media.file_id.trim().is_empty(),
        "empty recap media reference"
    );
    let result = sqlx::query(
        "INSERT INTO cached_media (chat_id, user_id, edition_id, bot_id, style, file_id, legend_json)
         SELECT ?, ?, ?, ?, ?, ?, ?
         WHERE NOT EXISTS (
            SELECT 1 FROM withdrawals WHERE chat_id = ? AND user_id IN (0, ?)
         )
         AND NOT EXISTS (
            SELECT 1 FROM suspended_editions WHERE chat_id = ? AND edition_id = ?
         )
         ON CONFLICT (chat_id, user_id, edition_id, bot_id, style)
         DO UPDATE SET file_id = excluded.file_id, legend_json = excluded.legend_json",
    )
    .bind(report.key.chat_id)
    .bind(report.key.user_id)
    .bind(&report.edition_id)
    .bind(bot_id.to_string())
    .bind(style)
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

pub(super) async fn cached_ost(
    pool: &SqlitePool,
    report: &Report,
    bot_id: u64,
) -> Result<Option<CachedOst>> {
    let row: Option<(String, i64, String, String, String)> = sqlx::query_as(
        "SELECT file_id, is_audio, lyrics_text, notes_text, model_used FROM cached_ost
         WHERE chat_id = ? AND edition_id = ? AND bot_id = ?",
    )
    .bind(report.key.chat_id)
    .bind(&report.edition_id)
    .bind(bot_id.to_string())
    .fetch_optional(pool)
    .await?;
    Ok(row.map(
        |(file_id, is_audio, lyrics_text, notes_text, model_used)| CachedOst {
            file_id,
            is_audio: is_audio != 0,
            lyrics_text,
            notes_text,
            model_used,
        },
    ))
}

pub(super) async fn cache_ost(
    pool: &SqlitePool,
    report: &Report,
    bot_id: u64,
    ost: &CachedOst,
) -> Result<()> {
    ensure!(!ost.file_id.trim().is_empty(), "empty OST media reference");
    let result = sqlx::query(
        "INSERT INTO cached_ost (chat_id, edition_id, bot_id, file_id, is_audio, lyrics_text, notes_text, model_used)
         SELECT ?, ?, ?, ?, ?, ?, ?, ?
         WHERE NOT EXISTS (
            SELECT 1 FROM withdrawals WHERE chat_id = ? AND user_id = 0
         )
         AND NOT EXISTS (
            SELECT 1 FROM suspended_editions WHERE chat_id = ? AND edition_id = ?
         )
         ON CONFLICT (chat_id, edition_id, bot_id)
         DO UPDATE SET
            file_id = excluded.file_id,
            is_audio = excluded.is_audio,
            lyrics_text = excluded.lyrics_text,
            notes_text = excluded.notes_text,
            model_used = excluded.model_used",
    )
    .bind(report.key.chat_id)
    .bind(&report.edition_id)
    .bind(bot_id.to_string())
    .bind(&ost.file_id)
    .bind(i64::from(ost.is_audio))
    .bind(&ost.lyrics_text)
    .bind(&ost.notes_text)
    .bind(&ost.model_used)
    .bind(report.key.chat_id)
    .bind(report.key.chat_id)
    .bind(&report.edition_id)
    .execute(pool)
    .await?;
    ensure!(result.rows_affected() == 1, "recap has been withdrawn");
    Ok(())
}

type CapsuleRow = (
    i64,
    i64,
    String,
    Option<Vec<u8>>,
    Option<String>,
    Vec<u8>,
    Vec<u8>,
    String,
    String,
    i64,
    Option<String>,
);

pub(super) async fn get_capsule(
    pool: &SqlitePool,
    year: i64,
    user_id: i64,
) -> Result<Option<CapsuleRecord>> {
    let row: Option<CapsuleRow> = sqlx::query_as(
        "SELECT year, user_id, mode, kdf_salt, kdf_params, nonce, ciphertext, sealed_at, open_after, failed_unlocks, locked_until
         FROM capsules
         WHERE year = ? AND user_id = ?",
    )
    .bind(year)
    .bind(user_id)
    .fetch_optional(pool)
    .await?;
    Ok(row.map(
        |(
            year,
            user_id,
            mode,
            kdf_salt,
            kdf_params,
            nonce,
            ciphertext,
            sealed_at,
            open_after,
            failed_unlocks,
            locked_until,
        )| CapsuleRecord {
            year,
            user_id,
            mode,
            kdf_salt,
            kdf_params,
            nonce,
            ciphertext,
            sealed_at,
            open_after,
            failed_unlocks,
            locked_until,
        },
    ))
}

pub(super) async fn save_capsule_if_expected(
    pool: &SqlitePool,
    record: &CapsuleRecord,
    expected: Option<(&str, &[u8])>,
) -> Result<bool> {
    let result = match expected {
        None => {
            sqlx::query(
                "INSERT INTO capsules (year, user_id, mode, kdf_salt, kdf_params, nonce, ciphertext, sealed_at, open_after, failed_unlocks, locked_until)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL)
                 ON CONFLICT (year, user_id) DO NOTHING",
            )
            .bind(record.year)
            .bind(record.user_id)
            .bind(&record.mode)
            .bind(&record.kdf_salt)
            .bind(&record.kdf_params)
            .bind(&record.nonce)
            .bind(&record.ciphertext)
            .bind(&record.sealed_at)
            .bind(&record.open_after)
            .execute(pool)
            .await?
        }
        Some((expected_sealed_at, expected_nonce)) => {
            sqlx::query(
                "UPDATE capsules
                 SET mode = ?,
                     kdf_salt = ?,
                     kdf_params = ?,
                     nonce = ?,
                     ciphertext = ?,
                     sealed_at = ?,
                     open_after = ?,
                     failed_unlocks = 0,
                     locked_until = NULL
                 WHERE year = ? AND user_id = ? AND sealed_at = ? AND nonce = ?",
            )
            .bind(&record.mode)
            .bind(&record.kdf_salt)
            .bind(&record.kdf_params)
            .bind(&record.nonce)
            .bind(&record.ciphertext)
            .bind(&record.sealed_at)
            .bind(&record.open_after)
            .bind(record.year)
            .bind(record.user_id)
            .bind(expected_sealed_at)
            .bind(expected_nonce)
            .execute(pool)
            .await?
        }
    };
    Ok(result.rows_affected() == 1)
}

pub(super) async fn delete_capsule_if_matches(
    pool: &SqlitePool,
    year: i64,
    user_id: i64,
    expected_sealed_at: &str,
    expected_nonce: &[u8],
) -> Result<bool> {
    let result = sqlx::query(
        "DELETE FROM capsules WHERE year = ? AND user_id = ? AND sealed_at = ? AND nonce = ?",
    )
    .bind(year)
    .bind(user_id)
    .bind(expected_sealed_at)
    .bind(expected_nonce)
    .execute(pool)
    .await?;
    Ok(result.rows_affected() > 0)
}

pub(super) async fn record_capsule_unlock_failure(
    pool: &SqlitePool,
    year: i64,
    user_id: i64,
    failed_unlocks: i64,
    locked_until: Option<&str>,
    expected_sealed_at: &str,
    expected_nonce: &[u8],
) -> Result<()> {
    sqlx::query(
        "UPDATE capsules SET failed_unlocks = ?, locked_until = ? WHERE year = ? AND user_id = ? AND sealed_at = ? AND nonce = ?",
    )
    .bind(failed_unlocks)
    .bind(locked_until)
    .bind(year)
    .bind(user_id)
    .bind(expected_sealed_at)
    .bind(expected_nonce)
    .execute(pool)
    .await?;
    Ok(())
}

pub(super) async fn clear_capsule_unlock_failures(
    pool: &SqlitePool,
    year: i64,
    user_id: i64,
    expected_sealed_at: &str,
    expected_nonce: &[u8],
) -> Result<()> {
    sqlx::query(
        "UPDATE capsules SET failed_unlocks = 0, locked_until = NULL WHERE year = ? AND user_id = ? AND sealed_at = ? AND nonce = ?",
    )
    .bind(year)
    .bind(user_id)
    .bind(expected_sealed_at)
    .bind(expected_nonce)
    .execute(pool)
    .await?;
    Ok(())
}
