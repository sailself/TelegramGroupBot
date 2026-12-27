use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::Path;

use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use sqlx::{sqlite::SqliteConnectOptions, Connection, SqliteConnection};
use tokio::io::AsyncReadExt;

use super::{Content, Key, QuizQuestion, Scope};

pub(super) struct Edition {
    pub(super) id: String,
    pub(super) sha256: String,
    pub(super) reports: HashMap<Key, Content>,
    pub(super) quiz_questions: HashMap<i64, Vec<QuizQuestion>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pointer {
    edition_id: String,
    sha256: String,
}

async fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    tokio::fs::File::open(path)
        .await?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .await?;
    ensure!(bytes.len() as u64 <= limit, "recap asset too large");
    Ok(bytes)
}

async fn verify_database(path: &Path, expected: &str) -> Result<()> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 64 * 1024];
    let mut total = 0;
    loop {
        let count = file.read(&mut buffer).await?;
        if count == 0 {
            break;
        }
        total += count;
        ensure!(total <= 64 * 1024 * 1024, "recap database too large");
        hash.update(&buffer[..count]);
    }
    ensure!(
        format!("{:x}", hash.finalize()) == expected,
        "recap checksum mismatch"
    );
    Ok(())
}

pub(super) async fn read_art(folder: &Path, sha256: &str) -> Result<Vec<u8>> {
    ensure!(
        sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid recap artwork hash"
    );
    let path = folder.join("art").join(format!("{sha256}.png"));
    let bytes = read_bounded(&path, 10_000_000).await?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == sha256,
        "recap artwork checksum mismatch"
    );
    Ok(bytes)
}

async fn validate_art(folder: &Path, sha256: &str) -> Result<()> {
    let bytes = read_art(folder, sha256).await?;
    tokio::task::spawn_blocking(move || {
        let mut reader =
            image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::Png);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(4096);
        limits.max_image_height = Some(4096);
        limits.max_alloc = Some(128 * 1024 * 1024);
        reader.limits(limits);
        let image = reader.decode()?;
        let (width, height) = (image.width(), image.height());
        ensure!(
            width.max(height) <= 20 * width.min(height),
            "invalid recap artwork aspect ratio"
        );
        Ok(())
    })
    .await?
}

fn validate_content(content: &Content) -> Result<()> {
    fn text(value: &str, limit: usize) -> bool {
        !value.trim().is_empty() && value.chars().count() <= limit
    }
    ensure!(
        text(&content.title, 180)
            && text(&content.intro, 4096)
            && content
                .highlight
                .as_ref()
                .is_none_or(|quote| { text(&quote.text, 500) && text(&quote.credit, 180) })
            && text(&content.cutoff, 256)
            && content.closing.chars().count() <= 4096
            && content.image_prompt.chars().count() <= 8192
            && content
                .scene_core
                .as_deref()
                .is_none_or(|s| s.chars().count() <= 4096)
            && content
                .song_prompt
                .as_deref()
                .is_none_or(|s| s.chars().count() <= 4096)
            && content.sections.len() <= 24
            && content.sections.iter().all(|section| {
                let table = &section.table;
                text(&section.title, 180)
                    && text(&section.body, 8192)
                    && (table.is_empty()
                        || ((2..=16).contains(&table.len())
                            && (2..=5).contains(&table[0].len())
                            && table.iter().all(|row| {
                                row.len() == table[0].len()
                                    && row.iter().all(|cell| text(cell, 120))
                            })))
            })
            && content.motifs.len() <= 12
            && content
                .motifs
                .iter()
                .all(|motif| { text(&motif.object, 120) && text(&motif.meaning, 512) }),
        "invalid recap report content"
    );
    let rows: usize = content.sections.iter().map(|s| s.table.len()).sum();
    ensure!(rows <= 200, "too many yearbook table rows");
    Ok(())
}

fn validate_quiz_question(question: &QuizQuestion) -> Result<()> {
    fn utf16_ok(value: &str, max: usize) -> bool {
        !value.trim().is_empty() && value.encode_utf16().count() <= max
    }
    ensure!(question.chat_id < 0, "invalid quiz chat ID");
    ensure!(
        !question.kind.trim().is_empty() && question.kind.chars().count() <= 32,
        "invalid quiz kind"
    );
    ensure!(utf16_ok(&question.question, 300), "invalid quiz question");
    ensure!(
        (2..=4).contains(&question.options.len()),
        "invalid quiz option count"
    );
    let mut seen = HashSet::new();
    for option in &question.options {
        ensure!(utf16_ok(option, 100), "invalid quiz option");
        ensure!(
            seen.insert(option.trim().to_lowercase()),
            "duplicate quiz option"
        );
    }
    ensure!(
        usize::from(question.correct_index) < question.options.len(),
        "quiz correct index out of range"
    );
    ensure!(
        utf16_ok(&question.explanation, 200),
        "invalid quiz explanation"
    );
    ensure!(
        question.subject_user_id.is_none_or(|uid| uid > 0),
        "invalid quiz subject user ID"
    );
    Ok(())
}

type QuizRow = (i64, i64, String, String, String, i64, String, Option<i64>);

pub(super) async fn load(folder: &Path) -> Result<Edition> {
    let bytes = read_bounded(&folder.join("current.json"), 4096).await?;
    let Pointer {
        edition_id: id,
        sha256,
    } = serde_json::from_slice(&bytes)?;
    ensure!(
        id.len() <= 64
            && id.starts_with(|c: char| c.is_ascii_alphanumeric())
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "invalid recap edition ID"
    );
    let path = folder.join(format!("{id}.sqlite"));
    verify_database(&path, &sha256).await?;
    let options = SqliteConnectOptions::new()
        .filename(&path)
        .read_only(true)
        .immutable(true)
        .pragma("trusted_schema", "OFF");
    let mut db = SqliteConnection::connect_with(&options).await?;
    let integrity: Vec<String> = sqlx::query_scalar("PRAGMA integrity_check")
        .fetch_all(&mut db)
        .await?;
    ensure!(integrity == ["ok"], "invalid recap SQLite database");
    let manifest: Vec<(i64, String, i64)> =
        sqlx::query_as("SELECT year, edition_id, format_version FROM manifest LIMIT 2")
            .fetch_all(&mut db)
            .await?;
    ensure!(
        manifest == [(2026, id.clone(), 1)],
        "invalid recap manifest"
    );

    let rows: Vec<(String, i64, Option<i64>, String)> =
        sqlx::query_as("SELECT scope_kind, chat_id, user_id, content_json FROM reports")
            .fetch_all(&mut db)
            .await?;

    let has_quiz_table: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'quiz_questions')",
    )
    .fetch_one(&mut db)
    .await?;
    let raw_quiz_rows: Vec<QuizRow> = if has_quiz_table {
        sqlx::query_as(
            "SELECT chat_id, question_index, kind, question, options_json, correct_index, explanation, subject_user_id
             FROM quiz_questions
             ORDER BY chat_id, question_index",
        )
        .fetch_all(&mut db)
        .await?
    } else {
        Vec::new()
    };

    db.close().await?;
    verify_database(&path, &sha256).await?;

    let mut reports = HashMap::new();
    let mut checked_art = HashSet::new();
    let artwork = folder.join(&id);
    for (scope, chat_id, user_id, json) in rows {
        let scope_kind = match scope.as_str() {
            "group" => Scope::Group,
            "user_group" => Scope::UserGroup,
            "user_private" => Scope::UserPrivate,
            _ => bail!("unsupported recap scope"),
        };
        let key = Key {
            scope_kind,
            chat_id,
            user_id: user_id.ok_or_else(|| anyhow::anyhow!("missing recap subject"))?,
        };
        ensure!(key.valid(), "invalid recap report identity");
        ensure!(json.len() <= 128 * 1024, "recap report too large");
        let content: Content = serde_json::from_str(&json)?;
        validate_content(&content)?;
        ensure!(
            key.scope_kind != Scope::UserPrivate || !content.group_public,
            "private DM report cannot be marked group_public"
        );
        if let Some(hash) = &content.art_sha256 {
            if checked_art.insert(hash.clone()) {
                validate_art(&artwork, hash).await?;
            }
        }
        ensure!(
            reports.insert(key, content).is_none(),
            "duplicate recap report"
        );
    }
    ensure!(!reports.is_empty(), "empty recap edition");

    let mut quiz_questions: HashMap<i64, Vec<QuizQuestion>> = HashMap::new();
    let mut seen_quiz_indices: HashSet<(i64, i64)> = HashSet::new();
    for (
        chat_id,
        question_index,
        kind,
        question,
        options_json,
        correct_index,
        explanation,
        subject_user_id,
    ) in raw_quiz_rows
    {
        ensure!(
            seen_quiz_indices.insert((chat_id, question_index)),
            "duplicate quiz question index"
        );
        let options: Vec<String> = serde_json::from_str(&options_json)?;
        let correct_index = u8::try_from(correct_index)
            .map_err(|_| anyhow::anyhow!("quiz correct index out of range"))?;
        let q = QuizQuestion {
            chat_id,
            question_index,
            kind,
            question,
            options,
            correct_index,
            explanation,
            subject_user_id,
        };
        validate_quiz_question(&q)?;
        let list = quiz_questions.entry(chat_id).or_default();
        ensure!(list.len() < 64, "too many quiz questions for group");
        list.push(q);
    }

    Ok(Edition {
        id,
        sha256,
        reports,
        quiz_questions,
    })
}
