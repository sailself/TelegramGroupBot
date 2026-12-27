use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

use sha2::{Digest, Sha256};
use sqlx::{sqlite::SqliteConnectOptions, Connection, SqliteConnection};

use super::*;

const GROUP: Key = Key {
    scope_kind: Scope::Group,
    chat_id: -1,
    user_id: 0,
};
const PORTRAIT: Key = Key {
    scope_kind: Scope::UserGroup,
    chat_id: -1,
    user_id: 1,
};
const OTHER: Key = Key {
    chat_id: -2,
    ..PORTRAIT
};
const DM: Key = Key {
    scope_kind: Scope::UserPrivate,
    chat_id: 1,
    user_id: 1,
};

pub(crate) async fn publish(root: &Path, id: &str, title: &str, hash: Option<&str>) {
    publish_with_quiz(root, id, title, hash, &[]).await;
}

pub(crate) async fn publish_legacy_private_portraits(root: &Path, id: &str, title: &str) {
    publish_inner(root, id, title, None, &[], false).await;
}

pub(crate) async fn publish_with_quiz(
    root: &Path,
    id: &str,
    title: &str,
    hash: Option<&str>,
    questions: &[QuizQuestion],
) {
    publish_inner(root, id, title, hash, questions, true).await;
}

async fn publish_inner(
    root: &Path,
    id: &str,
    title: &str,
    hash: Option<&str>,
    questions: &[QuizQuestion],
    mark_group_public: bool,
) {
    let year = root.join("2026");
    std::fs::create_dir_all(&year).unwrap();
    let file = year.join(format!("{id}.sqlite"));
    let options = SqliteConnectOptions::new()
        .filename(&file)
        .create_if_missing(true);
    let mut db = SqliteConnection::connect_with(&options).await.unwrap();
    sqlx::query(
        "CREATE TABLE manifest (year INTEGER, edition_id TEXT, format_version INTEGER);
         CREATE TABLE reports (
            scope_kind TEXT, chat_id INTEGER, user_id INTEGER, content_json TEXT,
            PRIMARY KEY (scope_kind, chat_id, user_id)
         );",
    )
    .execute(&mut db)
    .await
    .unwrap();
    sqlx::query("INSERT INTO manifest VALUES (2026, ?, 1)")
        .bind(id)
        .execute(&mut db)
        .await
        .unwrap();
    for (scope, key) in [
        ("group", GROUP),
        ("user_group", PORTRAIT),
        ("user_group", OTHER),
        ("user_private", DM),
    ] {
        let content = Content {
            title: title.into(),
            intro: "Opening".into(),
            cutoff: "Dec 24".into(),
            art_sha256: hash.filter(|_| key == GROUP).map(str::to_owned),
            group_public: mark_group_public && key.scope_kind == Scope::UserGroup,
            ..Content::default()
        };
        sqlx::query("INSERT INTO reports VALUES (?, ?, ?, ?)")
            .bind(scope)
            .bind(key.chat_id)
            .bind(key.user_id)
            .bind(serde_json::to_string(&content).unwrap())
            .execute(&mut db)
            .await
            .unwrap();
    }
    if !questions.is_empty() {
        sqlx::query(
            "CREATE TABLE quiz_questions (
                chat_id INTEGER NOT NULL,
                question_index INTEGER NOT NULL,
                kind TEXT NOT NULL,
                question TEXT NOT NULL,
                options_json TEXT NOT NULL,
                correct_index INTEGER NOT NULL,
                explanation TEXT NOT NULL,
                subject_user_id INTEGER,
                PRIMARY KEY (chat_id, question_index)
            )",
        )
        .execute(&mut db)
        .await
        .unwrap();
        for q in questions {
            sqlx::query("INSERT INTO quiz_questions VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
                .bind(q.chat_id)
                .bind(q.question_index)
                .bind(&q.kind)
                .bind(&q.question)
                .bind(serde_json::to_string(&q.options).unwrap())
                .bind(i64::from(q.correct_index))
                .bind(&q.explanation)
                .bind(q.subject_user_id)
                .execute(&mut db)
                .await
                .unwrap();
        }
    }
    db.close().await.unwrap();
    let sha256 = format!("{:x}", Sha256::digest(std::fs::read(file).unwrap()));
    let pointer = serde_json::json!({"edition_id": id, "sha256": sha256});
    std::fs::write(year.join("current.json"), pointer.to_string()).unwrap();
}

fn example_media() -> CachedMedia {
    CachedMedia {
        file_id: "photo".into(),
        legend: vec![Motif {
            object: "Boat".into(),
            meaning: "Journey".into(),
        }],
    }
}

#[tokio::test]
async fn invalid_reload_keeps_previous_snapshot_and_rejects_id_reuse() {
    let root = tempfile::tempdir().unwrap();
    let store = RecapStore::new(root.path().into());
    assert!(store.reload().await.is_err());
    assert!(store.lookup(DM).await.unwrap().is_none());
    publish(root.path(), "first", "One", None).await;
    assert_eq!(store.reload().await.unwrap(), 4);
    let report = store.lookup(DM).await.unwrap().unwrap();
    let year = root.path().join("2026");
    std::fs::write(
        year.join("current.json"),
        r#"{"edition_id":"../first","sha256":""}"#,
    )
    .unwrap();
    assert!(store.reload().await.is_err());
    publish(root.path(), "wrong", " ", None).await;
    assert!(store.reload().await.is_err());
    std::fs::remove_file(year.join("first.sqlite")).unwrap();
    publish(root.path(), "first", "Reused", None).await;
    assert!(store.reload().await.is_err());
    assert!(store.current(&report).await.unwrap());
}

#[tokio::test]
async fn artwork_is_verified_at_load_and_delivery() {
    let root = tempfile::tempdir().unwrap();
    let store = RecapStore::new(root.path().into());
    let mut png = Cursor::new(Vec::new());
    image::RgbImage::new(1, 1)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let bytes = png.into_inner();
    let hash = format!("{:x}", Sha256::digest(&bytes));
    let folder = root.path().join("2026/first/art");
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(format!("{hash}.png"));
    publish(root.path(), "first", "One", Some(&hash)).await;
    assert!(store.reload().await.is_err());
    std::fs::write(&path, &bytes).unwrap();
    store.reload().await.unwrap();
    let report = store.lookup(GROUP).await.unwrap().unwrap();
    assert_eq!(store.art(&report).await.unwrap(), Some(bytes));
    std::fs::write(path, b"changed").unwrap();
    assert!(store.art(&report).await.is_err());
    assert!(store.reload().await.is_err());
    assert!(store.current(&report).await.unwrap());
}

#[tokio::test]
async fn cache_is_scoped_and_withdrawals_survive_rollback_and_restart() {
    let root = tempfile::tempdir().unwrap();
    let store = RecapStore::new(root.path().into());
    publish(root.path(), "first", "One", None).await;
    let path = root.path().join("2026/current.json");
    let previous = std::fs::read(&path).unwrap();
    store.reload().await.unwrap();
    let portrait = store.lookup(PORTRAIT).await.unwrap().unwrap();
    let other = store.lookup(OTHER).await.unwrap().unwrap();
    let media = example_media();
    store.cache(&portrait, 1, &media).await.unwrap();
    store.cache(&other, 1, &media).await.unwrap();
    assert!(store.cached(&portrait, 2).await.unwrap().is_none());
    let dm = store.lookup(DM).await.unwrap().unwrap();
    assert!(store.cached(&dm, 1).await.unwrap().is_none());
    publish(root.path(), "next", "Two", None).await;
    store.reload().await.unwrap();
    assert!(!store.current(&portrait).await.unwrap());
    assert!(store.cache(&portrait, 1, &media).await.is_err());
    let next = store.lookup(PORTRAIT).await.unwrap().unwrap();
    assert!(store.cached(&next, 1).await.unwrap().is_none());
    store.withdraw(PORTRAIT).await.unwrap();
    assert!(store.cache(&next, 1, &media).await.is_err());
    assert!(store.lookup(GROUP).await.unwrap().is_some());
    std::fs::write(path, previous).unwrap();
    drop(store);
    let store = RecapStore::new(root.path().into());
    store.reload().await.unwrap();
    assert!(store.lookup(PORTRAIT).await.unwrap().is_none());
    assert_eq!(
        store.cached(&other, 1).await.unwrap().unwrap().legend,
        media.legend
    );
    store
        .withdraw(Key {
            chat_id: OTHER.chat_id,
            ..GROUP
        })
        .await
        .unwrap();
    assert!(store.lookup(OTHER).await.unwrap().is_none());
    assert!(store.lookup(DM).await.unwrap().is_some());
    let active = store.active.lock().await;
    let count: i64 = sqlx::query_scalar("SELECT count(*) FROM cached_media")
        .fetch_one(active.runtime.as_ref().unwrap())
        .await
        .unwrap();
    assert_eq!(count, 0);
}

#[tokio::test]
async fn group_suspension_resumes_only_on_new_edition_and_preserves_personal_withdrawals() {
    let root = tempfile::tempdir().unwrap();
    let store = RecapStore::new(root.path().into());
    publish(root.path(), "first", "One", None).await;
    let first_pointer = std::fs::read(root.path().join("2026/current.json")).unwrap();
    store.reload().await.unwrap();
    store.withdraw(PORTRAIT).await.unwrap();
    store.withdraw(GROUP).await.unwrap();
    assert!(store.lookup(GROUP).await.unwrap().is_none());
    assert!(store.lookup(PORTRAIT).await.unwrap().is_none());
    assert!(store.resume_group(GROUP.chat_id, "first").await.is_err());

    publish(root.path(), "next", "Two", None).await;
    store.reload().await.unwrap();
    assert!(store.lookup(GROUP).await.unwrap().is_none());
    assert!(store.lookup(PORTRAIT).await.unwrap().is_none());
    assert!(store.resume_group(GROUP.chat_id, "first").await.is_err());
    assert!(store.resume_group(GROUP.chat_id, "next").await.unwrap());
    assert!(!store.resume_group(GROUP.chat_id, "next").await.unwrap());
    assert!(store.lookup(GROUP).await.unwrap().is_some());
    assert!(store.lookup(PORTRAIT).await.unwrap().is_none());

    std::fs::write(root.path().join("2026/current.json"), first_pointer).unwrap();
    store.reload().await.unwrap();
    assert!(store.lookup(GROUP).await.unwrap().is_none());
    assert!(store.lookup(PORTRAIT).await.unwrap().is_none());
}

#[tokio::test]
async fn v1_runtime_database_upgrades_cleanly_to_v4() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("runtime.sqlite");
    let options = SqliteConnectOptions::new()
        .filename(&path)
        .create_if_missing(true);
    let mut db = SqliteConnection::connect_with(&options).await.unwrap();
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
         INSERT INTO editions (edition_id, sha256) VALUES ('old', 'abc');
         INSERT INTO cached_media VALUES (-1, 0, 'old', '99', 'old-fid', '[]');
         INSERT INTO withdrawals (chat_id, user_id) VALUES (1, 1);
         PRAGMA user_version = 1;
         PRAGMA application_id = 1380135478;",
    )
    .execute(&mut db)
    .await
    .unwrap();
    db.close().await.unwrap();

    publish(root.path(), "first", "One", None).await;
    let store = RecapStore::new(root.path().into());
    store.reload().await.unwrap();
    assert!(store.lookup(DM).await.unwrap().is_none());
    assert!(store.lookup(GROUP).await.unwrap().is_some());
    let active = store.active.lock().await;
    let pool = active.runtime.as_ref().unwrap();
    let version: i64 = sqlx::query_scalar("PRAGMA user_version")
        .fetch_one(pool)
        .await
        .unwrap();
    assert_eq!(version, 4);
    let migrated_style: String = sqlx::query_scalar(
        "SELECT style FROM cached_media WHERE edition_id = 'old' AND file_id = 'old-fid'",
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert_eq!(migrated_style, "default");
}

#[tokio::test]
async fn v2_runtime_database_upgrades_cleanly_to_v4_preserving_state() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("runtime.sqlite");
    let options = SqliteConnectOptions::new()
        .filename(&path)
        .create_if_missing(true);
    let mut db = SqliteConnection::connect_with(&options).await.unwrap();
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
         INSERT INTO editions (edition_id, sha256) VALUES ('old', 'abc');
         INSERT INTO suspended_editions (chat_id, edition_id) VALUES (-2, 'old');
         INSERT INTO cached_media VALUES (-1, 0, 'old', '7', 'kept-fid', '[]');
         INSERT INTO withdrawals (chat_id, user_id) VALUES (1, 1);
         PRAGMA user_version = 2;
         PRAGMA application_id = 1380135478;",
    )
    .execute(&mut db)
    .await
    .unwrap();
    db.close().await.unwrap();

    publish(root.path(), "first", "One", None).await;
    let store = RecapStore::new(root.path().into());
    store.reload().await.unwrap();
    assert!(store.lookup(DM).await.unwrap().is_none());
    let active = store.active.lock().await;
    let pool = active.runtime.as_ref().unwrap();
    let version: i64 = sqlx::query_scalar("PRAGMA user_version")
        .fetch_one(pool)
        .await
        .unwrap();
    assert_eq!(version, 4);
    let suspended: i64 =
        sqlx::query_scalar("SELECT count(*) FROM suspended_editions WHERE chat_id = -2")
            .fetch_one(pool)
            .await
            .unwrap();
    assert_eq!(suspended, 1);
    let style: String = sqlx::query_scalar(
        "SELECT style FROM cached_media WHERE edition_id = 'old' AND file_id = 'kept-fid'",
    )
    .fetch_one(pool)
    .await
    .unwrap();
    assert_eq!(style, "default");
}

#[tokio::test]
async fn v3_runtime_database_upgrades_cleanly_to_v4_preserving_capsules() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("runtime.sqlite");
    let options = SqliteConnectOptions::new()
        .filename(&path)
        .create_if_missing(true);
    let mut db = SqliteConnection::connect_with(&options).await.unwrap();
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
            PRIMARY KEY (year, user_id)
         );
         INSERT INTO capsules VALUES (2026, 42, 'passphrase', X'01020304', 'p', X'05060708', X'09', '2026-12-26T00:00:00Z', '2027-12-25T00:00:00Z');
         PRAGMA user_version = 3;
         PRAGMA application_id = 1380135478;",
    )
    .execute(&mut db)
    .await
    .unwrap();
    db.close().await.unwrap();

    let store = RecapStore::new(root.path().into());
    let loaded = store.get_capsule(2026, 42).await.unwrap().unwrap();
    assert_eq!(loaded.failed_unlocks, 0);
    assert_eq!(loaded.locked_until, None);
    let active = store.active.lock().await;
    let version: i64 = sqlx::query_scalar("PRAGMA user_version")
        .fetch_one(active.runtime.as_ref().unwrap())
        .await
        .unwrap();
    assert_eq!(version, 4);
}

#[tokio::test]
async fn style_and_ost_caches_are_isolated_and_cleared_on_group_withdrawal() {
    let root = tempfile::tempdir().unwrap();
    let store = RecapStore::new(root.path().into());
    publish(root.path(), "first", "One", None).await;
    store.reload().await.unwrap();
    let group = store.lookup(GROUP).await.unwrap().unwrap();
    let portrait = store.lookup(PORTRAIT).await.unwrap().unwrap();
    store.cache(&group, 1, &example_media()).await.unwrap();
    let ukiyo = CachedMedia {
        file_id: "ukiyo-fid".into(),
        legend: vec![],
    };
    store
        .cache_style(&group, 1, "ukiyoe", &ukiyo)
        .await
        .unwrap();
    assert_eq!(
        store
            .cached_style(&group, 1, "ukiyoe")
            .await
            .unwrap()
            .unwrap()
            .file_id,
        "ukiyo-fid"
    );
    assert_eq!(
        store.cached_styles(&group, 1).await.unwrap(),
        HashSet::from(["default".to_owned(), "ukiyoe".to_owned()])
    );
    assert!(store
        .cached_style(&portrait, 1, "ukiyoe")
        .await
        .unwrap()
        .is_none());

    let ost = CachedOst {
        file_id: "audio-fid".into(),
        is_audio: true,
        lyrics_text: "La la".into(),
        notes_text: "Warm".into(),
        model_used: "lyria-4".into(),
    };
    assert!(store.cache_ost(&portrait, 1, &ost).await.is_err());
    store.cache_ost(&group, 1, &ost).await.unwrap();
    assert_eq!(store.cached_ost(&group, 1).await.unwrap(), Some(ost));
    assert!(store.cached_ost(&group, 2).await.unwrap().is_none());

    store.withdraw(GROUP).await.unwrap();
    let active = store.active.lock().await;
    let pool = active.runtime.as_ref().unwrap();
    let ost_count: i64 = sqlx::query_scalar("SELECT count(*) FROM cached_ost")
        .fetch_one(pool)
        .await
        .unwrap();
    assert_eq!(ost_count, 0);
}

#[tokio::test]
async fn quiz_questions_validate_and_filter_withdrawn_users_and_suspended_groups() {
    let root = tempfile::tempdir().unwrap();
    let store = RecapStore::new(root.path().into());
    let qs = vec![
        QuizQuestion {
            chat_id: -1,
            question_index: 0,
            kind: "stats".into(),
            question: "Busiest day?".into(),
            options: vec!["Monday".into(), "Tuesday".into()],
            correct_index: 0,
            explanation: "Monday had the peak count.".into(),
            subject_user_id: None,
        },
        QuizQuestion {
            chat_id: -1,
            question_index: 1,
            kind: "who_said_it".into(),
            question: "Who wrote this?".into(),
            options: vec!["Alice".into(), "Bob".into()],
            correct_index: 1,
            explanation: "Bob said it.".into(),
            subject_user_id: Some(1),
        },
    ];
    publish_with_quiz(root.path(), "q1", "Quiz", None, &qs).await;
    store.reload().await.unwrap();
    assert_eq!(store.quiz_questions(-1).await.unwrap().len(), 2);
    assert!(store.quiz_questions(-2).await.unwrap().is_empty());

    store.withdraw(PORTRAIT).await.unwrap();
    let remaining = store.quiz_questions(-1).await.unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].question_index, 0);
    assert!(store.quiz_question_allowed(-1, "q1", None).await.unwrap());
    assert!(!store
        .quiz_question_allowed(-1, "q1", Some(1))
        .await
        .unwrap());
    assert!(!store
        .quiz_question_allowed(-1, "other-edition", None)
        .await
        .unwrap());

    store.withdraw(GROUP).await.unwrap();
    assert!(store.quiz_questions(-1).await.unwrap().is_empty());
    assert!(!store.quiz_question_allowed(-1, "q1", None).await.unwrap());

    let bad = vec![QuizQuestion {
        correct_index: 2,
        ..qs[0].clone()
    }];
    publish_with_quiz(root.path(), "bad-quiz", "Bad", None, &bad).await;
    assert!(store.reload().await.is_err());
}

#[tokio::test]
async fn private_dm_report_cannot_be_marked_group_public() {
    let root = tempfile::tempdir().unwrap();
    let year = root.path().join("2026");
    std::fs::create_dir_all(&year).unwrap();
    let file = year.join("bad_dm.sqlite");
    let options = SqliteConnectOptions::new()
        .filename(&file)
        .create_if_missing(true);
    let mut db = SqliteConnection::connect_with(&options).await.unwrap();
    sqlx::query(
        "CREATE TABLE manifest (year INTEGER, edition_id TEXT, format_version INTEGER);
         CREATE TABLE reports (scope_kind TEXT, chat_id INTEGER, user_id INTEGER, content_json TEXT, PRIMARY KEY (scope_kind, chat_id, user_id));",
    )
    .execute(&mut db)
    .await
    .unwrap();
    sqlx::query("INSERT INTO manifest VALUES (2026, 'bad_dm', 1)")
        .execute(&mut db)
        .await
        .unwrap();
    let content = Content {
        title: "DM".into(),
        intro: "Opening".into(),
        cutoff: "Dec 24".into(),
        group_public: true,
        ..Content::default()
    };
    sqlx::query("INSERT INTO reports VALUES ('user_private', 1, 1, ?)")
        .bind(serde_json::to_string(&content).unwrap())
        .execute(&mut db)
        .await
        .unwrap();
    db.close().await.unwrap();
    let sha256 = format!("{:x}", Sha256::digest(std::fs::read(&file).unwrap()));
    std::fs::write(
        year.join("current.json"),
        serde_json::json!({"edition_id": "bad_dm", "sha256": sha256}).to_string(),
    )
    .unwrap();
    let store = RecapStore::new(root.path().into());
    assert!(store.reload().await.is_err());
}

#[tokio::test]
async fn capsules_work_without_edition_and_support_crud() {
    let temp = tempfile::tempdir().unwrap();
    let store = RecapStore::new(temp.path().join("recaps"));
    assert!(store.get_capsule(2026, 42).await.unwrap().is_none());
    let record = CapsuleRecord {
        year: 2026,
        user_id: 42,
        mode: "server".into(),
        kdf_salt: None,
        kdf_params: None,
        nonce: vec![1; 12],
        ciphertext: vec![2; 32],
        sealed_at: "2026-12-26T00:00:00Z".into(),
        open_after: "2027-12-25T00:00:00Z".into(),
        failed_unlocks: 0,
        locked_until: None,
    };
    assert!(store.save_capsule_if_expected(&record, None).await.unwrap());
    // Duplicate creation must fail closed and never overwrite an existing capsule.
    let duplicate = CapsuleRecord {
        nonce: vec![8; 12],
        ciphertext: vec![6; 32],
        sealed_at: "2026-12-26T00:01:00Z".into(),
        ..record.clone()
    };
    assert!(!store
        .save_capsule_if_expected(&duplicate, None)
        .await
        .unwrap());
    assert_eq!(
        store.get_capsule(2026, 42).await.unwrap(),
        Some(record.clone())
    );
    assert!(store.get_capsule(2026, 99).await.unwrap().is_none());

    // Stale-revision unlock failure updates must be ignored.
    store
        .record_capsule_unlock_failure(
            2026,
            42,
            3,
            Some("2026-12-26T00:15:00Z"),
            &duplicate.sealed_at,
            &duplicate.nonce,
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .get_capsule(2026, 42)
            .await
            .unwrap()
            .unwrap()
            .failed_unlocks,
        0
    );

    store
        .record_capsule_unlock_failure(
            2026,
            42,
            3,
            Some("2026-12-26T00:15:00Z"),
            &record.sealed_at,
            &record.nonce,
        )
        .await
        .unwrap();
    let locked = store.get_capsule(2026, 42).await.unwrap().unwrap();
    assert_eq!(locked.failed_unlocks, 3);
    assert_eq!(locked.locked_until.as_deref(), Some("2026-12-26T00:15:00Z"));
    store
        .clear_capsule_unlock_failures(2026, 42, &record.sealed_at, &record.nonce)
        .await
        .unwrap();
    let cleared = store.get_capsule(2026, 42).await.unwrap().unwrap();
    assert_eq!(cleared.failed_unlocks, 0);
    assert_eq!(cleared.locked_until, None);

    store
        .record_capsule_unlock_failure(2026, 42, 2, None, &record.sealed_at, &record.nonce)
        .await
        .unwrap();
    let updated = CapsuleRecord {
        nonce: vec![7; 12],
        ciphertext: vec![9; 32],
        sealed_at: "2026-12-26T00:05:00Z".into(),
        ..record.clone()
    };
    // Mismatched revision must not overwrite.
    assert!(!store
        .save_capsule_if_expected(&updated, Some((&duplicate.sealed_at, &duplicate.nonce)))
        .await
        .unwrap());
    assert!(store
        .save_capsule_if_expected(&updated, Some((&record.sealed_at, &record.nonce)))
        .await
        .unwrap());
    assert_eq!(store.get_capsule(2026, 42).await.unwrap(), Some(updated));
    assert!(!store
        .delete_capsule_if_matches(2026, 42, &record.sealed_at, &record.nonce)
        .await
        .unwrap());
    assert!(store
        .delete_capsule_if_matches(2026, 42, "2026-12-26T00:05:00Z", &[7; 12])
        .await
        .unwrap());
    assert!(store.get_capsule(2026, 42).await.unwrap().is_none());
    // Replacing a deleted row with an expected revision must return false.
    assert!(!store
        .save_capsule_if_expected(&record, Some(("2026-12-26T00:05:00Z", &[7; 12])))
        .await
        .unwrap());
    assert!(!store
        .delete_capsule_if_matches(2026, 42, "2026-12-26T00:05:00Z", &[7; 12])
        .await
        .unwrap());
}

#[tokio::test]
async fn withdrawals_before_first_publication_create_only_runtime_state() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("recaps");
    let store = RecapStore::new(root.clone());
    assert!(store.reload().await.is_err());
    assert!(!root.exists());
    store.withdraw(DM).await.unwrap();
    assert!(root.join("runtime.sqlite").is_file());
    assert!(!root.join("2026").exists());
    publish(&root, "first", "One", None).await;
    store.reload().await.unwrap();
    assert!(store.lookup(DM).await.unwrap().is_none());
    assert!(store.lookup(PORTRAIT).await.unwrap().is_some());
}

#[tokio::test]
async fn unrelated_runtime_database_is_rejected_without_modification() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("runtime.sqlite");
    let options = SqliteConnectOptions::new()
        .filename(&path)
        .create_if_missing(true);
    let mut db = SqliteConnection::connect_with(&options).await.unwrap();
    sqlx::query("CREATE TABLE unrelated (item TEXT)")
        .execute(&mut db)
        .await
        .unwrap();
    db.close().await.unwrap();
    let original = std::fs::read(&path).unwrap();
    let store = RecapStore::new(temp.path().into());
    assert!(store.withdraw(DM).await.is_err());
    publish(temp.path(), "first", "One", None).await;
    assert!(store.reload().await.is_err());
    assert!(store.lookup(DM).await.unwrap().is_none());
    assert_eq!(std::fs::read(path).unwrap(), original);
}

#[tokio::test]
async fn opens_coalesce_only_for_the_same_report() {
    let root = tempfile::tempdir().unwrap();
    let store = RecapStore::new(root.path().into());
    publish(root.path(), "first", "One", None).await;
    store.reload().await.unwrap();
    let portrait = store.lookup(PORTRAIT).await.unwrap().unwrap();
    let other = store.lookup(OTHER).await.unwrap().unwrap();
    let guard = store.lock(&portrait).await;
    let _other = store.lock(&other).await;
    assert!(tokio::time::timeout(Duration::ZERO, store.lock(&portrait))
        .await
        .is_err());
    drop(guard);
    let _next = store.lock(&portrait).await;
}
