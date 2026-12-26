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
async fn v1_runtime_database_upgrades_cleanly_to_v2() {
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
    let version: i64 = sqlx::query_scalar("PRAGMA user_version")
        .fetch_one(active.runtime.as_ref().unwrap())
        .await
        .unwrap();
    assert_eq!(version, 2);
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
