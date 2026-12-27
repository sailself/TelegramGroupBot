use super::*;
use crate::recaps::{Content, Section};
use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

const RICH: &[u8] = br#"{"ok":true,"result":{"message_id":10,"date":100,"chat":{"id":1,"type":"private","first_name":"Reader"},"rich_message":{"blocks":[{"type":"photo","photo":[{"file_id":"saved","file_unique_id":"photo","width":100,"height":100}]}]}}}"#;
const PHOTO: &[u8] = br#"{"ok":true,"result":{"message_id":11,"date":100,"chat":{"id":1,"type":"private","first_name":"Reader"},"photo":[{"file_id":"saved","file_unique_id":"photo","width":100,"height":100}]}}"#;
const TEXT: &[u8] = br#"{"ok":true,"result":{"message_id":12,"date":100,"chat":{"id":1,"type":"private","first_name":"Reader"},"text":"Sent"}}"#;

fn telegram(method: &str, status: u16, body: &[u8]) -> ExpectedRequest {
    ExpectedRequest::new(
        "POST",
        &format!("/bot123:test/{method}"),
        response_with_status(status, body.to_vec()),
    )
}

fn content() -> Content {
    Content {
        title: "Story".into(),
        intro: "Opening".into(),
        highlight: Some(crate::recaps::Highlight {
            text: "Remark".into(),
            credit: "Guest".into(),
        }),
        sections: vec![Section {
            title: "Award".into(),
            body: "Winner".into(),
            open: true,
            table: vec![
                vec!["Member".into(), "Count".into()],
                vec!["Guest".into(), "123".into()],
            ],
        }],
        closing: "Closing".into(),
        cutoff: "Dec 24".into(),
        motifs: vec![Motif {
            object: "Boat".into(),
            meaning: "Journey".into(),
        }],
        ..Default::default()
    }
}

fn upload() -> Cover {
    Cover {
        file: InputFile::memory(b"image bytes".to_vec()).file_name("recap.png"),
        legend: content().motifs,
        cached: false,
    }
}

async fn fixture_delivery(name: &str, key: Key) -> (tempfile::TempDir, AppState, Report) {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::new(
        crate::db::test_support::init_test_db(name).await,
        42,
        "fixture_bot".into(),
    );
    state.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir.path().to_owned()));
    crate::recaps::tests::publish(dir.path(), "delivery_fix", "Story", None).await;
    state.recaps.reload().await.unwrap();
    let report = state.recaps.lookup(key).await.unwrap().unwrap();
    (dir, state, report)
}

fn destination<'a>(bot: &'a Bot, state: &'a AppState, report: &'a Report) -> Destination<'a> {
    Destination {
        bot,
        state,
        report,
        chat: ChatId(1),
        thread: None,
        reply_to: None,
    }
}

const DM_KEY: Key = Key {
    scope_kind: Scope::UserPrivate,
    chat_id: 1,
    user_id: 1,
};

const GROUP_KEY: Key = Key {
    scope_kind: Scope::Group,
    chat_id: -1,
    user_id: 0,
};

fn assert_reply_and_markup(body: &[u8], expect_reply: bool, expect_markup: bool, multipart: bool) {
    let text = String::from_utf8_lossy(body);
    let reply_key = if multipart {
        "name=\"reply_parameters\""
    } else {
        r#""reply_parameters""#
    };
    let markup_key = if multipart {
        "name=\"reply_markup\""
    } else {
        r#""reply_markup""#
    };
    assert_eq!(
        text.contains(reply_key),
        expect_reply,
        "unexpected reply_parameters presence in body: {text}"
    );
    assert_eq!(
        text.contains(r#""message_id":77"#)
            && text.contains(r#""allow_sending_without_reply":true"#),
        expect_reply,
        "unexpected reply_parameters payload in body: {text}"
    );
    assert_eq!(
        text.contains(markup_key),
        expect_markup,
        "unexpected reply_markup presence in body: {text}"
    );
    assert_eq!(
        text.contains(r#""inline_keyboard""#) && text.contains("recap:style"),
        expect_markup,
        "unexpected reply_markup payload in body: {text}"
    );
}

#[test]
fn reports_can_only_go_to_their_own_audience() {
    let group = Key {
        scope_kind: Scope::Group,
        chat_id: -1,
        user_id: 0,
    };
    let portrait = Key {
        scope_kind: Scope::UserGroup,
        user_id: 1,
        ..group
    };
    let private = Key {
        scope_kind: Scope::UserPrivate,
        chat_id: 1,
        user_id: 1,
    };
    for in_group in [group, portrait] {
        assert!(matches_scope(in_group, ChatId(-1)));
        assert!(!matches_scope(in_group, ChatId(-2)));
        assert!(!matches_scope(in_group, ChatId(1)));
    }
    assert!(matches_scope(private, ChatId(1)));
    assert!(!matches_scope(private, ChatId(-1)));
    assert!(!matches_scope(private, ChatId(2)));
}

#[tokio::test]
async fn rich_upload_and_cached_resend_use_the_same_legend() {
    let (_dir, state, report) = fixture_delivery("deliv-rich", DM_KEY).await;
    let server = TestServer::new(vec![
        telegram("SendRichMessage", 200, RICH)
            .with_body_fragment(b"attach://")
            .with_body_fragment(b"image bytes")
            .with_body_fragment(br#""caption":{"text":"2026"#)
            .with_body_fragment(br#""type":"heading","text":"Story""#)
            .with_body_fragment(br#""type":"details""#)
            .with_body_fragment(br#""type":"table""#)
            .with_body_fragment(br#""is_header":true"#)
            .with_body_fragment(br#""type":"pullquote""#)
            .with_body_fragment(br#""is_open":true"#)
            .with_body_fragment(b"Boat"),
        telegram("SendRichMessage", 200, RICH)
            .with_body_fragment(b"saved")
            .with_body_fragment(b"Boat")
            .with_body_fragment(b"name=\"protect_content\"\r\n\r\ntrue\r\n"),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let target = destination(&bot, &state, &report);
    let mut cover = upload();
    let story = render::story(&content(), Some(&cover), false, false);
    let sent = target.rich(story.rich, None).await.unwrap().unwrap();
    cover.file = InputFile::file_id(FileId(photo_id(&sent).unwrap()));
    cover.cached = true;
    let story = render::story(&content(), Some(&cover), false, false);
    target.rich(story.rich, None).await.unwrap().unwrap();
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn formatting_rejection_allows_photo_and_plain_text_but_decode_failure_stops() {
    let (_dir, state, report) = fixture_delivery("deliv-reject", DM_KEY).await;
    let server = TestServer::new(vec![
        telegram("SendRichMessage", 400, br#"{"ok":false,"error_code":400,"description":"Bad Request: can't parse rich message: invalid details block"}"#),
        telegram("SendPhoto", 200, PHOTO).with_body_fragment(b"image bytes"),
        telegram("SendMessage", 200, TEXT)
            .with_body_fragment(br#""is_disabled":true"#)
            .with_body_fragment(b"Winner")
            .with_body_fragment("Guest · 123".as_bytes())
            .with_body_fragment(b"Remark")
            .with_body_fragment(b"Closing"),
        telegram("SendRichMessage", 200, br#"{"ok":true,"result":{}}"#),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let target = destination(&bot, &state, &report);
    let cover = upload();
    let story = render::story(&content(), Some(&cover), false, false);
    assert!(target
        .rich(story.rich.clone(), None)
        .await
        .unwrap()
        .is_none());
    let sent = target.photo(cover.file).await.unwrap();
    assert_eq!(photo_id(&sent).as_deref(), Some("saved"));
    target.text(&story.plain, true, None).await.unwrap();
    assert!(target.rich(story.rich, None).await.is_err());
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn destination_retries_short_flood_wait_for_rich_photo_and_text_only() {
    let (_dir, state, report) = fixture_delivery("deliv-retry", DM_KEY).await;
    let flood = br#"{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 0","parameters":{"retry_after":0}}"#;
    let server = TestServer::new(vec![
        telegram("SendRichMessage", 429, flood),
        telegram("SendRichMessage", 200, RICH),
        telegram("SendPhoto", 429, flood),
        telegram("SendPhoto", 200, PHOTO),
        telegram("SendMessage", 429, flood),
        telegram("SendMessage", 200, TEXT),
        telegram("SendMessage", 200, br#"{"ok":true,"result":{}}"#),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let target = destination(&bot, &state, &report);
    let story = render::story(&content(), Some(&upload()), false, false);
    assert!(target.rich(story.rich, None).await.unwrap().is_some());
    assert!(target.photo(upload().file).await.is_ok());
    assert!(target.text("ok", true, None).await.is_ok());
    assert!(target.text("uncertain", true, None).await.is_err());
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn reply_parameters_and_markup_serialize_for_rich_photo_and_fallback_chunks() {
    let (_dir, state, report) = fixture_delivery("deliv-reply", GROUP_KEY).await;
    let server = TestServer::new(vec![
        telegram("SendRichMessage", 200, RICH)
            .with_body_fragment(b"name=\"protect_content\"\r\n\r\nfalse\r\n")
            .with_response_from_body(|body| {
                assert_reply_and_markup(body, true, true, true);
                response_with_status(200, RICH.to_vec())
            }),
        telegram("SendPhoto", 200, PHOTO)
            .with_body_fragment(b"name=\"protect_content\"\r\n\r\nfalse\r\n")
            .with_response_from_body(|body| {
                assert_reply_and_markup(body, true, false, true);
                response_with_status(200, PHOTO.to_vec())
            }),
        telegram("SendMessage", 200, TEXT)
            .with_body_fragment(br#""protect_content":false"#)
            .with_response_from_body(|body| {
                assert_reply_and_markup(body, true, false, false);
                response_with_status(200, TEXT.to_vec())
            }),
        telegram("SendMessage", 200, TEXT)
            .with_body_fragment(br#""protect_content":false"#)
            .with_response_from_body(|body| {
                assert_reply_and_markup(body, false, true, false);
                response_with_status(200, TEXT.to_vec())
            }),
        telegram("SendMessage", 200, TEXT)
            .with_body_fragment(br#""protect_content":false"#)
            .with_response_from_body(|body| {
                assert_reply_and_markup(body, true, true, false);
                response_with_status(200, TEXT.to_vec())
            }),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let target = Destination {
        bot: &bot,
        state: &state,
        report: &report,
        chat: ChatId(-1),
        thread: None,
        reply_to: Some(MessageId(77)),
    };
    let markup = InlineKeyboardMarkup::new([[teloxide::types::InlineKeyboardButton::callback(
        "风格",
        "recap:style",
    )]]);
    let story = render::story(&content(), Some(&upload()), false, true);
    assert!(target
        .rich(story.rich, Some(&markup))
        .await
        .unwrap()
        .is_some());
    assert!(target.photo(upload().file).await.is_ok());

    let two_chunks = format!("{}\n{}", "甲".repeat(3000), "乙".repeat(3000));
    let parts = render::chunks(&two_chunks, PLAIN_FALLBACK_LIMIT);
    assert_eq!(parts.len(), 2);
    let last = parts.len().saturating_sub(1);
    for (index, part) in parts.into_iter().enumerate() {
        let kb = (index == last).then_some(&markup);
        target.text(part, index == 0, kb).await.unwrap();
    }

    target
        .text("single chunk", true, Some(&markup))
        .await
        .unwrap();
    server.join().unwrap();
    state.db.shutdown().await;
}

#[test]
fn plain_fallback_limit_uses_telegram_limit_not_telegraph_threshold() {
    assert_eq!(PLAIN_FALLBACK_LIMIT, 4096);
    let body = "字".repeat(1500);
    assert_eq!(render::chunks(&body, PLAIN_FALLBACK_LIMIT).len(), 1);
}

#[tokio::test]
async fn deliver_fails_closed_for_user_group_without_group_public_flag() {
    let state = AppState::new(
        crate::db::test_support::init_test_db("recap-delivery-unapproved").await,
        42,
        "fixture_bot".into(),
    );
    let server = TestServer::new(vec![]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let report = Report {
        key: Key {
            scope_kind: Scope::UserGroup,
            chat_id: -1,
            user_id: 10,
        },
        edition_id: "legacy".into(),
        content: Content {
            group_public: false,
            ..content()
        },
    };
    assert!(
        deliver(&bot, &state, None, ChatId(-1), report, None, None, true)
            .await
            .is_err()
    );
    server.join().unwrap();
    state.db.shutdown().await;
}
