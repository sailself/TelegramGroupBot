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

fn destination(bot: &Bot) -> Destination<'_> {
    Destination {
        bot,
        chat: ChatId(1),
        thread: None,
    }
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
    assert!(matches_scope(group, ChatId(-1)));
    assert!(!matches_scope(group, ChatId(-2)));
    assert!(!matches_scope(group, ChatId(1)));
    for personal in [portrait, private] {
        assert!(matches_scope(personal, ChatId(1)));
        assert!(!matches_scope(personal, ChatId(-1)));
        assert!(!matches_scope(personal, ChatId(2)));
    }
}

#[tokio::test]
async fn rich_upload_and_cached_resend_use_the_same_legend() {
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
    let target = destination(&bot);
    let mut cover = upload();
    let story = render::story(&content(), Some(&cover), false);
    let sent = target.rich(story.rich).await.unwrap().unwrap();
    cover.file = InputFile::file_id(FileId(photo_id(&sent).unwrap()));
    cover.cached = true;
    let story = render::story(&content(), Some(&cover), false);
    target.rich(story.rich).await.unwrap().unwrap();
    server.join().unwrap();
}

#[tokio::test]
async fn formatting_rejection_allows_photo_and_plain_text_but_decode_failure_stops() {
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
    let target = destination(&bot);
    let cover = upload();
    let story = render::story(&content(), Some(&cover), false);
    assert!(target.rich(story.rich.clone()).await.unwrap().is_none());
    let sent = target.photo(cover.file).await.unwrap();
    assert_eq!(photo_id(&sent).as_deref(), Some("saved"));
    target.text(&story.plain).await.unwrap();
    assert!(target.rich(story.rich).await.is_err());
    server.join().unwrap();
}

#[tokio::test]
async fn destination_retries_short_flood_wait_for_rich_photo_and_text_only() {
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
    let target = destination(&bot);
    let story = render::story(&content(), Some(&upload()), false);
    assert!(target.rich(story.rich).await.unwrap().is_some());
    assert!(target.photo(upload().file).await.is_ok());
    assert!(target.text("ok").await.is_ok());
    assert!(target.text("uncertain").await.is_err());
    server.join().unwrap();
}

#[test]
fn plain_fallback_limit_uses_telegram_limit_not_telegraph_threshold() {
    assert_eq!(PLAIN_FALLBACK_LIMIT, 4096);
    let body = "字".repeat(1500);
    assert_eq!(render::chunks(&body, PLAIN_FALLBACK_LIMIT).len(), 1);
}
