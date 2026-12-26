use super::*;
use crate::recaps::{Content, RecapStore};
use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
use serde_json::json;

fn message(chat: i64, user: i64) -> Message {
    serde_json::from_value(json!({
        "message_id": 34,"date":100,
        "chat":{"id":chat,"type":if chat<0 {"group"} else {"private"},"title":"Test","first_name":"Test"},
        "from":{"id":user,"first_name":"Reader","is_bot":false},
        "text":"/my2026"
    })).unwrap()
}

fn api(method: &str, result: serde_json::Value) -> ExpectedRequest {
    ExpectedRequest::new(
        "POST",
        &format!("/bot123:test/{method}"),
        response_with_status(
            200,
            json!({"ok":true,"result":result}).to_string().into_bytes(),
        ),
    )
}

fn membership(user: i64, status: &str) -> ExpectedRequest {
    api(
        "GetChatMember",
        json!({"user":{"id":user,"is_bot":false,"first_name":"Test"},"status":status}),
    )
    .with_body_fragment(br#""chat_id":-23"#)
}

#[test]
fn menu_is_bound_to_sender_chat_message_and_deadline() {
    let req = PendingRequests::new();
    let msg = message(-23, 10);
    let id = menu_key(msg.chat.id, msg.id);
    req.insert(
        id.clone(),
        Pending::Menu {
            user: 10,
            expires: Instant::now() + TTL,
        },
    );
    assert!(take_menu(&req, &msg, 11, "recap:me").is_none());
    assert!(take_menu(&req, &message(-24, 10), 10, "recap:me").is_none());
    assert!(take_menu(&req, &msg, 10, "recap:reveal").is_none());
    assert_eq!(
        take_menu(&req, &msg, 10, "recap:me"),
        Some(personal(-23, 10))
    );
    assert!(take_menu(&req, &msg, 10, "recap:me").is_none());
    req.insert(
        id,
        Pending::Menu {
            user: 10,
            expires: Instant::now(),
        },
    );
    assert!(take_menu(&req, &msg, 10, "recap:group").is_none());
    assert_eq!(caller(&message(10, 11)), None);
    assert_eq!(caller(&message(10, 10)), Some(10));
    let mut bot = msg;
    bot.from.as_mut().unwrap().is_bot = true;
    assert!(caller(&bot).is_none());
}

#[test]
fn redemption_is_one_time_and_wrong_viewer_cannot_burn_it() {
    let req = PendingRequests::new();
    let token = link_token().unwrap();
    assert!(
        token.len() <= 64
            && token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    );
    assert_ne!(token, link_token().unwrap());
    let key = personal(-23, 10);
    let insert = |expires| {
        req.insert(
            token.clone(),
            Pending::Handoff {
                key,
                edition: "pilot".into(),
                expires,
            },
        )
    };
    insert(Instant::now());
    assert!(matching_link(&req, &token, 10, true).is_none());
    insert(Instant::now() + TTL);
    assert!(matching_link(&req, &token, 11, true).is_none());
    assert_eq!(
        matching_link(&req, &token, 10, false),
        Some((key, "pilot".into()))
    );
    let winners = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..8)
            .map(|_| s.spawn(|| matching_link(&req, &token, 10, true)))
            .collect();
        jobs.into_iter().filter_map(|j| j.join().unwrap()).count()
    });
    assert_eq!(winners, 1);
    assert!(matching_link(&req, &token, 10, false).is_none());
}

#[tokio::test]
async fn membership_requires_current_matching_account() {
    let server=TestServer::new(vec![membership(10,"member"),membership(11,"member"),membership(10,"left"),
        ExpectedRequest::new("POST","/bot123:test/GetChatMember",response_with_status(403,
            br#"{"ok":false,"error_code":403,"description":"Forbidden: insufficient permissions"}"#.to_vec()))]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let key = personal(-23, 10);
    assert!(member(&bot, key).await);
    for _ in 0..3 {
        assert!(!member(&bot, key).await);
    }
    server.join().unwrap();
}

#[tokio::test]
async fn ordinary_placeholder_never_receives_handoff_button() {
    let server=TestServer::new(vec![api("SendMessage",json!({"message_id":70,"chat":{"id":-23,"type":"group","title":"Fixture"},"date":110,"text":"neutral"}))
        .with_body_fragment(START_FIRST.as_bytes())
        .with_body_fragment(br#""receiver_user_id":10"#)]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let state = AppState::new(
        crate::db::test_support::init_test_db("recap-neutral").await,
        42,
        "fixture_bot".into(),
    );
    let report = Report {
        key: personal(-23, 10),
        edition_id: "test".into(),
        content: Content::default(),
    };
    offer_link(&bot, &state, &report).await.unwrap();
    assert_eq!(state.recap_requests.count(), 0);
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn rejected_ephemeral_prompt_falls_back_to_neutral_notice_without_token() {
    let server = TestServer::new(vec![
        ExpectedRequest::new(
            "POST",
            "/bot123:test/SendMessage",
            response_with_status(
                400,
                br#"{"ok":false,"error_code":400,"description":"Bad Request: ephemeral messages are not supported"}"#.to_vec(),
            ),
        )
        .with_body_fragment(START_FIRST.as_bytes())
        .with_body_fragment(br#""receiver_user_id":10"#),
        api(
            "SendMessage",
            json!({"message_id":71,"chat":{"id":-23,"type":"group","title":"Fixture"},"date":111,"text":"neutral"}),
        )
        .with_body_fragment(START_FIRST.as_bytes()),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let state = AppState::new(
        crate::db::test_support::init_test_db("recap-ephemeral-fallback").await,
        42,
        "fixture_bot".into(),
    );
    let report = Report {
        key: personal(-23, 10),
        edition_id: "test".into(),
        content: Content::default(),
    };
    offer_link(&bot, &state, &report).await.unwrap();
    assert_eq!(state.recap_requests.count(), 0);
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn private_group_handoff_survives_wrong_caller_and_delivers_only_in_dm() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::new(
        crate::db::test_support::init_test_db("recap-handoff").await,
        42,
        "fixture_bot".into(),
    );
    state.recaps = std::sync::Arc::new(RecapStore::new(dir.path().to_owned()));
    crate::recaps::tests::publish(dir.path(), "pilot", "Local test", None).await;
    state.recaps.reload().await.unwrap();
    let key = personal(-1, 1);
    let token = link_token().unwrap();
    state.recap_requests.insert(
        token.clone(),
        Pending::Handoff {
            key,
            edition: "pilot".into(),
            expires: Instant::now() + TTL,
        },
    );
    let member = || {
        api(
            "GetChatMember",
            json!({"user":{"id":1,"is_bot":false,"first_name":"Test"},"status":"member"}),
        )
        .with_body_fragment(br#""chat_id":-1"#)
    };
    let dm = |who| json!({"message_id":70,"chat":{"id":who,"type":"private","first_name":"Fixture"},"date":110,"text":"OK"});
    let expired = |who| api("SendMessage", dm(who)).with_body_fragment(EXPIRED.as_bytes());
    let server = TestServer::new(vec![
        expired(2),
        member(),
        api("SendMessage", dm(1)).with_body_fragment(br#""chat_id":1"#),
        member(),
        api("SendRichMessage", dm(1))
            .with_body_fragment(b"Local test")
            .with_body_fragment(b"name=\"chat_id\"\r\n\r\n1\r\n"),
        api("DeleteMessage", json!(true)),
        expired(1),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    for user in [2, 1, 1] {
        redeem(
            bot.clone(),
            state.clone(),
            message(user, user),
            token.clone(),
        )
        .await
        .unwrap();
    }
    server.join().unwrap();
    state.db.shutdown().await;
}
