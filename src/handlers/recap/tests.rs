use super::*;
use crate::recaps::RecapStore;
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
        Some(MenuAction::Open(personal(-23, 10)))
    );
    assert!(take_menu(&req, &msg, 10, "recap:me").is_none());
    req.insert(
        id.clone(),
        Pending::Menu {
            user: 10,
            expires: Instant::now() + TTL,
        },
    );
    assert_eq!(
        take_menu(&req, &msg, 10, "recap:guess"),
        Some(MenuAction::Guess)
    );
    assert!(take_menu(&req, &message(10, 10), 10, "recap:guess").is_none());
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

#[tokio::test]
async fn user_group_my2026_replies_directly_in_group_without_protect_content() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::new(
        crate::db::test_support::init_test_db("recap-ingroup").await,
        42,
        "fixture_bot".into(),
    );
    state.recaps = std::sync::Arc::new(RecapStore::new(dir.path().to_owned()));
    crate::recaps::tests::publish(dir.path(), "pilot", "Group Portrait", None).await;
    state.recaps.reload().await.unwrap();

    let group_status = json!({"message_id":70,"chat":{"id":-1,"type":"group","title":"Fixture"},"date":110,"text":"OK"});
    let server = TestServer::new(vec![
        api("SendMessage", group_status.clone())
            .with_body_fragment(br#""chat_id":-1"#)
            .with_body_fragment(br#""reply_parameters":{"message_id":34"#),
        api("SendRichMessage", group_status)
            .with_body_fragment(b"Group Portrait")
            .with_body_fragment(b"name=\"chat_id\"\r\n\r\n-1\r\n")
            .with_body_fragment(br#""message_id":34"#)
            .with_body_fragment(b"capsule_2026"),
        api("DeleteMessage", json!(true)),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    open(&bot, &state, personal(-1, 1), None, Some(MessageId(34)))
        .await
        .unwrap();
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn user_private_my2026_delivers_protected_in_dm_with_capsule_button() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::new(
        crate::db::test_support::init_test_db("recap-private").await,
        42,
        "fixture_bot".into(),
    );
    state.recaps = std::sync::Arc::new(RecapStore::new(dir.path().to_owned()));
    crate::recaps::tests::publish(dir.path(), "pilot", "Private Portrait", None).await;
    state.recaps.reload().await.unwrap();

    let dm = json!({"message_id":70,"chat":{"id":1,"type":"private","first_name":"Fixture"},"date":110,"text":"OK"});
    let server = TestServer::new(vec![
        api("SendMessage", dm.clone())
            .with_body_fragment(br#""chat_id":1"#)
            .with_body_fragment(br#""protect_content":true"#),
        api("SendRichMessage", dm)
            .with_body_fragment(b"Private Portrait")
            .with_body_fragment(b"name=\"chat_id\"\r\n\r\n1\r\n")
            .with_body_fragment(b"name=\"protect_content\"\r\n\r\ntrue\r\n")
            .with_body_fragment(b"recap:cap:menu"),
        api("DeleteMessage", json!(true)),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    open(&bot, &state, personal(1, 1), None, Some(MessageId(34)))
        .await
        .unwrap();
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn close_button_only_allows_its_owner() {
    let state = AppState::new(
        crate::db::test_support::init_test_db("recap-close").await,
        42,
        "fixture_bot".into(),
    );
    let server = TestServer::new(vec![
        api("AnswerCallbackQuery", json!(true)).with_body_fragment(br#""show_alert":true"#),
        api("AnswerCallbackQuery", json!(true)),
        api("DeleteMessage", json!(true)),
    ]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    let wrong: CallbackQuery = serde_json::from_value(json!({
        "id": "cb1",
        "from": {"id": 99, "is_bot": false, "first_name": "Other"},
        "chat_instance": "ci",
        "message": {"message_id": 55, "date": 100, "chat": {"id": -1, "type": "group", "title": "G"}, "text": "menu"},
        "data": "recap:close:10"
    })).unwrap();
    let owner: CallbackQuery = serde_json::from_value(json!({
        "id": "cb2",
        "from": {"id": 10, "is_bot": false, "first_name": "Owner"},
        "chat_instance": "ci",
        "message": {"message_id": 55, "date": 100, "chat": {"id": -1, "type": "group", "title": "G"}, "text": "menu"},
        "data": "recap:close:10"
    })).unwrap();
    callback(bot.clone(), state.clone(), wrong).await.unwrap();
    callback(bot, state.clone(), owner).await.unwrap();
    server.join().unwrap();
    state.db.shutdown().await;
}

#[tokio::test]
async fn legacy_user_group_portrait_without_group_public_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::new(
        crate::db::test_support::init_test_db("recap-legacy-ug").await,
        42,
        "fixture_bot".into(),
    );
    state.recaps = std::sync::Arc::new(RecapStore::new(dir.path().to_owned()));
    crate::recaps::tests::publish_legacy_private_portraits(dir.path(), "legacy", "Legacy").await;
    state.recaps.reload().await.unwrap();

    let server = TestServer::new(vec![api(
        "SendMessage",
        json!({"message_id":71,"chat":{"id":-1,"type":"group","title":"Fixture"},"date":110,"text":"OK"}),
    )
    .with_body_fragment("尚未通过群内公开发放审核".as_bytes())]);
    let bot = Bot::new("123:test").set_api_url(server.base_url());
    open(&bot, &state, personal(-1, 1), None, Some(MessageId(34)))
        .await
        .unwrap();
    server.join().unwrap();
    state.db.shutdown().await;
}
