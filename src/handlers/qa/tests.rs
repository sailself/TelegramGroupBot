//! Unit tests for the qa module family (trigger, prompt, chat_search, model_resolution, selection_ui, process, handler).

use super::*;
use super::{
    chat_search::*, handler::*, model_resolution::*, process::*, prompt::*, selection_ui::*,
    trigger::*,
};
use crate::config::{ThirdPartyModelConfig, ThirdPartyProvider};
use crate::handlers::enrichment::Enrichment;
use crate::llm::media::MediaSummary;
use crate::llm::runtime_models::{codex_selected_model_label, ResolvedExplicitCodexModel};
use crate::llm::text_model::{
    resolve_default_text_model_with_models, ModelRequestCapabilities, MODEL_GEMINI,
};
use crate::state::{GeminiYoutubeInput, PendingQRequest, PendingRequests, QaCommandMode};
use serde_json::json;
use teloxide::prelude::*;
use teloxide::types::InlineKeyboardButtonKind;

#[test]
fn q_system_prompt_renders_without_placeholders() {
    let rendered = build_system_prompt(Some("en"));
    assert!(
        !rendered.contains('{'),
        "unresolved placeholder in /q prompt: {rendered}"
    );
    assert!(rendered.contains("untrusted data"));
    assert!(rendered.contains("default to Chinese"));
    assert!(rendered.contains("en"));
    // The citation/verification contract must survive the detox.
    assert!(rendered.contains("Cite the sources"));
    assert!(rendered.to_lowercase().contains("web search"));
    // The shared language policy is composed exactly once.
    assert_eq!(
        rendered
            .matches("Response language — decide it yourself")
            .count(),
        1
    );
}

#[test]
fn quick_system_prompt_renders_bounded_answer_and_search_rules() {
    let rendered = build_quick_system_prompt(Some("en"));

    assert!(
        !rendered.contains('{'),
        "unresolved placeholder: {rendered}"
    );
    assert!(rendered.contains("minimum reasoning"));
    assert!(rendered.contains("1–5 short sentences"));
    assert!(rendered.contains("genuinely current or time-sensitive"));
    assert!(rendered.contains("cite every factual claim supported by the search"));
    assert!(rendered.contains("recommend /q"));
    assert!(rendered.contains("unavailable, inconclusive, conflicting, or insufficient"));
}

#[test]
fn qc_system_prompt_renders_without_placeholders_and_forbids_fabricated_links() {
    let rendered = build_chat_context_system_prompt(None);
    assert!(
        !rendered.contains('{'),
        "unresolved placeholder in /qc prompt: {rendered}"
    );
    assert!(rendered.contains("Never construct, guess, or reformat a message link"));
    assert!(rendered.contains("default to Chinese"));
    // A missing hint renders as the sentinel the policy already handles.
    assert!(rendered.contains("Telegram language hint: unknown"));
}

#[test]
fn unverified_chat_link_ids_flags_only_fabricated_ids() {
    let chat_id = -1001374348669;
    let answer = "See https://t.me/c/1374348669/100 and https://t.me/c/1374348669/999.";
    assert_eq!(unverified_chat_link_ids(answer, chat_id, &[100]), vec![999]);
    // Every cited ID was retrieved -> nothing flagged.
    assert!(unverified_chat_link_ids(answer, chat_id, &[100, 999]).is_empty());
    // Non-supergroup chats have no citeable t.me/c/ links.
    assert!(unverified_chat_link_ids(answer, 12345, &[]).is_empty());
    // A bare link prefix with no id at the very end must not panic.
    assert!(
        unverified_chat_link_ids("see https://t.me/c/1374348669/", -1001374348669, &[]).is_empty()
    );
    // A link immediately followed by a multibyte char must not panic on a
    // UTF-8 boundary — the dominant case for Chinese chats.
    let cjk = "见 https://t.me/c/1374348669/中文消息 和 https://t.me/c/1374348669/42";
    assert_eq!(
        unverified_chat_link_ids(cjk, -1001374348669, &[42]),
        Vec::<i64>::new()
    );
    let cjk_fab = "https://t.me/c/1374348669/中 https://t.me/c/1374348669/777";
    assert_eq!(
        unverified_chat_link_ids(cjk_fab, -1001374348669, &[]),
        vec![777]
    );
}

fn model(provider: ThirdPartyProvider, name: &str, raw_model: &str) -> ThirdPartyModelConfig {
    ThirdPartyModelConfig {
        id: format!("{}:{}", provider.as_str(), raw_model),
        provider,
        name: name.to_string(),
        model: raw_model.to_string(),
        image: false,
        video: false,
        audio: false,
        tools: true,
    }
}

/// The request capabilities a media-kind flag stands for in the picker tests.
fn media_request(has_images: bool, has_video: bool, has_audio: bool) -> ModelRequestCapabilities {
    ModelRequestCapabilities {
        has_images,
        has_video,
        has_audio,
        ..ModelRequestCapabilities::default()
    }
}

fn snapshot_of(
    models: Vec<ThirdPartyModelConfig>,
    ready_providers: &[ThirdPartyProvider],
) -> ModelCatalogSnapshot {
    ModelCatalogSnapshot {
        models,
        ready_providers: ready_providers.to_vec(),
        codex_record: None,
        codex_quota_until: None,
    }
}

fn pending_q_request(original_user_id: i64, timestamp: i64) -> PendingQRequest {
    PendingQRequest {
        message_thread_id: None,
        is_private: false,
        user_id: original_user_id,
        query: "question".to_string(),
        reply_context: None,
        telegram_language_code: None,
        enrichment: Enrichment::default(),
        gemini_youtube: None,
        chat_id: 123,
        message_id: 456,
        selection_message_id: 789,
        llm_invocation_id: None,
        timestamp,
        command_timer: None,
        mode: QaCommandMode::Standard,
    }
}

#[test]
fn reply_context_is_fenced_in_order_and_question_is_separate() {
    let mut request = pending_q_request(1, 0);
    let row = |id, text: &str| crate::db::models::MessageRow {
        message_id: id,
        chat_id: 123,
        user_id: Some(1),
        username: Some("Alice".into()),
        text: Some(text.into()),
        date: chrono::Utc::now(),
        reply_to_message_id: None,
        asks_ai: false,
        ai_command: None,
        is_synthetic_record: false,
    };
    request.reply_context = Some(vec![
        row(1, "old </chat_history> https://youtube.com/watch?v=older"),
        row(2, "direct"),
    ]);
    let content = build_user_content(&request);
    assert!(content.find("old").unwrap() < content.find("direct").unwrap());
    assert_eq!(content.matches("</chat_history>").count(), 1);
    assert!(content.ends_with("Question: question"));
}

#[test]
fn qa_input_keeps_ancestor_urls_out_of_automatic_preparation() {
    let ancestor = "https://www.youtube.com/watch?v=aaaaaaaaaaa https://x.com/alice/status/1234567890 https://telegra.ph/Old-01-01";
    let direct = "https://www.youtube.com/watch?v=bbbbbbbbbbb https://x.com/bob/status/1234567891 https://telegra.ph/Direct-01-01";
    let current = "Explain https://www.youtube.com/watch?v=ccccccccccc https://x.com/carol/status/1234567892 https://telegra.ph/Current-01-01";
    let input = prepare_qa_input(
        QaCommandMode::Standard,
        current,
        Some(QaReplyInput {
            text: direct,
            enrich_links: true,
        }),
        &MediaSummary::default(),
        true,
    );
    assert_eq!(
        crate::handlers::content::extract_youtube_urls(ancestor, 10)
            .1
            .len(),
        1
    );
    assert_eq!(
        crate::handlers::content::discover_supported_status_urls(ancestor).len(),
        1
    );
    assert_eq!(
        crate::handlers::content::discover_supported_status_urls(direct).len(),
        1
    );
    assert_eq!(
        crate::handlers::content::discover_supported_status_urls(current).len(),
        1
    );
    assert_eq!(
        crate::handlers::content::discover_telegraph_urls(ancestor).len(),
        1
    );
    let gemini = input
        .gemini_youtube
        .as_ref()
        .expect("Gemini reads the direct and current YouTube links");
    assert_eq!(gemini.urls.len(), 2);
    assert!(gemini.urls.iter().any(|u| u.contains("bbbbbbbbbbb")));
    assert!(gemini.urls.iter().any(|u| u.contains("ccccccccccc")));
    assert!(!gemini
        .query
        .contains("https://www.youtube.com/watch?v=ccccccccccc"));
    assert!(input
        .question
        .contains("https://www.youtube.com/watch?v=ccccccccccc"));
    assert!(!input.question.contains("aaaaaaaaaaa"));
    let mut request = pending_q_request(1, 0);
    request.query = input.question;
    request.reply_context = Some(vec![crate::db::models::MessageRow {
        message_id: 1,
        chat_id: 123,
        user_id: None,
        username: None,
        text: Some(ancestor.into()),
        date: chrono::Utc::now(),
        reply_to_message_id: None,
        asks_ai: false,
        ai_command: None,
        is_synthetic_record: false,
    }]);
    let rendered = build_user_content(&request);
    assert!(rendered.contains(ancestor));
    for url in crate::handlers::content::discover_supported_status_urls(direct)
        .into_iter()
        .chain(crate::handlers::content::discover_supported_status_urls(
            current,
        ))
    {
        assert!(!ancestor.contains(&url));
    }
    assert_eq!(
        crate::handlers::content::discover_telegraph_urls(direct).len(),
        1
    );
    assert_eq!(
        crate::handlers::content::discover_telegraph_urls(current).len(),
        1
    );
}

#[test]
fn qa_input_preserves_bare_media_and_nonstandard_behavior() {
    let empty = MediaSummary::default();
    let bare = prepare_qa_input(
        QaCommandMode::Standard,
        "",
        Some(QaReplyInput {
            text: "direct text",
            enrich_links: true,
        }),
        &empty,
        true,
    );
    assert_eq!(bare.original, "direct text");
    assert!(!bare.question.contains("direct text"));
    assert!(bare.question.contains("directly replied"));
    let media = MediaSummary {
        images: 1,
        ..MediaSummary::default()
    };
    let empty_reply = || {
        Some(QaReplyInput {
            text: "",
            enrich_links: true,
        })
    };
    let media_input = prepare_qa_input(QaCommandMode::Standard, "", empty_reply(), &media, true);
    assert_eq!(
        media_input.question,
        "Please analyze the attached image(s)."
    );
    let none = prepare_qa_input(QaCommandMode::Standard, "", empty_reply(), &empty, true);
    assert!(none.original.is_empty());
    let quick = prepare_qa_input(
        QaCommandMode::Quick,
        "question",
        Some(QaReplyInput {
            text: "direct",
            enrich_links: true,
        }),
        &empty,
        true,
    );
    assert_eq!(
        quick.question,
        "Context from replied message: \"direct\"\n\nQuestion: question"
    );
}

#[tokio::test]
async fn answer_starting_with_q_remains_synthetic_answer() {
    let db = crate::db::test_support::init_test_db("qa-answer-provenance").await;
    let state = crate::state::AppState::new(db.clone(), 42, "test_bot".into());
    let request = pending_q_request(1, 0);
    let make = |id, parent, text: &str| {
        crate::db::database::build_message_insert(
            Some(1),
            Some("human".into()),
            Some(text.into()),
            None,
            chrono::Utc::now(),
            parent,
            Some(request.chat_id),
            Some(id),
            None,
            false,
            None,
            false,
            false,
        )
    };
    db.queue_message_insert(make(request.message_id, None, "first question"))
        .await
        .unwrap();
    let insert = answer_message_insert(&state, &request, "/q is a command".into());
    assert!(
        !insert.asks_ai
            && !insert.is_command
            && insert.ai_command.is_none()
            && insert.is_synthetic_record
    );
    db.queue_message_insert(insert).await.unwrap();
    db.queue_message_insert(make(790, Some(request.selection_message_id), "follow-up"))
        .await
        .unwrap();
    db.flush_pending_writes().await.unwrap();
    let rows = db
        .get_reply_chain(request.chat_id, request.selection_message_id, 1)
        .await
        .unwrap();
    assert_eq!(rows[0].text.as_deref(), Some("/q is a command"));
    assert!(!rows[0].asks_ai && rows[0].ai_command.is_none() && rows[0].is_synthetic_record);
    assert_eq!(rows[0].reply_to_message_id, Some(request.message_id));
    let chain = db.get_reply_chain(request.chat_id, 790, 10).await.unwrap();
    assert_eq!(
        chain.iter().map(|row| row.message_id).collect::<Vec<_>>(),
        vec![request.message_id, request.selection_message_id, 790]
    );
    db.shutdown().await;
}

#[tokio::test]
async fn reply_snapshot_uses_queued_history_and_freezes_live_direct() {
    let db = crate::db::test_support::init_test_db("qa-snapshot").await;
    let state = crate::state::AppState::new(db.clone(), 42, "test_bot".into());
    let reply = text_message_from(10, false, "live direct", vec![]);
    let chat = reply.chat.id.0;
    for (id, parent, text) in [
        (40, None, Some("older")),
        (41, Some(40), None),
        (42, Some(41), Some("stored direct")),
    ] {
        db.queue_message_insert(crate::db::database::build_message_insert(
            Some(10),
            Some("Human".into()),
            text.map(str::to_string),
            None,
            chrono::Utc::now(),
            parent,
            Some(chat),
            Some(id),
            None,
            false,
            None,
            false,
            false,
        ))
        .await
        .unwrap();
    }
    assert!(snapshot_reply_context(&state, chat + 1, &reply, 10)
        .await
        .is_none());
    let snapshot = snapshot_reply_context(&state, chat, &reply, 10)
        .await
        .unwrap();
    assert_eq!(
        snapshot.iter().map(|r| r.message_id).collect::<Vec<_>>(),
        vec![40, 41, 42]
    );
    assert_eq!(snapshot[1].text.as_deref(), Some("[no text or caption]"));
    assert_eq!(snapshot[2].text.as_deref(), Some("live direct"));
    assert_eq!(snapshot[2].reply_to_message_id, Some(41));
    sqlx::query("UPDATE messages SET text = 'changed' WHERE chat_id = ? AND message_id = 40")
        .bind(chat)
        .execute(db.pool())
        .await
        .unwrap();
    assert_eq!(snapshot[0].text.as_deref(), Some("older"));
    let limited = snapshot_reply_context(&state, chat, &reply, 1)
        .await
        .unwrap();
    assert_eq!(limited.len(), 1);
    let missing = text_message_from(10, false, "missing", vec![]);
    sqlx::query("DELETE FROM messages WHERE chat_id = ? AND message_id = 42")
        .bind(chat)
        .execute(db.pool())
        .await
        .unwrap();
    assert_eq!(
        snapshot_reply_context(&state, chat, &missing, 10)
            .await
            .unwrap()[0]
            .text
            .as_deref(),
        Some("missing")
    );
    db.shutdown().await;
    let fallback = snapshot_reply_context(&state, chat, &reply, 10)
        .await
        .unwrap();
    assert_eq!(fallback.len(), 1);
    assert_eq!(fallback[0].text.as_deref(), Some("live direct"));
}

#[tokio::test]
async fn rich_reply_delivers_text_and_all_fourteen_slides_to_qa() {
    use crate::handlers::media::{collect_message_media, MediaCollectionOptions};
    use crate::llm::media::MediaKind;
    use crate::test_support::{response_with_content_length, ExpectedRequest, TestServer};
    use crate::utils::telegram::polling::safe_polling;
    use crate::utils::telegram::rich_message::RichUpdate;
    use futures_util::StreamExt;
    use teloxide::types::{AllowedUpdate, UpdateKind};
    use teloxide::update_listeners::{AsUpdateStream, UpdateListener};

    let fixture_chat = json!({"id": 90007, "type": "private"});
    let fixture_user = json!({"id": 7, "is_bot": false, "first_name": "Reader"});
    let slides: Vec<_> = (1..=14)
        .map(|index| {
            json!({
                "type": "photo",
                "photo": [
                    { "file_id": format!("rich-large-{index}"), "width": 1200, "height": 800 },
                    { "file_id": format!("rich-small-{index}"), "width": 128, "height": 128 }
                ],
                "caption": { "text": format!("Slide {index}") }
            })
        })
        .collect();
    let batch = json!({
        "ok": true,
        "result": [
            {"update_id": 99, "future_update": {"text": "ignored"}},
            {"update_id": 100, "message": {
                "message_id": 42, "date": 123, "chat": fixture_chat, "from": fixture_user,
                "text": "/q How many photos?",
                "reply_to_message": {
                    "message_id": 41, "date": 122, "chat": fixture_chat, "from": fixture_user,
                    "forward_origin": {
                        "type": "channel", "date": 121, "message_id": 55,
                        "chat": {"id": -10090008i64, "type": "channel", "title": "Source"}
                    },
                    "rich_message": {"blocks": [
                        {"type": "paragraph", "text": ["📷 ", {"type": "bold", "text": "Photo post"}]},
                        {"type": "details", "summary": "Gallery", "blocks": [
                            {"type": "slideshow", "blocks": slides, "caption": {"text": "All photos"}}
                        ]},
                        {"type": "footer", "text": ["Source: ", {
                            "type": "url", "text": "original", "url": "https://x.com/example/status/99"
                        }]}
                    ]}
                }
            }},
            {"update_id": 101, "callback_query": {
                "id": "callback", "from": fixture_user, "chat_instance": "chat",
                "inline_message_id": "inline", "data": "picker"
            }}
        ]
    });
    let response = |value: serde_json::Value| {
        let body = serde_json::to_vec(&value).unwrap();
        response_with_content_length(body.len(), body)
    };
    let mut expected = vec![
        ExpectedRequest::new(
            "POST",
            "/botfixture-token/GetWebhookInfo",
            response(
                json!({"ok": true, "result": {"url": "", "has_custom_certificate": false, "pending_update_count": 0}}),
            ),
        ),
        ExpectedRequest::new("POST", "/botfixture-token/GetUpdates", response(batch))
            .with_body_fragment(br#""allowed_updates":["message","callback_query"]"#),
    ];
    let mut file_lookups = Vec::new();
    for index in 1..=14 {
        let file_id = format!("rich-large-{index}");
        file_lookups.push(
            ExpectedRequest::new(
                "POST",
                "/botfixture-token/GetFile",
                response(json!({
                    "ok": true, "result": {
                        "file_id": file_id, "file_unique_id": file_id,
                        "file_path": format!("photos/{index}.png")
                    }
                })),
            )
            .with_body_fragment(format!("\"{file_id}\"").as_bytes()),
        );
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.push(index);
        expected.push(ExpectedRequest::new(
            "GET",
            &format!("/file/botfixture-token/photos/{index}.png"),
            response_with_content_length(bytes.len(), bytes),
        ));
    }
    expected.push(
        ExpectedRequest::new(
            "POST",
            "/botfixture-token/GetUpdates",
            response(json!({"ok": true, "result": []})),
        )
        .with_body_fragment(br#""offset":102"#)
        .with_body_fragment(br#""timeout":0"#),
    );

    let server = TestServer::with_unordered_expectations(expected, file_lookups);
    let bot = Bot::new("fixture-token").set_api_url(server.base_url());
    let mut listener = safe_polling(bot.clone()).await;
    listener.hint_allowed_updates(
        &mut [AllowedUpdate::Message, AllowedUpdate::CallbackQuery].into_iter(),
    );
    let stop = listener.stop_token();
    let mut stream = std::pin::pin!(listener.as_stream());
    let update = stream.next().await.unwrap().unwrap();
    let UpdateKind::Message(message) = update.kind else {
        panic!("expected a Telegram message");
    };
    let (message, rich) = RichUpdate::project(message);
    assert_eq!(message.text(), Some("/q How many photos?"));
    let reply = message.reply_to_message().unwrap();
    let (text, urls) = reply_link_inputs(reply, &Default::default()).unwrap();
    assert!(text.starts_with("📷 Photo post\nGallery\nSlide 1\n"));
    assert!(text.ends_with("Slide 14\nAll photos\nSource: original"));
    assert_eq!(urls, "https://x.com/example/status/99");
    assert!(reply_link_inputs(reply, &[-10090008].into_iter().collect()).is_none());

    let db = crate::db::test_support::init_test_db("qa-rich-reply").await;
    let state = crate::state::AppState::new(db.clone(), 42, "test_bot".into());
    let context = snapshot_reply_context(&state, message.chat.id.0, reply, 10)
        .await
        .unwrap();
    assert_eq!(context[0].text.as_deref(), Some(text));

    let media = collect_message_media(
        &bot,
        &state,
        &message,
        MediaCollectionOptions::for_qa(),
        &rich,
    )
    .await;
    stop.stop();
    assert!(matches!(
        stream.next().await.unwrap().unwrap().kind,
        UpdateKind::CallbackQuery(_)
    ));
    let last = stream.next().await;
    server.join().unwrap();
    assert!(last.is_none(), "unexpected final polling result: {last:?}");
    assert_eq!(media.rich_attachments_skipped, 0);
    assert_eq!(media.files.len(), 14);
    for (index, file) in (1..=14).zip(&media.files) {
        assert_eq!(file.kind, MediaKind::Image);
        assert_eq!(file.bytes().last(), Some(&index));
    }
    db.shutdown().await;
}

fn pending_with_request(original_user_id: i64, timestamp: i64) -> PendingRequests<PendingQRequest> {
    let pending = PendingRequests::new();
    pending.insert(
        "request".to_string(),
        pending_q_request(original_user_id, timestamp),
    );
    pending
}

#[test]
fn callback_take_keeps_pending_request_for_wrong_user() {
    let pending = pending_with_request(10, 100);

    let action =
        take_pending_q_request_for_callback(&mut pending.entry("request"), 20, 105, 30, |_| true);

    assert!(matches!(action, PendingQRequestCallbackAction::Ignored));
    assert!(pending.entry("request").get().is_some());
}

#[test]
fn callback_take_uses_default_model_when_selection_arrives_after_timeout() {
    let pending = pending_with_request(10, 100);

    let action =
        take_pending_q_request_for_callback(&mut pending.entry("request"), 10, 131, 30, |_| true);

    let PendingQRequestCallbackAction::UseDefault(request) = action else {
        panic!("expected expired callback to use the default model");
    };
    assert_eq!(request.user_id, 10);
    assert_eq!(pending.count(), 0);
}

#[test]
fn callback_take_keeps_pending_request_for_invalid_model_selection() {
    let pending = pending_with_request(10, 100);

    let action =
        take_pending_q_request_for_callback(&mut pending.entry("request"), 10, 105, 30, |_| false);

    assert!(matches!(
        action,
        PendingQRequestCallbackAction::InvalidSelection
    ));
    assert!(pending.entry("request").get().is_some());
}

#[test]
fn callback_take_consumes_pending_request_for_valid_selection() {
    let pending = pending_with_request(10, 100);

    let action =
        take_pending_q_request_for_callback(&mut pending.entry("request"), 10, 105, 30, |_| true);

    let PendingQRequestCallbackAction::UseSelected(request) = action else {
        panic!("expected valid callback to use the selected model");
    };
    assert_eq!(request.user_id, 10);
    assert_eq!(pending.count(), 0);
}

fn text_message_from(
    sender_id: u64,
    is_bot: bool,
    text: &str,
    entities: Vec<serde_json::Value>,
) -> Message {
    serde_json::from_value(json!({
        "message_id": 42,
        "date": 1,
        "chat": {
            "id": -100123,
            "type": "group",
            "title": "test group"
        },
        "from": {
            "id": sender_id,
            "is_bot": is_bot,
            "first_name": if is_bot { "PeerBot" } else { "Human" },
            "username": if is_bot { "peer_bot" } else { "human_user" }
        },
        "text": text,
        "entities": entities
    }))
    .expect("test message should deserialize")
}

#[test]
fn skips_reply_links_from_configured_sender_and_forward_origin() {
    let skip_ids = [1234567890, -1001234567890].into_iter().collect();
    let original = text_message_from(1234567890, true, "A repost", vec![]);
    assert!(reply_link_inputs(&original, &skip_ids).is_none());
    assert!(reply_link_inputs(&original, &Default::default()).is_some());

    let forwarder = text_message_from(42, false, "A repost", vec![]);
    assert!(reply_link_inputs(&forwarder, &skip_ids).is_some());
    let mut forwarded = serde_json::to_value(forwarder).unwrap();
    forwarded["forward_origin"] = json!({
        "type": "user", "date": 1, "sender_user": original.from.unwrap()
    });
    let reply = serde_json::from_value(forwarded.clone()).unwrap();
    assert!(reply_link_inputs(&reply, &skip_ids).is_none());

    forwarded["forward_origin"] =
        json!({"type": "hidden_user", "date": 1, "sender_user_name": "PeerBot"});
    let reply = serde_json::from_value(forwarded.clone()).unwrap();
    assert!(reply_link_inputs(&reply, &skip_ids).is_some());

    let channel = json!({"id": -1001234567890_i64, "type": "channel", "title": "Reposts"});
    forwarded["forward_origin"] =
        json!({"type": "channel", "date": 1, "chat": channel, "message_id": 9});
    let reply = serde_json::from_value(forwarded.clone()).unwrap();
    assert!(reply_link_inputs(&reply, &skip_ids).is_none());

    forwarded.as_object_mut().unwrap().remove("forward_origin");
    forwarded["sender_chat"] = channel;
    let reply = serde_json::from_value(forwarded).unwrap();
    assert!(reply_link_inputs(&reply, &skip_ids).is_none());
}

#[test]
fn forwarded_photo_caption_links_are_excluded_from_enrichment_by_sender_id() {
    use crate::handlers::enrichment::{unique_source_urls, SourceKind};

    let visible_url = "https://x.com/example/status/111";
    let hidden_url = "https://x.com/example/status/222";
    let question_url = "https://x.com/example/status/333";
    let caption = format!("link\n{visible_url}");
    let reply: Message = serde_json::from_value(json!({
        "message_id": 42,
        "date": 1,
        "chat": {"id": -100123, "type": "group", "title": "test group"},
        "from": {"id": 42, "is_bot": false, "first_name": "Forwarder"},
        "forward_origin": {
            "type": "user", "date": 1,
            "sender_user": {"id": 1234567890, "is_bot": true, "first_name": "Repost bot"}
        },
        "photo": [{"file_id": "photo-id", "file_unique_id": "photo-unique", "width": 640, "height": 360}],
        "caption": caption,
        "caption_entities": [{"type": "text_link", "offset": 0, "length": 4, "url": hidden_url}]
    }))
    .unwrap();

    let (text, entity_urls) = reply_link_inputs(&reply, &Default::default()).unwrap();
    assert_eq!(
        unique_source_urls(&[text, &entity_urls, question_url]),
        [visible_url, hidden_url, question_url].map(|url| (SourceKind::Twitter, url.to_string()))
    );
    let (text, entity_urls) =
        reply_link_inputs(&reply, &[1234567890].into_iter().collect()).unwrap_or_default();
    assert_eq!(
        unique_source_urls(&[text, &entity_urls, question_url]),
        [(SourceKind::Twitter, question_url.to_string())]
    );
    assert_eq!(reply.caption(), Some(caption.as_str()));
    assert!(reply.photo().is_some());
}

#[test]
fn skips_reply_youtube_input_and_preserves_caption_and_question_video() {
    let reply_url = "https://www.youtube.com/watch?v=aaaaaaaaaaa";
    let reply_caption = format!("A repost with {reply_url}");
    let direct = || {
        Some(QaReplyInput {
            text: &reply_caption,
            enrich_links: false,
        })
    };

    let bare = prepare_qa_input(
        QaCommandMode::Standard,
        "",
        direct(),
        &MediaSummary::default(),
        true,
    );
    assert!(bare.gemini_youtube.is_none());
    assert_eq!(bare.original, reply_caption);

    let quick = prepare_qa_input(
        QaCommandMode::Quick,
        YOUTUBE_QUERY,
        direct(),
        &MediaSummary::default(),
        true,
    );
    let gemini_input = quick.gemini_youtube.unwrap();
    assert_eq!(gemini_input.urls, vec![YOUTUBE_URL]);
    assert!(gemini_input.query.contains(&reply_caption));
    assert!(gemini_input.query.contains("YouTube_dQw4w9WgXcQ"));
}

#[test]
fn q_command_insert_records_the_question_as_an_ai_command() {
    let message = text_message_from(10, false, "/q what is rust", vec![]);

    let insert = build_q_command_insert(
        &message,
        10,
        "Human",
        "what is rust",
        "Context from replied message: \"x\"\n\nQuestion: what is rust",
        "q",
    );

    assert_eq!(insert.message_id, 42);
    assert_eq!(insert.chat_id, -100123);
    assert_eq!(insert.user_id, Some(10));
    assert_eq!(insert.username.as_deref(), Some("Human"));
    assert_eq!(insert.text.as_deref(), Some("/q what is rust"));
    assert!(insert
        .search_source_text
        .as_deref()
        .unwrap()
        .ends_with("what is rust"));
    assert!(insert.asks_ai);
    assert!(insert.is_command);
    assert!(insert.is_synthetic_record);
    assert_eq!(insert.ai_command.as_deref(), Some("q"));
}

#[test]
fn auto_q_triggers_for_other_bot_mentioning_this_bot() {
    let message = text_message_from(
        1001,
        true,
        "@HelperBot please review this",
        vec![json!({
            "type": "mention",
            "offset": 0,
            "length": 10
        })],
    );

    assert!(should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
    assert_eq!(
        build_auto_q_query(&message, 42, "helperbot", &[]).as_deref(),
        Some("please review this")
    );
}

#[test]
fn auto_q_ignores_other_bot_mentions_when_bot_to_bot_auto_q_disabled() {
    let message = text_message_from(
        1001,
        true,
        "@HelperBot please review this",
        vec![json!({
            "type": "mention",
            "offset": 0,
            "length": 10
        })],
    );

    assert!(!should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        false,
        &[],
    ));
}

#[test]
fn auto_q_ignores_messages_from_this_bot() {
    let message = text_message_from(
        42,
        true,
        "@HelperBot please review this",
        vec![json!({
            "type": "mention",
            "offset": 0,
            "length": 10
        })],
    );

    assert!(!should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
}

/// What the bot's replied-to message carries.
#[derive(Clone, Copy)]
enum BotReply {
    Text,
    Photo,
    /// A delivered `/vid2` result: a captioned video.
    Video,
    Animation,
}

fn reply_to_this_bot_message(
    sender_id: u64,
    text: &str,
    entities: Vec<serde_json::Value>,
    bot_user_id: u64,
    bot_reply: BotReply,
) -> Message {
    let mut replied = json!({
        "message_id": 7,
        "date": 1,
        "chat": {
            "id": -100123,
            "type": "group",
            "title": "test group"
        },
        "from": {
            "id": bot_user_id,
            "is_bot": true,
            "first_name": "HelperBot",
            "username": "helperbot"
        }
    });
    match bot_reply {
        BotReply::Text => replied["text"] = json!("here is your answer"),
        BotReply::Photo => {
            replied["photo"] = json!([{
                "file_id": "photo-file-id",
                "file_unique_id": "photo-unique-id",
                "file_size": 1024,
                "width": 90,
                "height": 90
            }]);
        }
        BotReply::Animation => {
            replied["animation"] = json!({"file_id":"gif-file-id", "file_unique_id":"gif-unique-id", "width":64, "height":64, "duration":2, "mime_type":"image/gif"});
        }
        BotReply::Video => {
            replied["video"] = json!({
                "file_id": "video-file-id",
                "file_unique_id": "video-unique-id",
                "width": 1344,
                "height": 768,
                "duration": 5,
                "mime_type": "video/mp4"
            });
            replied["caption"] = json!("Generated by vid2 with prompt:\na fox");
            replied["has_media_spoiler"] = json!(true);
        }
    }

    serde_json::from_value(json!({
        "message_id": 42,
        "date": 1,
        "chat": {
            "id": -100123,
            "type": "group",
            "title": "test group"
        },
        "from": {
            "id": sender_id,
            "is_bot": false,
            "first_name": "Human",
            "username": "human_user"
        },
        "text": text,
        "entities": entities,
        "reply_to_message": replied
    }))
    .expect("test reply message should deserialize")
}

#[test]
fn auto_q_triggers_when_replying_to_bot_text_message() {
    let message = reply_to_this_bot_message(1001, "tell me more", vec![], 42, BotReply::Text);

    assert!(should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
}

#[test]
fn auto_q_skips_reply_to_bot_image_message() {
    let message = reply_to_this_bot_message(1001, "nice picture", vec![], 42, BotReply::Photo);

    assert!(!should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
}

#[test]
fn auto_q_still_triggers_when_mentioning_bot_despite_reply_image() {
    let message = reply_to_this_bot_message(
        1001,
        "@HelperBot describe this image",
        vec![json!({
            "type": "mention",
            "offset": 0,
            "length": 10
        })],
        42,
        BotReply::Photo,
    );

    assert!(should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
}

#[test]
fn auto_q_skips_reply_to_bot_animation() {
    let message =
        reply_to_this_bot_message(1001, "nice animation", vec![], 42, BotReply::Animation);
    assert!(!should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
}

#[test]
fn auto_q_skips_reply_to_bot_video_message() {
    let message = reply_to_this_bot_message(1001, "so cute", vec![], 42, BotReply::Video);

    assert!(!should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
}

#[test]
fn auto_q_still_triggers_when_mentioning_bot_despite_reply_video() {
    let message = reply_to_this_bot_message(
        1001,
        "@HelperBot describe this video",
        vec![json!({
            "type": "mention",
            "offset": 0,
            "length": 10
        })],
        42,
        BotReply::Video,
    );

    assert!(should_auto_q_trigger_with_config(
        &message,
        42,
        "helperbot",
        true,
        &[],
    ));
}

#[test]
fn codex_selected_model_label_prefers_selected_reasoning_level() {
    let record = crate::llm::runtime_models::CodexSelectedModelRecord {
        metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
        account_id: None,
        slug: "gpt-5.4".to_string(),
        display_name: "GPT-5.4".to_string(),
        description: None,
        input_modalities: vec!["text".to_string()],
        priority: 1,
        etag: None,
        default_reasoning_level: Some("medium".to_string()),
        multi_agent_reasoning_effort: None,
        supported_reasoning_levels: vec![],
        selected_reasoning_level: Some("high".to_string()),
        web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
        supports_search_tool: false,
        use_responses_lite: false,
        fetched_at: chrono::Utc::now(),
    };

    assert_eq!(codex_selected_model_label(&record), "gpt-5.4 high");
}

#[test]
fn codex_selected_model_label_falls_back_to_default_reasoning_level() {
    let mut record = crate::llm::runtime_models::CodexSelectedModelRecord {
        metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
        account_id: None,
        slug: "gpt-5.4".to_string(),
        display_name: "GPT-5.4".to_string(),
        description: None,
        input_modalities: vec!["text".to_string()],
        priority: 1,
        etag: None,
        default_reasoning_level: Some("medium".to_string()),
        multi_agent_reasoning_effort: None,
        supported_reasoning_levels: vec![],
        selected_reasoning_level: None,
        web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
        supports_search_tool: false,
        use_responses_lite: false,
        fetched_at: chrono::Utc::now(),
    };

    assert_eq!(codex_selected_model_label(&record), "gpt-5.4 medium");
    record.selected_reasoning_level = Some(String::new());
    assert_eq!(codex_selected_model_label(&record), "gpt-5.4 medium");
}

#[test]
fn codex_quick_result_label_uses_explicit_model_requested_reasoning() {
    let terra_config = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-5.6-Terra",
        "gpt-5.6-terra",
    );
    let terra_record = crate::llm::runtime_models::CodexSelectedModelRecord {
        metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
        account_id: Some("acct-1".to_string()),
        slug: "gpt-5.6-terra".to_string(),
        display_name: "GPT-5.6-Terra".to_string(),
        description: None,
        input_modalities: vec!["text".to_string()],
        priority: 1,
        etag: Some("etag-1".to_string()),
        default_reasoning_level: Some("medium".to_string()),
        multi_agent_reasoning_effort: None,
        supported_reasoning_levels: vec![crate::llm::openai_codex::CodexReasoningEffortOption {
            effort: "low".to_string(),
            description: "Low effort".to_string(),
        }],
        selected_reasoning_level: Some("medium".to_string()),
        web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
        supports_search_tool: true,
        use_responses_lite: false,
        fetched_at: chrono::Utc::now(),
    };

    assert_eq!(
        codex_quick_result_label(&terra_config, Some(&terra_record), Some("low")),
        "gpt-5.6-terra low"
    );
}

#[test]
fn codex_quick_result_label_preserves_a_foreign_model_override_without_catalog_metadata() {
    let foreign_config = model(
        ThirdPartyProvider::OpenAICodex,
        "Configured Codex",
        "configured-q-model",
    );

    assert_eq!(
        codex_quick_result_label(&foreign_config, None, Some("low")),
        "configured-q-model low"
    );
}

#[test]
fn quick_reasoning_catalog_fallback_is_reported_for_unsupported_and_empty_overrides() {
    let terra_config = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-5.6-Terra",
        "gpt-5.6-terra",
    );
    let terra_record = crate::llm::runtime_models::CodexSelectedModelRecord {
        metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
        account_id: Some("acct-1".to_string()),
        slug: "gpt-5.6-terra".to_string(),
        display_name: "GPT-5.6-Terra".to_string(),
        description: None,
        input_modalities: vec!["text".to_string()],
        priority: 1,
        etag: Some("etag-1".to_string()),
        default_reasoning_level: Some("medium".to_string()),
        multi_agent_reasoning_effort: None,
        supported_reasoning_levels: vec![crate::llm::openai_codex::CodexReasoningEffortOption {
            effort: "medium".to_string(),
            description: "Medium effort".to_string(),
        }],
        selected_reasoning_level: None,
        web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
        supports_search_tool: true,
        use_responses_lite: true,
        fetched_at: chrono::Utc::now(),
    };

    for requested in [Some("low"), Some("  ")] {
        assert_eq!(
            codex_quick_result_label(&terra_config, Some(&terra_record), requested),
            "gpt-5.6-terra medium"
        );
    }
}

#[test]
fn quick_result_label_uses_the_explicit_record_after_runtime_cache_loss() {
    let config = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-5.6-Terra",
        "gpt-5.6-terra",
    );
    let mut source_record = Some(crate::llm::runtime_models::CodexSelectedModelRecord {
        metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
        account_id: Some("acct-1".to_string()),
        slug: "gpt-5.6-terra".to_string(),
        display_name: "GPT-5.6-Terra".to_string(),
        description: None,
        input_modalities: vec!["text".to_string()],
        priority: 1,
        etag: Some("etag-1".to_string()),
        default_reasoning_level: Some("medium".to_string()),
        multi_agent_reasoning_effort: None,
        supported_reasoning_levels: vec![crate::llm::openai_codex::CodexReasoningEffortOption {
            effort: "medium".to_string(),
            description: "Medium effort".to_string(),
        }],
        selected_reasoning_level: None,
        web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
        supports_search_tool: true,
        use_responses_lite: true,
        fetched_at: chrono::Utc::now(),
    });
    let explicit = ResolvedExplicitCodexModel {
        config,
        record: source_record.take().expect("record fixture"),
    };
    assert!(
        source_record.is_none(),
        "simulated runtime reload clears metadata"
    );

    let model = QaModel::ThirdParty {
        config: explicit.config.clone(),
        explicit_codex: Some(Box::new(explicit)),
    };

    assert_eq!(
        model.result_display_name(&snapshot_of(Vec::new(), &[]), QaCommandMode::Quick, None),
        "gpt-5.6-terra medium"
    );
}

#[test]
fn media_only_prompt_prefers_image_analysis() {
    let summary = MediaSummary {
        total: 1,
        images: 1,
        videos: 0,
        audios: 0,
        documents: 0,
    };

    assert_eq!(
        build_media_only_qa_prompt(&summary).as_deref(),
        Some("Please analyze the attached image(s).")
    );
}

#[test]
fn media_only_prompt_returns_none_without_media() {
    assert_eq!(build_media_only_qa_prompt(&MediaSummary::default()), None);
}

#[test]
fn quick_model_falls_back_once_to_capable_default_model() {
    let models = vec![
        model(ThirdPartyProvider::OpenRouter, "Quick", "quick/model"),
        model(ThirdPartyProvider::OpenAI, "Default", "gpt-default"),
    ];

    let result = resolve_quick_text_model_with_models(
        "openrouter:quick/model",
        "openai:gpt-default",
        &models,
        &[ThirdPartyProvider::OpenAI],
        false,
        ModelRequestCapabilities::default(),
    );

    assert_eq!(result.as_deref(), Ok("openai:gpt-default"));
}

#[test]
fn explicit_codex_quick_model_does_not_fall_back_to_selected_default() {
    let terra = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-5.6-Terra",
        "gpt-5.6-terra",
    );
    let luna = model(ThirdPartyProvider::OpenAICodex, "GPT-5.6-Luna", "selected");
    let mut models = vec![luna];
    add_explicit_quick_model(&mut models, Some(terra));
    for gemini_available in [false, true] {
        let result = resolve_quick_text_model_with_models(
            "openai-codex:gpt-5.6-terra",
            "openai-codex:selected",
            &models,
            &[ThirdPartyProvider::OpenAICodex],
            gemini_available,
            ModelRequestCapabilities::default(),
        );

        assert_eq!(result.as_deref(), Ok("openai-codex:gpt-5.6-terra"));
    }
}

#[test]
fn explicit_codex_slug_collision_with_selected_terra_keeps_the_explicit_id() {
    let explicit_terra = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-5.6-Terra explicit",
        "gpt-5.6-terra",
    );
    let mut selected_terra = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-5.6-Terra selected",
        "selected",
    );
    selected_terra.model = "gpt-5.6-terra".to_string();
    let mut models = vec![selected_terra];

    add_explicit_quick_model(&mut models, Some(explicit_terra));
    let result = resolve_quick_text_model_with_models(
        "openai-codex:gpt-5.6-terra",
        MODEL_GEMINI,
        &models,
        &[ThirdPartyProvider::OpenAICodex],
        true,
        ModelRequestCapabilities::default(),
    );

    assert_eq!(result.as_deref(), Ok("openai-codex:gpt-5.6-terra"));
}

#[test]
fn explicit_codex_slug_collision_replaces_a_static_config_with_catalog_capabilities() {
    let mut static_terra = model(
        ThirdPartyProvider::OpenAICodex,
        "Static Terra",
        "gpt-5.6-terra",
    );
    static_terra.image = false;
    let mut catalog_terra = model(
        ThirdPartyProvider::OpenAICodex,
        "Catalog Terra",
        "gpt-5.6-terra",
    );
    catalog_terra.image = true;
    let mut models = vec![static_terra];

    add_explicit_quick_model(&mut models, Some(catalog_terra));
    let result = resolve_quick_text_model_with_models(
        "openai-codex:gpt-5.6-terra",
        MODEL_GEMINI,
        &models,
        &[ThirdPartyProvider::OpenAICodex],
        true,
        ModelRequestCapabilities {
            has_images: true,
            ..ModelRequestCapabilities::default()
        },
    );

    assert_eq!(result.as_deref(), Ok("openai-codex:gpt-5.6-terra"));
}

#[test]
fn explicit_codex_quick_readiness_does_not_require_a_global_selection() {
    let explicit = crate::llm::runtime_models::ResolvedExplicitCodexModel {
        config: model(
            ThirdPartyProvider::OpenAICodex,
            "GPT-5.6-Terra",
            "gpt-5.6-terra",
        ),
        record: crate::llm::runtime_models::CodexSelectedModelRecord {
            metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
            account_id: Some("acct-1".to_string()),
            slug: "gpt-5.6-terra".to_string(),
            display_name: "GPT-5.6-Terra".to_string(),
            description: None,
            input_modalities: vec!["text".to_string()],
            priority: 1,
            etag: Some("etag-1".to_string()),
            default_reasoning_level: Some("medium".to_string()),
            multi_agent_reasoning_effort: None,
            supported_reasoning_levels: vec![
                crate::llm::openai_codex::CodexReasoningEffortOption {
                    effort: "medium".to_string(),
                    description: "Medium effort".to_string(),
                },
            ],
            selected_reasoning_level: None,
            web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
            supports_search_tool: true,
            use_responses_lite: true,
            fetched_at: chrono::Utc::now(),
        },
    };

    let prepared = resolve_prepared_quick_text_model_with_models(
        "openai-codex:gpt-5.6-terra",
        MODEL_GEMINI,
        &[],
        &[],
        true,
        ModelRequestCapabilities::default(),
        Some(explicit.clone()),
        ExplicitCodexReadiness {
            enabled: true,
            auth_ready: true,
            current_account_id: Some("acct-1"),
            quota_hold: false,
        },
    )
    .expect("the validated explicit model should be ready without /codexmodel state");
    assert_eq!(prepared.model_id, "openai-codex:gpt-5.6-terra");
    assert_eq!(
        prepared
            .explicit_codex
            .as_ref()
            .map(|explicit| explicit.record.slug.as_str()),
        Some("gpt-5.6-terra")
    );

    let mismatched = resolve_prepared_quick_text_model_with_models(
        "openai-codex:gpt-5.6-terra",
        MODEL_GEMINI,
        &[],
        &[],
        true,
        ModelRequestCapabilities::default(),
        Some(explicit),
        ExplicitCodexReadiness {
            enabled: true,
            auth_ready: true,
            current_account_id: Some("acct-2"),
            quota_hold: false,
        },
    )
    .expect("an account mismatch should use the configured fallback");
    assert_eq!(mismatched.model_id, MODEL_GEMINI);
    assert!(mismatched.explicit_codex.is_none());
}

fn explicit_quick_codex_model(
    slug: &str,
    account_id: &str,
) -> crate::llm::runtime_models::ResolvedExplicitCodexModel {
    crate::llm::runtime_models::ResolvedExplicitCodexModel {
        config: model(ThirdPartyProvider::OpenAICodex, slug, slug),
        record: crate::llm::runtime_models::CodexSelectedModelRecord {
            metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
            account_id: Some(account_id.to_string()),
            slug: slug.to_string(),
            display_name: slug.to_string(),
            description: None,
            input_modalities: vec!["text".to_string()],
            priority: 1,
            etag: Some("etag-1".to_string()),
            default_reasoning_level: Some("medium".to_string()),
            multi_agent_reasoning_effort: None,
            supported_reasoning_levels: Vec::new(),
            selected_reasoning_level: None,
            web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
            supports_search_tool: true,
            use_responses_lite: true,
            fetched_at: chrono::Utc::now(),
        },
    }
}

/// An explicit Codex quick model over a Codex default, both on hold.
#[test]
fn quota_hold_moves_an_explicit_codex_quick_model_to_the_stand_in_default() {
    let models = vec![
        model(
            ThirdPartyProvider::OpenAICodex,
            "Codex Selected",
            "selected",
        ),
        model(ThirdPartyProvider::OpenRouter, "Other", "openrouter/other"),
    ];
    let held = ExplicitCodexReadiness {
        enabled: true,
        auth_ready: true,
        current_account_id: Some("acct-1"),
        quota_hold: true,
    };

    let with_gemini = resolve_prepared_quick_text_model_with_models(
        "openai-codex:gpt-6-luna",
        "openai-codex",
        &models,
        &[ThirdPartyProvider::OpenRouter],
        true,
        ModelRequestCapabilities::default(),
        Some(explicit_quick_codex_model("gpt-6-luna", "acct-1")),
        held,
    )
    .expect("Gemini stands in during the hold");
    assert_eq!(with_gemini.model_id, MODEL_GEMINI);
    assert!(with_gemini.explicit_codex.is_none());

    let without_gemini = resolve_prepared_quick_text_model_with_models(
        "openai-codex:gpt-6-luna",
        "openai-codex",
        &models,
        &[ThirdPartyProvider::OpenRouter],
        false,
        ModelRequestCapabilities::default(),
        Some(explicit_quick_codex_model("gpt-6-luna", "acct-1")),
        held,
    )
    .expect("the first ready third-party model stands in during the hold");
    assert_eq!(without_gemini.model_id, "openrouter:openrouter/other");
    assert!(without_gemini.explicit_codex.is_none());
}

#[test]
fn quota_hold_keeps_a_quick_model_that_is_not_codex() {
    let models = vec![
        model(
            ThirdPartyProvider::OpenAICodex,
            "Codex Selected",
            "selected",
        ),
        model(ThirdPartyProvider::OpenRouter, "Other", "openrouter/other"),
    ];
    let prepared = resolve_prepared_quick_text_model_with_models(
        "openrouter:openrouter/other",
        "openai-codex",
        &models,
        &[ThirdPartyProvider::OpenRouter],
        true,
        ModelRequestCapabilities::default(),
        None,
        ExplicitCodexReadiness {
            enabled: true,
            auth_ready: true,
            current_account_id: Some("acct-1"),
            quota_hold: true,
        },
    )
    .expect("a ready non-Codex quick model is unaffected");
    assert_eq!(prepared.model_id, "openrouter:openrouter/other");
}

#[test]
fn missing_explicit_codex_quick_model_falls_back_once_to_selected_default() {
    let luna = model(ThirdPartyProvider::OpenAICodex, "GPT-5.6-Luna", "selected");
    let mut models = vec![luna];
    add_explicit_quick_model(&mut models, None);
    let result = resolve_quick_text_model_with_models(
        "openai-codex:gpt-5.6-terra",
        "openai-codex:selected",
        &models,
        &[ThirdPartyProvider::OpenAICodex],
        false,
        ModelRequestCapabilities::default(),
    );

    assert_eq!(result.as_deref(), Ok("openai-codex:selected"));
}

#[test]
fn quick_model_media_mismatch_falls_back_to_capable_default_model() {
    let mut quick = model(ThirdPartyProvider::OpenRouter, "Quick", "quick/model");
    quick.video = false;
    let mut default = model(ThirdPartyProvider::OpenAI, "Default", "gpt-video");
    default.video = true;

    let result = resolve_quick_text_model_with_models(
        "openrouter:quick/model",
        "openai:gpt-video",
        &[quick, default],
        &[ThirdPartyProvider::OpenRouter, ThirdPartyProvider::OpenAI],
        false,
        ModelRequestCapabilities {
            has_video: true,
            ..ModelRequestCapabilities::default()
        },
    );

    assert_eq!(result.as_deref(), Ok("openai:gpt-video"));
}

#[test]
fn quick_mode_always_skips_model_selection() {
    for (request, third_party_available, runtime_count) in [
        (ModelRequestCapabilities::default(), true, 3),
        (
            ModelRequestCapabilities {
                has_video: true,
                ..ModelRequestCapabilities::default()
            },
            true,
            4,
        ),
    ] {
        assert!(should_use_default_model_without_selection(
            QaCommandMode::Quick,
            request,
            third_party_available,
            runtime_count,
            false,
        ));
    }
}

#[test]
fn quick_reasoning_override_is_codex_only() {
    assert_eq!(
        reasoning_override_for_qa_mode(
            QaCommandMode::Quick,
            ThirdPartyProvider::OpenAICodex,
            "low"
        ),
        Some("low")
    );
    assert_eq!(
        reasoning_override_for_qa_mode(QaCommandMode::Quick, ThirdPartyProvider::OpenAI, "low"),
        None
    );
    assert_eq!(
        reasoning_override_for_qa_mode(
            QaCommandMode::Standard,
            ThirdPartyProvider::OpenAICodex,
            "low"
        ),
        None
    );
}

#[test]
fn quick_tool_runtime_is_used_only_for_tool_capable_models() {
    assert!(uses_quick_tool_runtime(QaCommandMode::Quick, true));
    assert!(!uses_quick_tool_runtime(QaCommandMode::Quick, false));
    assert!(!uses_quick_tool_runtime(QaCommandMode::Standard, true));
}

#[test]
fn quick_search_footer_is_conditional_and_deduplicated() {
    let plain = append_quick_search_footer("Answer".to_string(), QaCommandMode::Quick, false);
    assert_eq!(plain, "Answer");

    let searched = append_quick_search_footer("Answer".to_string(), QaCommandMode::Quick, true);
    assert_eq!(searched.matches(QUICK_SEARCH_FOOTER).count(), 1);

    let repeated = append_quick_search_footer(searched, QaCommandMode::Quick, true);
    assert_eq!(repeated.matches(QUICK_SEARCH_FOOTER).count(), 1);

    let standard = append_quick_search_footer("Answer".to_string(), QaCommandMode::Standard, true);
    assert_eq!(standard, "Answer");
}

#[test]
fn audio_request_with_audio_capable_third_party_model_uses_picker() {
    assert!(!should_use_default_model_without_selection(
        QaCommandMode::Standard,
        ModelRequestCapabilities {
            has_audio: true,
            ..ModelRequestCapabilities::default()
        },
        true,
        1,
        false,
    ));
}

#[test]
fn bot_query_message_uses_default_model_without_selection() {
    assert!(should_use_default_model_without_selection(
        QaCommandMode::Standard,
        ModelRequestCapabilities::default(),
        true,
        2,
        true,
    ));
}

#[test]
fn youtube_request_uses_picker_when_other_models_are_available() {
    for mode in [QaCommandMode::Standard, QaCommandMode::ChatContext] {
        assert!(
            !should_use_default_model_without_selection(
                mode,
                ModelRequestCapabilities {
                    require_tools: mode.requires_custom_tools(),
                    ..ModelRequestCapabilities::default()
                },
                true,
                2,
                false,
            ),
            "{mode:?}"
        );
    }
}

#[test]
fn audio_selection_includes_only_audio_capable_ready_models() {
    let mut audio_model = model(
        ThirdPartyProvider::Nvidia,
        "NVIDIA Nemotron Omni",
        "nemotron-omni",
    );
    audio_model.audio = true;
    let text_model = model(ThirdPartyProvider::Nvidia, "Text Only", "text-only");
    let mut unavailable_audio = model(
        ThirdPartyProvider::OpenRouter,
        "Unavailable Audio",
        "or-audio",
    );
    unavailable_audio.audio = true;
    let models = vec![audio_model, text_model, unavailable_audio];

    let snapshot = snapshot_of(models, &[ThirdPartyProvider::Nvidia]);
    let keyboard = create_model_selection_keyboard_with_models(
        &snapshot,
        false,
        "gemini",
        media_request(false, false, true),
        false,
    );
    let callbacks = keyboard
        .inline_keyboard
        .iter()
        .flatten()
        .filter_map(|button| match &button.kind {
            InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(callbacks, vec!["model_select:nvidia:nemotron-omni"]);
}

#[test]
fn selectable_models_returns_single_audio_model_when_it_is_the_only_option() {
    let mut audio_model = model(
        ThirdPartyProvider::Nvidia,
        "NVIDIA Nemotron Omni",
        "nemotron-omni",
    );
    audio_model.audio = true;
    let text_model = model(ThirdPartyProvider::Nvidia, "Text Only", "text-only");
    let models = vec![audio_model, text_model];

    let snapshot = snapshot_of(models, &[ThirdPartyProvider::Nvidia]);
    let model_ids = selectable_model_ids_for_request_with_models(
        &snapshot,
        false,
        media_request(false, false, true),
    );

    assert_eq!(model_ids, vec!["nvidia:nemotron-omni"]);
}

#[test]
fn selectable_models_keeps_picker_when_gemini_and_audio_model_are_available() {
    let mut audio_model = model(
        ThirdPartyProvider::Nvidia,
        "NVIDIA Nemotron Omni",
        "nemotron-omni",
    );
    audio_model.audio = true;
    let models = vec![audio_model];

    let snapshot = snapshot_of(models, &[ThirdPartyProvider::Nvidia]);
    let model_ids = selectable_model_ids_for_request_with_models(
        &snapshot,
        true,
        media_request(false, false, true),
    );

    assert_eq!(
        model_ids,
        vec!["gemini".to_string(), "nvidia:nemotron-omni".to_string()]
    );
}

#[test]
fn gemini_coexists_with_codex_without_replacing_the_configured_default() {
    let selected = model(
        ThirdPartyProvider::OpenAICodex,
        "Selected Codex",
        "selected",
    );
    let snapshot = snapshot_of(vec![selected], &[ThirdPartyProvider::OpenAICodex]);
    let request = ModelRequestCapabilities::default();

    for default_model in ["openai-codex", "openai-codex:selected"] {
        let keyboard = create_model_selection_keyboard_with_models(
            &snapshot,
            true,
            default_model,
            request,
            false,
        );
        let callbacks = keyboard
            .inline_keyboard
            .iter()
            .flatten()
            .filter_map(|button| match &button.kind {
                InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            callbacks,
            vec!["model_select:openai-codex:selected", "model_select:gemini"]
        );
        assert_eq!(
            crate::llm::text_model::resolve_default_text_model_with_models(
                default_model,
                &snapshot.models,
                &snapshot.ready_providers,
                true,
                request,
            )
            .as_deref(),
            Ok("openai-codex:selected")
        );
    }
}

fn keyboard_callbacks(keyboard: &teloxide::types::InlineKeyboardMarkup) -> Vec<&str> {
    keyboard
        .inline_keyboard
        .iter()
        .flatten()
        .filter_map(|button| match &button.kind {
            InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn youtube_request_lists_gemini_first_then_the_default_model() {
    let selected = model(
        ThirdPartyProvider::OpenAICodex,
        "Selected Codex",
        "selected",
    );
    let nvidia = model(ThirdPartyProvider::Nvidia, "NVIDIA Qwen", "nv-qwen");
    let snapshot = snapshot_of(
        vec![nvidia, selected],
        &[ThirdPartyProvider::OpenAICodex, ThirdPartyProvider::Nvidia],
    );
    let request = ModelRequestCapabilities::default();

    let youtube = create_model_selection_keyboard_with_models(
        &snapshot,
        true,
        "openai-codex:selected",
        request,
        true,
    );
    assert_eq!(
        keyboard_callbacks(&youtube),
        vec![
            "model_select:gemini",
            "model_select:openai-codex:selected",
            "model_select:nvidia:nv-qwen",
        ]
    );

    let plain = create_model_selection_keyboard_with_models(
        &snapshot,
        true,
        "openai-codex:selected",
        request,
        false,
    );
    assert_eq!(
        keyboard_callbacks(&plain),
        vec![
            "model_select:openai-codex:selected",
            "model_select:gemini",
            "model_select:nvidia:nv-qwen",
        ]
    );

    let gemini_disabled = create_model_selection_keyboard_with_models(
        &snapshot,
        false,
        "openai-codex:selected",
        request,
        true,
    );
    assert_eq!(
        keyboard_callbacks(&gemini_disabled),
        vec![
            "model_select:openai-codex:selected",
            "model_select:nvidia:nv-qwen",
        ]
    );
}

#[test]
fn model_selection_keyboard_omits_gemini_when_disabled() {
    let snapshot = snapshot_of(Vec::new(), &[]);
    let keyboard = create_model_selection_keyboard_with_models(
        &snapshot,
        false,
        "gemini",
        ModelRequestCapabilities::default(),
        false,
    );

    let callbacks = keyboard
        .inline_keyboard
        .iter()
        .flatten()
        .filter_map(|button| match &button.kind {
            InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert!(!callbacks
        .iter()
        .any(|callback| *callback == format!("{}{}", MODEL_CALLBACK_PREFIX, MODEL_GEMINI)));
}

#[test]
fn video_selection_includes_only_video_capable_ready_models() {
    let mut video_model = model(ThirdPartyProvider::Nvidia, "Video Qwen", "qwen-video");
    video_model.video = true;
    let text_model = model(ThirdPartyProvider::Nvidia, "Text Qwen", "qwen-text");
    let mut unavailable_video = model(
        ThirdPartyProvider::OpenRouter,
        "Unavailable Video",
        "or-video",
    );
    unavailable_video.video = true;
    let models = vec![video_model, text_model, unavailable_video];

    let snapshot = snapshot_of(models, &[ThirdPartyProvider::Nvidia]);
    let keyboard = create_model_selection_keyboard_with_models(
        &snapshot,
        false,
        "gemini",
        media_request(false, true, false),
        false,
    );
    let callbacks = keyboard
        .inline_keyboard
        .iter()
        .flatten()
        .filter_map(|button| match &button.kind {
            InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(callbacks, vec!["model_select:nvidia:qwen-video"]);
}

#[test]
fn video_default_prefers_the_configured_model_then_gemini_then_a_ready_video_model() {
    let codex = model(ThirdPartyProvider::OpenAICodex, "Codex", "selected");
    let mut unavailable = model(ThirdPartyProvider::OpenRouter, "Unavailable", "video");
    unavailable.video = true;
    let mut video = model(ThirdPartyProvider::Nvidia, "Video model", "video");
    video.video = true;
    let snapshot = snapshot_of(
        vec![codex, unavailable, video],
        &[ThirdPartyProvider::OpenAICodex, ThirdPartyProvider::Nvidia],
    );
    let request = ModelRequestCapabilities {
        require_tools: true,
        ..media_request(false, true, false)
    };

    for (default, gemini_available, expected) in [
        ("openai-codex:selected", true, MODEL_GEMINI),
        ("openai-codex:selected", false, "nvidia:video"),
        ("nvidia:video", true, "nvidia:video"),
    ] {
        let configured_default = resolve_default_text_model_with_models(
            default,
            &snapshot.models,
            &snapshot.ready_providers,
            gemini_available,
            request,
        )
        .map_err(anyhow::Error::msg);
        if default == "openai-codex:selected" {
            assert!(configured_default
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("unsupported for this request"));
        }
        let resolved = qa_default_model_or_video_fallback(
            configured_default,
            &snapshot,
            gemini_available,
            request,
        )
        .unwrap();
        assert_eq!(resolved, expected);
    }
}

#[test]
fn qa_video_fallback_requires_a_compatible_model_and_preserves_other_default_errors() {
    let mut video = model(ThirdPartyProvider::Nvidia, "Video model", "video");
    video.video = true;
    let snapshot = snapshot_of(vec![video], &[ThirdPartyProvider::Nvidia]);
    let video_with_image = media_request(true, true, false);
    let result = qa_default_model_or_video_fallback(
        Err(anyhow::anyhow!("configured model is unavailable")),
        &snapshot,
        false,
        video_with_image,
    );
    assert_eq!(
        result.unwrap_err().to_string(),
        NO_VIDEO_CAPABLE_MODEL_MESSAGE
    );

    let result = qa_default_model_or_video_fallback(
        Err(anyhow::anyhow!("configured model is unavailable")),
        &snapshot,
        true,
        ModelRequestCapabilities::default(),
    );
    assert_eq!(
        result.unwrap_err().to_string(),
        "configured model is unavailable"
    );
}

#[test]
fn model_selection_keyboard_compacts_long_third_party_model_callbacks() {
    let long_model = model(
        ThirdPartyProvider::Nvidia,
        "NVIDIA Nemotron 3 Nano Omni",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    );
    let models = vec![long_model.clone()];

    let snapshot = snapshot_of(models.clone(), &[ThirdPartyProvider::Nvidia]);
    let keyboard = create_model_selection_keyboard_with_models(
        &snapshot,
        false,
        &long_model.id,
        ModelRequestCapabilities::default(),
        false,
    );
    let callbacks = keyboard
        .inline_keyboard
        .iter()
        .flatten()
        .filter_map(|button| match &button.kind {
            InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(callbacks.len(), 1);
    let callback = callbacks[0];
    assert!(callback.len() <= TELEGRAM_CALLBACK_DATA_LIMIT);
    assert!(callback.starts_with("model_select:m:"));
    assert!(!callback.contains(long_model.model.as_str()));

    let token = callback.trim_start_matches(MODEL_CALLBACK_PREFIX);
    assert_eq!(
        resolve_model_callback_token_with_models(token, &models).as_deref(),
        Some(long_model.id.as_str())
    );
}

#[test]
fn model_selection_keyboard_puts_default_third_party_model_first() {
    let openrouter = model(ThirdPartyProvider::OpenRouter, "OpenRouter Qwen", "or-qwen");
    let nvidia = model(ThirdPartyProvider::Nvidia, "NVIDIA Qwen", "nv-qwen");
    let models = vec![openrouter, nvidia];

    let snapshot = snapshot_of(
        models,
        &[ThirdPartyProvider::OpenRouter, ThirdPartyProvider::Nvidia],
    );
    let keyboard = create_model_selection_keyboard_with_models(
        &snapshot,
        true,
        "nvidia:nv-qwen",
        ModelRequestCapabilities::default(),
        false,
    );
    let callbacks = keyboard
        .inline_keyboard
        .iter()
        .flatten()
        .filter_map(|button| match &button.kind {
            InlineKeyboardButtonKind::CallbackData(data) => Some(data.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(
        callbacks.first().copied(),
        Some("model_select:nvidia:nv-qwen")
    );
    assert_eq!(
        callbacks,
        vec![
            "model_select:nvidia:nv-qwen",
            "model_select:gemini",
            "model_select:openrouter:or-qwen",
        ]
    );
}

#[test]
fn video_request_without_capable_model_uses_error_path_predicate() {
    assert!(!video_request_has_capable_model(false, false));
    assert!(video_request_has_capable_model(true, false));
    assert!(video_request_has_capable_model(false, true));
}

const YOUTUBE_QUERY: &str = "watch this https://www.youtube.com/watch?v=dQw4w9WgXcQ";
const YOUTUBE_URL: &str = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";

#[test]
fn youtube_query_is_text_when_gemini_is_disabled() {
    let input = prepare_qa_input(
        QaCommandMode::Standard,
        YOUTUBE_QUERY,
        None,
        &MediaSummary::default(),
        false,
    );

    assert_eq!(input.question, YOUTUBE_QUERY);
    assert!(input.gemini_youtube.is_none());
}

#[test]
fn youtube_query_keeps_its_link_and_prepares_a_gemini_variant_in_every_mode() {
    for mode in [
        QaCommandMode::Standard,
        QaCommandMode::Quick,
        QaCommandMode::ChatContext,
    ] {
        let input = prepare_qa_input(mode, YOUTUBE_QUERY, None, &MediaSummary::default(), true);

        assert_eq!(input.question, YOUTUBE_QUERY, "{mode:?}");
        assert_eq!(
            input.gemini_youtube,
            Some(GeminiYoutubeInput {
                query: "watch this YouTube_dQw4w9WgXcQ".to_string(),
                urls: vec![YOUTUBE_URL.to_string()],
            }),
            "{mode:?}"
        );
    }
}

#[test]
fn query_without_youtube_links_has_no_gemini_variant() {
    let input = prepare_qa_input(
        QaCommandMode::Standard,
        "plain question",
        None,
        &MediaSummary::default(),
        true,
    );

    assert!(input.gemini_youtube.is_none());
}

fn youtube_pending_request() -> PendingQRequest {
    let mut request = pending_q_request(1, 0);
    request.query = YOUTUBE_QUERY.to_string();
    request.gemini_youtube = Some(GeminiYoutubeInput {
        query: "watch this YouTube_dQw4w9WgXcQ".to_string(),
        urls: vec![YOUTUBE_URL.to_string()],
    });
    request
}

#[test]
fn gemini_reads_youtube_links_as_video_inputs() {
    let mut request = youtube_pending_request();

    apply_youtube_inputs_for_model(&mut request, &QaModel::Gemini);

    assert_eq!(request.query, "watch this YouTube_dQw4w9WgXcQ");
    assert_eq!(request.enrichment.youtube_urls, vec![YOUTUBE_URL]);
    assert!(request.gemini_youtube.is_none());
}

#[test]
fn third_party_model_reads_the_original_youtube_link() {
    let mut request = youtube_pending_request();
    let codex = QaModel::ThirdParty {
        config: model(ThirdPartyProvider::OpenAICodex, "Codex", "selected"),
        explicit_codex: None,
    };

    apply_youtube_inputs_for_model(&mut request, &codex);

    assert_eq!(request.query, YOUTUBE_QUERY);
    assert!(request.enrichment.youtube_urls.is_empty());
    assert!(request.gemini_youtube.is_none());
}

#[test]
fn request_rerun_on_gemini_gets_its_youtube_links_back_as_video_inputs() {
    let mut request = youtube_pending_request();
    let saved = request.gemini_youtube.clone();
    let codex = QaModel::ThirdParty {
        config: model(ThirdPartyProvider::OpenAICodex, "Codex", "selected"),
        explicit_codex: None,
    };
    apply_youtube_inputs_for_model(&mut request, &codex);

    super::process::retarget_request(&mut request, saved, &QaModel::Gemini);

    assert_eq!(request.query, "watch this YouTube_dQw4w9WgXcQ");
    assert_eq!(request.enrichment.youtube_urls, vec![YOUTUBE_URL]);
}

#[test]
fn request_rerun_on_a_third_party_model_keeps_the_links_in_its_text() {
    let mut request = youtube_pending_request();
    let saved = request.gemini_youtube.clone();
    let codex = QaModel::ThirdParty {
        config: model(ThirdPartyProvider::OpenAICodex, "Codex", "selected"),
        explicit_codex: None,
    };
    let other = QaModel::ThirdParty {
        config: model(ThirdPartyProvider::OpenRouter, "Other", "openrouter/other"),
        explicit_codex: None,
    };
    apply_youtube_inputs_for_model(&mut request, &codex);

    super::process::retarget_request(&mut request, saved, &other);

    assert_eq!(request.query, YOUTUBE_QUERY);
    assert!(request.enrichment.youtube_urls.is_empty());
}

#[test]
fn only_gemini_reports_youtube_videos_in_its_progress_message() {
    let request = youtube_pending_request();
    let codex = QaModel::ThirdParty {
        config: model(ThirdPartyProvider::OpenAICodex, "Codex", "selected"),
        explicit_codex: None,
    };

    assert_eq!(
        youtube_video_count_for_model(request.gemini_youtube.as_ref(), &QaModel::Gemini),
        1
    );
    assert_eq!(
        youtube_video_count_for_model(request.gemini_youtube.as_ref(), &codex),
        0
    );
    assert_eq!(youtube_video_count_for_model(None, &QaModel::Gemini), 0);
}

#[test]
fn chat_search_mode_requires_custom_tools() {
    assert!(QaCommandMode::ChatSearch.requires_custom_tools());
    assert_eq!(qa_mode_label(QaCommandMode::ChatSearch), "chat_search");
}

#[test]
fn chat_search_selection_accepts_wrapped_json() {
    let selection = parse_chat_search_selection(
        "```json\n{\"selected_message_ids\":[42,43],\"note\":\"two hits\"}\n```",
    )
    .expect("wrapped JSON should parse");

    assert_eq!(selection.selected_message_ids, vec![42, 43]);
    assert_eq!(selection.note.as_deref(), Some("two hits"));
}

fn selected_record(slug: &str) -> crate::llm::runtime_models::CodexSelectedModelRecord {
    crate::llm::runtime_models::CodexSelectedModelRecord {
        metadata_version: crate::llm::runtime_models::CODEX_SELECTED_MODEL_METADATA_VERSION,
        account_id: Some("acct-1".to_string()),
        slug: slug.to_string(),
        display_name: slug.to_uppercase(),
        description: None,
        input_modalities: vec!["text".to_string()],
        priority: 1,
        etag: None,
        default_reasoning_level: Some("medium".to_string()),
        multi_agent_reasoning_effort: None,
        supported_reasoning_levels: vec![crate::llm::openai_codex::CodexReasoningEffortOption {
            effort: "medium".to_string(),
            description: "Medium effort".to_string(),
        }],
        selected_reasoning_level: None,
        web_search_tool_type: crate::llm::openai_codex::CodexWebSearchToolType::Text,
        supports_search_tool: true,
        use_responses_lite: true,
        fetched_at: chrono::Utc::now(),
    }
}

#[test]
fn model_catalog_snapshot_resolves_codex_aliases() {
    let selected = model(ThirdPartyProvider::OpenAICodex, "GPT-5.4 Codex", "selected");
    let openrouter = model(ThirdPartyProvider::OpenRouter, "OpenRouter Qwen", "or-qwen");
    let snapshot = ModelCatalogSnapshot {
        models: vec![selected.clone(), openrouter.clone()],
        ready_providers: vec![ThirdPartyProvider::OpenAICodex],
        codex_record: Some(selected_record("gpt-5.4")),
        codex_quota_until: None,
    };

    assert_eq!(snapshot.count(), 2);
    assert_eq!(
        snapshot
            .config(&openrouter.id)
            .map(|config| config.id.as_str()),
        Some(openrouter.id.as_str())
    );
    // The bare alias and the slug the selected record names both land on the
    // single selected-model entry.
    assert_eq!(
        snapshot
            .config("openai-codex")
            .map(|config| config.id.as_str()),
        Some(selected.id.as_str())
    );
    assert_eq!(
        snapshot
            .config("openai-codex:gpt-5.4")
            .map(|config| config.id.as_str()),
        Some(selected.id.as_str())
    );
    assert!(snapshot.config("openai-codex:gpt-9").is_none());
    assert!(snapshot.config("nvidia:missing").is_none());
}

#[test]
fn qa_model_resolve_keeps_the_explicit_codex_model_and_rejects_a_changed_one() {
    let config = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-5.6-Terra",
        "gpt-5.6-terra",
    );
    let prepared = PreparedQuickTextModel {
        model_id: config.id.clone(),
        explicit_codex: Some(ResolvedExplicitCodexModel {
            config: config.clone(),
            record: selected_record("gpt-5.6-terra"),
        }),
    };
    // A runtime reload dropped the explicit slug from the catalog; the prepared
    // model still carries it.
    let snapshot = ModelCatalogSnapshot {
        models: Vec::new(),
        ready_providers: Vec::new(),
        codex_record: None,
        codex_quota_until: None,
    };

    let resolved = QaModel::resolve(&config.id, &snapshot, Some(&prepared))
        .expect("the prepared explicit Codex model resolves without the catalog");
    assert_eq!(resolved.model_id(), config.id);
    assert!(resolved.supports_tools());
    assert_eq!(resolved.provider_label(), "OpenAI Codex");
    assert_eq!(
        resolved.result_display_name(&snapshot, QaCommandMode::Quick, None),
        "gpt-5.6-terra medium"
    );

    // The selection changed under us, or the model is simply not in the catalog.
    assert!(QaModel::resolve("openai-codex:other", &snapshot, Some(&prepared)).is_err());
    assert!(QaModel::resolve("nvidia:missing", &snapshot, None).is_err());
    assert!(matches!(
        QaModel::resolve(MODEL_GEMINI, &snapshot, None),
        Ok(QaModel::Gemini)
    ));
}

#[test]
fn audio_capable_codex_model_supports_qa_selection_quick_mode_and_quota_stand_in() {
    let mut astra_selected = model(ThirdPartyProvider::OpenAICodex, "GPT-6.3-Astra", "selected");
    astra_selected.model = "gpt-6.3-astra".to_string();
    astra_selected.audio = true;
    let snapshot = snapshot_of(vec![astra_selected], &[ThirdPartyProvider::OpenAICodex]);
    let audio_request = media_request(false, false, true);

    assert_eq!(
        selectable_model_ids_for_request_with_models(&snapshot, true, audio_request),
        vec![
            MODEL_GEMINI.to_string(),
            "openai-codex:selected".to_string(),
        ]
    );

    let mut quick_astra = model(
        ThirdPartyProvider::OpenAICodex,
        "GPT-6.3-Astra",
        "gpt-6.3-astra",
    );
    quick_astra.audio = true;
    let mut record = selected_record("gpt-6.3-astra");
    record.input_modalities = vec!["text".to_string(), "image".to_string(), "audio".to_string()];
    let prepared = resolve_prepared_quick_text_model_with_models(
        "openai-codex:gpt-6.3-astra",
        "openai-codex",
        &snapshot.models,
        &snapshot.ready_providers,
        true,
        audio_request,
        Some(ResolvedExplicitCodexModel {
            config: quick_astra,
            record,
        }),
        ExplicitCodexReadiness {
            enabled: true,
            auth_ready: true,
            current_account_id: Some("acct-1"),
            quota_hold: false,
        },
    )
    .expect("audio-capable explicit Codex quick model resolves for audio requests");
    assert_eq!(prepared.model_id, "openai-codex:gpt-6.3-astra");

    let stand_in = crate::llm::text_model::resolve_default_text_model_during_quota_hold(
        "openai-codex",
        &snapshot.models,
        &[],
        true,
        audio_request,
    )
    .expect("Gemini stands in for audio requests during a Codex quota hold");
    assert_eq!(stand_in, MODEL_GEMINI);
}
