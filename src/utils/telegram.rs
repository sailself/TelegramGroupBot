use std::future::IntoFuture;
use std::io::Write as _;
use std::time::Duration;

use anyhow::Result;
use teloxide::prelude::*;
use teloxide::types::{
    ChatAction, InlineKeyboardMarkup, MessageEntityRef, MessageId, ParseMode, ReplyParameters,
};
use teloxide::RequestError;
use tokio::task::JoinHandle;
use tracing::warn;

pub(crate) mod polling;
pub(crate) mod rich_message;

const CHAT_ACTION_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(4);

/// How many times a Telegram request is attempted before its error is
/// returned to the caller.
const TELEGRAM_RETRY_ATTEMPTS: usize = 3;
const TELEGRAM_RETRY_INITIAL_BACKOFF: Duration = Duration::from_millis(1_500);

/// Whether a Telegram request failure is transient and worth retrying.
/// API rejections (bad markup, unmodified message, missing rights) are
/// permanent and must surface immediately.
fn telegram_error_is_retryable(err: &RequestError) -> bool {
    matches!(
        err,
        RequestError::Network(_) | RequestError::RetryAfter(_) | RequestError::Io(_)
    )
}

/// Run a Telegram request built by `make_request`, retrying transient
/// failures up to [`TELEGRAM_RETRY_ATTEMPTS`] times. Flood-control errors
/// wait the server-specified interval; other transient errors back off
/// exponentially from 1.5s. Permanent errors are returned at once.
pub async fn retry_telegram<T, R, F>(op_name: &str, make_request: F) -> Result<T, RequestError>
where
    F: FnMut() -> R,
    R: IntoFuture<Output = Result<T, RequestError>>,
{
    retry_when(op_name, make_request, telegram_error_is_retryable).await
}

/// A confirmed flood-control rejection is safe to retry even when a lost
/// response could otherwise duplicate a message or poll.
pub(crate) async fn retry_after_only<T, R, F>(
    op_name: &str,
    make_request: F,
) -> Result<T, RequestError>
where
    F: FnMut() -> R,
    R: IntoFuture<Output = Result<T, RequestError>>,
{
    retry_when(op_name, make_request, |error| {
        matches!(error, RequestError::RetryAfter(_))
    })
    .await
}

async fn retry_when<T, R, F>(
    op_name: &str,
    mut make_request: F,
    retry: impl Fn(&RequestError) -> bool,
) -> Result<T, RequestError>
where
    F: FnMut() -> R,
    R: IntoFuture<Output = Result<T, RequestError>>,
{
    let mut delay = TELEGRAM_RETRY_INITIAL_BACKOFF;
    let mut attempt = 0;
    loop {
        attempt += 1;
        match make_request().await {
            Ok(value) => return Ok(value),
            Err(err) => {
                if !retry(&err) || attempt >= TELEGRAM_RETRY_ATTEMPTS {
                    return Err(err);
                }
                warn!("{op_name} attempt {attempt} failed: {err}");
                if let RequestError::RetryAfter(wait) = err {
                    tokio::time::sleep(wait.duration()).await;
                } else {
                    tokio::time::sleep(delay).await;
                    delay *= 2;
                }
            }
        }
    }
}

/// Recognize a whole leading flag even after a phone replaces two hyphens.
pub(crate) fn strip_flag<'a>(input: &'a str, flag: &str) -> Option<&'a str> {
    let input = input.trim();
    let option = input
        .strip_prefix("--")
        .or_else(|| input.strip_prefix(['—', '–']))?;
    let (name, rest) = option
        .split_once(char::is_whitespace)
        .unwrap_or((option, ""));
    name.eq_ignore_ascii_case(flag).then(|| rest.trim())
}

/// Generation succeeded, but Telegram did not confirm photo delivery.
#[derive(Debug, thiserror::Error)]
#[error("Generated image delivery failed after {delivered}/{total} images: {source}")]
pub(crate) struct ImageDeliveryError {
    #[source]
    pub source: RequestError,
    pub delivered: usize,
    pub total: usize,
}

impl ImageDeliveryError {
    fn user_message(&self) -> String {
        if self.delivered > 0 {
            return format!("Generated {} images; Telegram confirmed delivery of {}. Delivery of the remaining images failed.", self.total, self.delivered);
        }
        if telegram_error_is_retryable(&self.source) {
            "Your image was generated, but a network or temporary Telegram error prevented delivery after retries. Please try again later.".to_string()
        } else {
            "Your image was generated, but Telegram rejected its delivery. Please try again later."
                .to_string()
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("Generated video delivery failed: {source}")]
pub(crate) struct VideoDeliveryError {
    #[source]
    pub source: RequestError,
    pub file_name: Option<String>,
}

impl VideoDeliveryError {
    fn user_message(&self) -> String {
        let message = if telegram_error_is_retryable(&self.source) {
            "Your video was generated and saved locally, but a temporary Telegram error prevented delivery after retries."
        } else {
            "Your video was generated and saved locally, but Telegram rejected its delivery."
        };
        if let Some(file_name) = &self.file_name {
            format!(
                "{message}\n\nAsk my almighty master to fetch {file_name} for you if he pleases."
            )
        } else {
            message.to_owned()
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("GIF request failed: {0}")]
pub(crate) struct GifUserError(pub &'static str);

#[derive(Debug, thiserror::Error)]
#[error("GIF delivery failed: {0}")]
pub(crate) struct GifDeliveryError(pub RequestError);

#[derive(Debug, thiserror::Error)]
#[error("Answer delivery failed: {0}")]
pub(crate) struct AnswerDeliveryError(#[source] pub RequestError);

pub(crate) fn terminal_error_message(error: &anyhow::Error, failure_text: &str) -> (String, bool) {
    let mut partial_delivery = false;
    let text = if error.is::<crate::utils::timing::OperationDeadlineExceeded>() {
        "This request reached its time limit. Please try a smaller request.".to_string()
    } else if let Some(audio_error) = error.downcast_ref::<crate::llm::media::AudioInputError>() {
        audio_error.to_string()
    } else if let Some(gemini_error) =
        error.downcast_ref::<crate::llm::gemini::GeminiTextResponseError>()
    {
        gemini_error.user_message().to_string()
    } else if let Some(usage_limit) =
        error.downcast_ref::<crate::llm::codex_quota::CodexUsageLimitError>()
    {
        usage_limit.user_message()
    } else if let Some(delivery_error) = error.downcast_ref::<ImageDeliveryError>() {
        partial_delivery = delivery_error.delivered > 0;
        delivery_error.user_message()
    } else if let Some(gif_error) = error.downcast_ref::<GifUserError>() {
        gif_error.0.to_string()
    } else if error.is::<GifDeliveryError>() {
        "The GIF was generated, but Telegram did not confirm the update. It may already be visible; check the existing message before trying again.".to_string()
    } else if error.is::<AnswerDeliveryError>() {
        "The answer was generated, but Telegram did not confirm delivery. It may already be visible; check the chat before trying again.".to_string()
    } else if let Some(delivery_error) = error.downcast_ref::<VideoDeliveryError>() {
        delivery_error.user_message()
    } else if let Some(video_error) = error.downcast_ref::<crate::llm::VideoGenerationError>() {
        format!("Failed to generate your video: {}", video_error.0)
    } else if let Some(video_error) = error.downcast_ref::<crate::llm::vid2_video::Vid2Error>() {
        match video_error {
            crate::llm::vid2_video::Vid2Error::Timeout => {
                "Video generation reached its time limit. The server job may still be running."
                    .to_string()
            }
            crate::llm::vid2_video::Vid2Error::Generation(detail) => {
                format!("Failed to generate your video: {detail}.")
            }
        }
    } else {
        failure_text.to_string()
    };
    (text, partial_delivery)
}

/// Every post-status operation either completes normally or attempts a terminal
/// edit. A failed edit must never replace the error that caused the command to fail.
pub async fn run_with_status_message<T>(
    bot: &Bot,
    chat_id: ChatId,
    message_id: MessageId,
    failure_text: &str,
    work: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    run_with_status_report(work, |error| {
        let (text, partial_delivery) = terminal_error_message(error, failure_text);
        async move {
            let reported = retry_telegram("terminal command status", || {
                bot.edit_message_text(chat_id, message_id)
                    .text(text.clone())
            })
            .await;
            if let Err(report_error) = reported {
                if partial_delivery {
                    send_message_with_retry(bot, chat_id, &text, Some(message_id)).await?;
                } else {
                    return Err(report_error.into());
                }
            }
            Ok(())
        }
    })
    .await
}

async fn run_with_status_report<T, R>(
    work: impl std::future::Future<Output = Result<T>>,
    report: impl FnOnce(&anyhow::Error) -> R,
) -> Result<T>
where
    R: std::future::Future<Output = Result<()>>,
{
    match work.await {
        Ok(value) => Ok(value),
        Err(error) => {
            if let Err(report_error) = report(&error).await {
                warn!("Failed to report terminal command status: {report_error}");
            }
            Err(error)
        }
    }
}

pub struct ChatActionHeartbeat {
    task_handle: Option<JoinHandle<()>>,
}

impl Drop for ChatActionHeartbeat {
    fn drop(&mut self) {
        if let Some(handle) = self.task_handle.take() {
            handle.abort();
        }
    }
}

pub fn start_chat_action_heartbeat(
    bot: Bot,
    chat_id: ChatId,
    action: ChatAction,
) -> ChatActionHeartbeat {
    let task_handle = tokio::spawn(async move {
        loop {
            let sleep_for = match bot.send_chat_action(chat_id, action).await {
                Ok(_) => CHAT_ACTION_HEARTBEAT_INTERVAL,
                Err(RequestError::RetryAfter(wait)) => {
                    warn!("send_chat_action hit flood control; backing off {wait:?}");
                    wait.duration().max(CHAT_ACTION_HEARTBEAT_INTERVAL)
                }
                Err(err) => {
                    warn!("send_chat_action failed: {err}");
                    CHAT_ACTION_HEARTBEAT_INTERVAL
                }
            };
            tokio::time::sleep(sleep_for).await;
        }
    });

    ChatActionHeartbeat {
        task_handle: Some(task_handle),
    }
}

fn normalize_supergroup_chat_id_for_link(chat_id: i64) -> Option<u64> {
    if chat_id >= -100 {
        return None;
    }
    // Supergroup IDs are `-100<positive_id>`. Check decimal prefix without allocating.
    let abs = chat_id.unsigned_abs();
    let mut digits = [0u8; 20];
    let mut buf = &mut digits[..];
    let _ = write!(buf, "{abs}");
    let written = 20 - buf.len();
    let s = std::str::from_utf8(&digits[..written]).ok()?;
    let stripped = s.strip_prefix("100")?;
    if stripped.is_empty() {
        None
    } else {
        stripped.parse().ok()
    }
}

pub fn build_message_link(chat_id: i64, message_id: i64) -> Option<String> {
    if let Some(normalized_chat_id) = normalize_supergroup_chat_id_for_link(chat_id) {
        return Some(format!(
            "https://t.me/c/{}/{}",
            normalized_chat_id, message_id
        ));
    }

    if chat_id > 0 {
        return Some(format!(
            "tg://openmessage?user_id={}&message_id={}",
            chat_id, message_id
        ));
    }

    None
}

pub(crate) fn strip_command_prefix(text: &str, command_prefix: &str) -> String {
    let Some(stripped) = text.strip_prefix(command_prefix) else {
        return text.to_string();
    };
    // Telegram appends `@botname` to the command when it is addressed to a
    // specific bot (`/img@MyBot ...`); that mention is not part of the prompt.
    let stripped = match stripped.strip_prefix('@') {
        Some(after_at) => {
            after_at.trim_start_matches(|c: char| c.is_ascii_alphanumeric() || c == '_')
        }
        None => stripped,
    };
    stripped.trim().to_string()
}

pub(crate) fn message_entities_for_text(message: &Message) -> Option<Vec<MessageEntityRef<'_>>> {
    if message.text().is_some() {
        message.parse_entities()
    } else {
        message.parse_caption_entities()
    }
}

pub(crate) fn message_text_or_caption(message: &Message) -> Option<&str> {
    message.text().or_else(|| message.caption())
}

pub(crate) async fn send_message_with_retry(
    bot: &Bot,
    chat_id: ChatId,
    text: &str,
    reply_to: Option<MessageId>,
) -> Result<Message> {
    send_message_with_retry_parse_mode(bot, chat_id, text, reply_to, None).await
}

pub(crate) async fn send_message_with_retry_parse_mode(
    bot: &Bot,
    chat_id: ChatId,
    text: &str,
    reply_to: Option<MessageId>,
    parse_mode: Option<ParseMode>,
) -> Result<Message> {
    reply_with_retry(bot, chat_id, text, reply_to, parse_mode, None).await
}

pub(crate) async fn edit_message_text_with_retry(
    bot: &Bot,
    chat_id: ChatId,
    message_id: MessageId,
    text: &str,
) -> Result<()> {
    retry_telegram("edit_message_text", || {
        bot.edit_message_text(chat_id, message_id)
            .text(text.to_string())
    })
    .await?;
    Ok(())
}

/// Like [`send_message_with_retry_parse_mode`] but also supports an inline
/// keyboard reply markup; used by the interactive `/q` flows that attach
/// model-selection buttons.
pub(crate) async fn reply_with_retry(
    bot: &Bot,
    chat_id: ChatId,
    text: &str,
    reply_to: Option<MessageId>,
    parse_mode: Option<ParseMode>,
    reply_markup: Option<InlineKeyboardMarkup>,
) -> Result<Message> {
    retry_telegram("send_message", || {
        let mut request = bot.send_message(chat_id, text.to_string());
        if let Some(reply_to) = reply_to {
            request = request.reply_parameters(ReplyParameters::new(reply_to));
        }
        if let Some(mode) = parse_mode {
            request = request.parse_mode(mode);
        }
        if let Some(markup) = reply_markup.clone() {
            request = request.reply_markup(markup);
        }
        request
    })
    .await
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use teloxide::types::Seconds;
    use teloxide::{ApiError, RequestError};

    use super::*;

    fn io_error() -> RequestError {
        RequestError::Io(Arc::new(io::Error::new(
            io::ErrorKind::ConnectionReset,
            "reset",
        )))
    }

    #[test]
    fn image_delivery_errors_report_generation_success_and_keep_the_cause() {
        let error = anyhow::Error::new(ImageDeliveryError {
            source: io_error(),
            delivered: 0,
            total: 1,
        })
        .context("photo upload");
        let delivery = error.downcast_ref::<ImageDeliveryError>().unwrap();
        assert!(delivery.user_message().contains("image was generated"));
        assert!(delivery.user_message().contains("after retries"));
        assert!(matches!(delivery.source, RequestError::Io(_)));
        let rejected = ImageDeliveryError {
            source: RequestError::Api(ApiError::MessageNotModified),
            delivered: 0,
            total: 1,
        };
        assert!(rejected.user_message().contains("Telegram rejected"));
        assert!(!rejected.user_message().contains("after retries"));
    }

    #[tokio::test(start_paused = true)]
    async fn retry_telegram_retries_transient_errors_and_returns_the_first_success() {
        let calls = AtomicUsize::new(0);
        let result = retry_telegram("send_message", || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(if attempt < 2 { Err(io_error()) } else { Ok(42) })
        })
        .await;

        assert_eq!(result.unwrap(), 42);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn retry_telegram_returns_permanent_errors_without_retrying() {
        let calls = AtomicUsize::new(0);
        let result: Result<(), RequestError> = retry_telegram("edit_message_text", || {
            calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Err(RequestError::Api(ApiError::MessageNotModified)))
        })
        .await;

        assert!(matches!(
            result,
            Err(RequestError::Api(ApiError::MessageNotModified))
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn retry_telegram_gives_up_after_the_attempt_budget() {
        let calls = AtomicUsize::new(0);
        let result: Result<(), RequestError> = retry_telegram("send_video", || {
            calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Err(io_error()))
        })
        .await;

        assert!(matches!(result, Err(RequestError::Io(_))));
        assert_eq!(calls.load(Ordering::SeqCst), TELEGRAM_RETRY_ATTEMPTS);
    }

    #[tokio::test(start_paused = true)]
    async fn confirmed_flood_control_retries_but_ambiguous_send_stops() {
        let calls = AtomicUsize::new(0);
        let result = retry_after_only("send", || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Err::<(), _>(if attempt == 0 {
                RequestError::RetryAfter(Seconds::from_seconds(2))
            } else {
                RequestError::Io(io::Error::other("lost response").into())
            }))
        })
        .await;
        assert!(matches!(result, Err(RequestError::Io(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn phone_dashes_and_whole_flag_names() {
        for flag in ["--live", "  —LIVE  ", "–Live"] {
            assert_eq!(strip_flag(flag, "live"), Some(""));
        }
        assert_eq!(strip_flag("—Ranked  3  ", "ranked"), Some("3"));
        assert_eq!(strip_flag("--livestream", "live"), None);
    }

    #[tokio::test(start_paused = true)]
    async fn retry_telegram_waits_out_flood_control_before_retrying() {
        let started = tokio::time::Instant::now();
        let calls = AtomicUsize::new(0);
        let result = retry_telegram("send_message", || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(if attempt == 0 {
                Err(RequestError::RetryAfter(Seconds::from_seconds(7)))
            } else {
                Ok(())
            })
        })
        .await;

        assert!(result.is_ok());
        assert!(started.elapsed() >= Duration::from_secs(7));
    }

    #[test]
    fn normalizes_supergroup_chat_ids_for_links() {
        assert_eq!(
            normalize_supergroup_chat_id_for_link(-1001374348669),
            Some(1374348669)
        );
        assert_eq!(
            build_message_link(-1001374348669, 2229136),
            Some("https://t.me/c/1374348669/2229136".to_string())
        );
    }

    #[test]
    fn rejects_non_supergroup_chat_ids_for_links() {
        assert_eq!(normalize_supergroup_chat_id_for_link(-4679676827), None);
        assert_eq!(build_message_link(-4679676827, 42), None);
    }

    #[test]
    fn builds_private_chat_deep_links_for_user_chats() {
        assert_eq!(
            build_message_link(351987360, 42),
            Some("tg://openmessage?user_id=351987360&message_id=42".to_string())
        );
    }

    #[test]
    fn strip_command_prefix_removes_command_and_attached_bot_mention() {
        assert_eq!(strip_command_prefix("/img a cat", "/img"), "a cat");
        assert_eq!(strip_command_prefix("/img@MyBot a cat", "/img"), "a cat");
        assert_eq!(strip_command_prefix("/image@My_Bot2", "/image"), "");
    }

    #[test]
    fn strip_command_prefix_keeps_mentions_inside_the_prompt() {
        assert_eq!(
            strip_command_prefix("/img @alice as a knight", "/img"),
            "@alice as a knight"
        );
        assert_eq!(strip_command_prefix("draw a cat", "/img"), "draw a cat");
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;
    #[tokio::test]
    async fn gemini_incomplete_status_preserves_typed_error_through_context() {
        use crate::llm::gemini::GeminiTextResponseError;
        use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

        for reason in ["MAX_TOKENS", "CONTINUATION"] {
            let error = GeminiTextResponseError::Incomplete { reason };
            let server = TestServer::new(vec![ExpectedRequest::new(
                "POST", "/bot123:test/EditMessageText",
                response_with_status(200, br#"{"ok":true,"result":{"message_id":9,"date":0,"chat":{"id":1,"type":"private"}}}"#.to_vec()),
            ).with_body_fragment(error.user_message().as_bytes())]);
            let bot = Bot::new("123:test").set_api_url(server.base_url());
            let wrapped = anyhow::Error::new(error).context("Gemini fallback failed");
            let result =
                run_with_status_message(&bot, ChatId(1), MessageId(9), "generic failure", async {
                    Err::<(), _>(wrapped)
                })
                .await;
            assert_eq!(
                result
                    .unwrap_err()
                    .downcast_ref::<GeminiTextResponseError>(),
                Some(&error)
            );
            server.join().unwrap();
        }
    }

    #[tokio::test]
    async fn codex_usage_limit_status_says_when_codex_is_back() {
        use crate::llm::codex_quota::CodexUsageLimitError;
        use crate::test_support::{response_with_status, ExpectedRequest, TestServer};

        let error = CodexUsageLimitError {
            until: crate::utils::timing::now_unix_seconds() + 2 * 3_600 + 30 * 60 + 30,
        };
        let server = TestServer::new(vec![ExpectedRequest::new(
            "POST", "/bot123:test/EditMessageText",
            response_with_status(200, br#"{"ok":true,"result":{"message_id":9,"date":0,"chat":{"id":1,"type":"private"}}}"#.to_vec()),
        ).with_body_fragment(b"Codex has reached its usage limit and should be back in about 2h 30m")]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let wrapped = anyhow::Error::new(error).context("tool loop failed");
        let result =
            run_with_status_message(&bot, ChatId(1), MessageId(9), "generic failure", async {
                Err::<(), _>(wrapped)
            })
            .await;
        assert_eq!(
            result.unwrap_err().downcast_ref::<CodexUsageLimitError>(),
            Some(&error)
        );
        server.join().unwrap();
    }

    #[tokio::test]
    async fn status_failure_is_reported_once_and_preserves_original_error() {
        let mut reports = 0;
        let result: Result<()> =
            run_with_status_report(async { Err(anyhow::anyhow!("original failure")) }, |_| {
                reports += 1;
                async { Err(anyhow::anyhow!("edit failed")) }
            })
            .await;
        assert_eq!(reports, 1);
        assert_eq!(result.unwrap_err().to_string(), "original failure");
    }
    #[tokio::test]
    async fn successful_command_does_not_report_an_error() {
        let result =
            run_with_status_report(async { Ok(42) }, |_| async { panic!("unexpected report") })
                .await
                .unwrap();
        assert_eq!(result, 42);
    }

    #[tokio::test]
    async fn video_status_distinguishes_generation_timeout_and_delivery_failures() {
        use crate::llm::vid2_video::Vid2Error;
        use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
        let cases: [(anyhow::Error, &str); 5] = [
            (
                Vid2Error::Generation("first frame download failed".into()).into(),
                "Failed to generate your video: first frame download failed.",
            ),
            (
                Vid2Error::Timeout.into(),
                "Video generation reached its time limit. The server job may still be running.",
            ),
            (
                VideoDeliveryError {
                    source: RequestError::Api(teloxide::ApiError::MessageNotModified),
                    file_name: None,
                }
                .into(),
                "Your video was generated and saved locally, but Telegram rejected its delivery.",
            ),
            (
                VideoDeliveryError {
                    source: RequestError::RetryAfter(teloxide::types::Seconds::from_seconds(0)),
                    file_name: Some("vid2_saved.mp4".into()),
                }
                .into(),
                "Your video was generated and saved locally, but a temporary Telegram error prevented delivery after retries.\n\nAsk my almighty master to fetch vid2_saved.mp4 for you if he pleases.",
            ),
            (
                crate::llm::VideoGenerationError(
                    "Exactly one input video is required for edit task.".into(),
                )
                .into(),
                "Failed to generate your video: Exactly one input video is required for edit task.",
            ),
        ];
        for (error, expected_text) in cases {
            let expected_field = format!("name=\"text\"\r\n\r\n{expected_text}\r\n");
            let server = TestServer::new(vec![ExpectedRequest::new(
                "POST", "/bot123:test/EditMessageText",
                response_with_status(200, br#"{"ok":true,"result":{"message_id":9,"date":0,"chat":{"id":1,"type":"private"}}}"#.to_vec()),
            ).with_body_fragment(expected_field.as_bytes())]);
            let bot = Bot::new("123:test").set_api_url(server.base_url());
            let original = error.to_string();
            let result =
                run_with_status_message(&bot, ChatId(1), MessageId(9), "generic failure", async {
                    Err::<(), _>(error)
                })
                .await;
            assert_eq!(result.unwrap_err().to_string(), original);
            server.join().unwrap();
        }
    }
}

#[cfg(test)]
mod permit_tests {
    use super::*;
    #[tokio::test]
    async fn work_permit_is_released_before_status_reporting() {
        let semaphore = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let permit = semaphore.clone().acquire_owned().await.unwrap();
        let result: Result<()> = run_with_status_report(
            async move {
                let _permit = permit;
                Err(crate::utils::timing::OperationDeadlineExceeded.into())
            },
            |error| {
                assert!(error.is::<crate::utils::timing::OperationDeadlineExceeded>());
                assert_eq!(semaphore.available_permits(), 1);
                async { Ok(()) }
            },
        )
        .await;
        assert!(result.is_err());
    }
}
