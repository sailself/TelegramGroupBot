//! Local conversion of a Telegram Live Photo's motion video into a looping GIF.

use std::io::ErrorKind;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};
use teloxide::prelude::*;
use teloxide::types::{InputFile, InputMedia, InputMediaAnimation, LivePhoto, ReplyParameters};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::time::timeout;

use crate::handlers::media::get_file_url;
use crate::llm::media::download_media_limited;
use crate::state::AppState;
use crate::utils::telegram::{
    retry_telegram, run_with_status_message, GifDeliveryError, GifUserError,
};

const INPUT_LIMIT: usize = 12 * 1024 * 1024;
const OUTPUT_LIMIT: usize = 8 * 1024 * 1024;
const STDERR_LIMIT: usize = 4 * 1024;
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
const CONVERSION_TIMEOUT: Duration = Duration::from_secs(20);
const CONVERT_FAILURE: &str =
    "Could not convert the Live Photo motion video. Try another Telegram Live Photo.";
const USAGE: &str =
    "Reply to a Telegram Live Photo with /gif --live, or use /gif --live as its caption.";

pub(super) async fn handle(
    bot: &Bot,
    state: &AppState,
    message: &Message,
    rest: &str,
) -> Result<()> {
    let reply = |text: &str, protect: bool| {
        let request = bot
            .send_message(message.chat.id, text)
            .reply_parameters(ReplyParameters::new(message.id).allow_sending_without_reply())
            .protect_content(protect);
        match message.thread_id.filter(|_| message.is_topic_message) {
            Some(thread) => request.message_thread_id(thread),
            None => request,
        }
    };
    let Some((source, live)) = live_photo_source(message).filter(|_| rest.is_empty()) else {
        reply(USAGE, false).await?;
        return Ok(());
    };
    if live
        .file_size
        .is_some_and(|bytes| bytes > INPUT_LIMIT as u64)
    {
        reply(
            "That Live Photo motion video exceeds the 12 MiB limit.",
            false,
        )
        .await?;
        return Ok(());
    }
    let status = reply(
        "Converting the Live Photo to a GIF…",
        source.has_protected_content() || message.has_protected_content(),
    )
    .await?;
    run_with_status_message(bot, message.chat.id, status.id, CONVERT_FAILURE, async {
        let gif = {
            let _permit = state.acquire_heavy_command_permit().await;
            let bytes = match timeout(DOWNLOAD_TIMEOUT, async {
                let url = get_file_url(bot, &live.file_id).await?;
                download_media_limited(&url, INPUT_LIMIT)
                    .await
                    .context("Live Photo download failed")
            })
            .await
            {
                Ok(Ok(bytes)) => bytes,
                Ok(Err(error)) => {
                    tracing::warn!("Live Photo download failed: {error}");
                    return Err(GifUserError(
                        "Could not download the Live Photo motion video within the 12 MiB limit.",
                    )
                    .into());
                }
                Err(_) => {
                    tracing::warn!("Live Photo download timed out");
                    return Err(GifUserError(
                        "Could not download the Live Photo motion video within the 12 MiB limit.",
                    )
                    .into());
                }
            };
            convert(&bytes).await?
        };
        let mut media = InputMediaAnimation::new(InputFile::memory(gif).file_name("live.gif"))
            .caption("Live Photo");
        if source.has_media_spoiler() {
            media = media.spoiler();
        }
        let media = InputMedia::Animation(media);
        match retry_telegram("edit Live Photo GIF", || {
            bot.edit_message_media(message.chat.id, status.id, media.clone())
        })
        .await
        {
            Ok(_) | Err(teloxide::RequestError::Api(teloxide::ApiError::MessageNotModified)) => {
                Ok(())
            }
            Err(error) => Err(GifDeliveryError(error).into()),
        }
    })
    .await
}

fn live_photo_source(message: &Message) -> Option<(&Message, &LivePhoto)> {
    if let Some(live) = message.live_photo() {
        return Some((message, live));
    }
    let reply = message
        .reply_to_message()
        .filter(|reply| reply.chat.id == message.chat.id)?;
    Some((reply, reply.live_photo()?))
}

fn ffmpeg(scratch: &Path) -> Command {
    let mut command = Command::new("ffmpeg");
    // Cache the bounded stdin in FFmpeg so it can seek back to a MOV sample
    // after reading a trailing moov atom. No user-supplied path reaches FFmpeg.
    command
        .current_dir(scratch)
        .env("TEMP", scratch)
        .env("TMP", scratch)
        .env("TMPDIR", scratch)
        .args([
            "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
            "-max_alloc", "67108864", "-filter_complex_threads", "1",
            "-protocol_whitelist", "cache,pipe",
            "-f", "mov", "-enable_drefs", "0", "-use_absolute_path", "0", "-read_ahead_limit", "-1",
            "-codec_whitelist", "h264,hevc,mpeg4",
            "-max_pixels", "10000000", "-threads", "1", "-t", "6", "-i", "cache:pipe:0",
            "-filter_complex",
            "[0:v:0]fps=12,scale='min(480,iw)':'min(480,ih)':force_original_aspect_ratio=decrease,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=diff_mode=rectangle[gif]",
            "-map", "[gif]", "-an", "-sn", "-dn", "-map_metadata", "-1",
            "-frames:v", "72", "-loop", "0", "-f", "gif", "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command
}

async fn convert(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.is_empty() || bytes.len() > INPUT_LIMIT {
        return Err(GifUserError(CONVERT_FAILURE).into());
    }
    // FFmpeg's cache protocol creates a file internally. A private directory
    // lets us remove it even when Windows cannot unlink an open cache file.
    let scratch = tempfile::Builder::new()
        .prefix("telegram-live-gif-")
        .tempdir()
        .map_err(|error| {
            tracing::warn!(kind = ?error.kind(), "Could not create Live Photo conversion directory");
            GifUserError("Could not create temporary storage for Live Photo conversion.")
        })?;
    let mut child = ffmpeg(scratch.path()).spawn().map_err(|error| {
        tracing::warn!(kind = ?error.kind(), "Could not start Live Photo converter");
        if error.kind() == ErrorKind::NotFound {
            GifUserError("Live Photo conversion needs FFmpeg installed on the bot host.")
        } else {
            GifUserError("Could not start FFmpeg for Live Photo conversion.")
        }
    })?;
    let mut stdin = child.stdin.take().context("Missing FFmpeg input pipe")?;
    let stdout = child.stdout.take().context("Missing FFmpeg output pipe")?;
    let mut stderr = child.stderr.take().context("Missing FFmpeg stderr pipe")?;
    let write_input = async move {
        // FFmpeg may finish with the first six seconds before reading all input.
        let written = stdin.write_all(bytes).await;
        drop(stdin);
        match written {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::BrokenPipe => Ok(()),
            Err(error) => Err(error.into()),
        }
    };
    let mut stderr_bytes = Vec::new();
    let drain_stderr = async {
        let mut buf = [0u8; 1024];
        loop {
            match stderr.read(&mut buf).await {
                Ok(0) | Err(_) => break Ok::<(), anyhow::Error>(()),
                Ok(n) => {
                    let remaining = STDERR_LIMIT.saturating_sub(stderr_bytes.len());
                    if remaining > 0 {
                        stderr_bytes.extend_from_slice(&buf[..n.min(remaining)]);
                    }
                }
            }
        }
    };
    let wait = async { child.wait().await.map_err(anyhow::Error::from) };
    let rendered = timeout(CONVERSION_TIMEOUT, async {
        tokio::try_join!(write_input, read_bounded_gif(stdout), drain_stderr, wait)
    })
    .await;
    if !matches!(&rendered, Ok(Ok(_))) {
        // End the process before removing the cache directory on Windows.
        let _ = child.kill().await;
    }
    if let Err(error) = scratch.close() {
        tracing::warn!(kind = ?error.kind(), "Could not remove Live Photo conversion directory");
    }
    let stderr_text = String::from_utf8_lossy(&stderr_bytes);
    let stderr_summary = stderr_text.trim();
    let (_, gif, (), exit) = rendered.map_err(|_| {
        tracing::warn!(stderr = stderr_summary, "Live Photo conversion timed out");
        GifUserError("Live Photo conversion timed out. Try a shorter Live Photo.")
    })??;
    if !exit.success() || !complete_gif(&gif) {
        tracing::warn!(
            exit_code = exit.code(),
            bytes = gif.len(),
            stderr = stderr_summary,
            "Live Photo conversion did not produce a complete GIF"
        );
        return Err(GifUserError(CONVERT_FAILURE).into());
    }
    Ok(gif)
}

fn complete_gif(bytes: &[u8]) -> bool {
    (bytes.starts_with(b"GIF89a") || bytes.starts_with(b"GIF87a")) && bytes.ends_with(b";")
}

async fn read_bounded_gif(reader: impl AsyncRead + Unpin) -> Result<Vec<u8>> {
    let mut gif = Vec::new();
    reader
        .take(OUTPUT_LIMIT as u64 + 1)
        .read_to_end(&mut gif)
        .await?;
    if gif.len() > OUTPUT_LIMIT {
        tracing::warn!(
            limit = OUTPUT_LIMIT,
            "Live Photo conversion exceeded its output limit"
        );
        return Err(GifUserError("The converted GIF exceeds the 8 MiB limit.").into());
    }
    Ok(gif)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn selects_the_live_motion_file_on_attachment_or_same_chat_reply() {
        let chat = json!({"id": -23, "type": "group", "title": "fixture"});
        let live = json!({
            "message_id": 1, "date": 1, "chat": chat,
            "live_photo": {
                "file_id": "motion", "file_unique_id": "video", "duration": 2, "width": 64, "height": 48,
                "photo": [{"file_id": "still", "file_unique_id": "photo", "width": 64, "height": 48}]
            },
            "caption": "/gif --live",
        });
        let attached: Message = serde_json::from_value(live.clone()).unwrap();
        assert_eq!(live_photo_source(&attached).unwrap().1.file_id.0, "motion");
        let mut replied = json!({
            "message_id": 2, "date": 2, "chat": chat, "text": "/gif --live", "reply_to_message": live
        });
        let same_chat: Message = serde_json::from_value(replied.clone()).unwrap();
        assert_eq!(live_photo_source(&same_chat).unwrap().1.file_id.0, "motion");
        replied["reply_to_message"]["chat"]["id"] = json!(-24);
        let cross_chat: Message = serde_json::from_value(replied).unwrap();
        assert!(live_photo_source(&cross_chat).is_none());
    }

    #[tokio::test]
    async fn output_is_capped_without_needing_ffmpeg() {
        let bounded = read_bounded_gif(tokio::io::repeat(b'x').take(15))
            .await
            .unwrap();
        assert_eq!(bounded, vec![b'x'; 15]);
        let error = read_bounded_gif(tokio::io::repeat(b'x')).await.unwrap_err();
        assert_eq!(
            error.downcast_ref::<GifUserError>().unwrap().0,
            "The converted GIF exceeds the 8 MiB limit."
        );
    }

    #[tokio::test]
    #[ignore = "requires FFmpeg on PATH"]
    async fn converts_local_mov_fixture_into_a_gif() {
        let output = timeout(
            CONVERSION_TIMEOUT,
            Command::new("ffmpeg")
                .kill_on_drop(true)
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=64x48:rate=12:duration=0.5",
                    "-c:v",
                    "mpeg4",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "frag_keyframe+empty_moov",
                    "-f",
                    "mov",
                    "pipe:1",
                ])
                .output(),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let gif = convert(&output.stdout).await.unwrap();
        assert_eq!(&gif[..6], b"GIF89a");
        assert_eq!(&gif[6..10], &[64, 0, 48, 0]);
    }
}
