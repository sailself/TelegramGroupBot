//! `/tldr`: summarize recent chat messages, with an optional infographic.

use anyhow::Result;
use teloxide::prelude::*;
use teloxide::types::{ChatAction, MessageId};
use tracing::{error, info, warn};

use crate::agents::step::WallClock;
use crate::agents::tldr::DIGEST_INSTRUCTIONS;
use crate::config::CONFIG;
use crate::db::models::MessageRow;
use crate::handlers::access::check_command_access_and_rate_limit;
use crate::handlers::agent_model_picker::{
    announce_quota_stand_in, run_with_agent_model_choice, AgentModelRequest, ChosenAgentModel,
};
use crate::handlers::content::create_telegraph_answer;
use crate::handlers::image::generate_image_with_configured_default;
use crate::handlers::responses::{send_response_with_keyboard, ResponseContent};
use crate::llm::audit::create_command_audit_context;
use crate::llm::media::detect_mime_type;
use crate::llm::resolved_model::ResolvedTextModel;
use crate::llm::text_model::{call_resolved_text_model, ModelRequestCapabilities};
use crate::llm::{GeminiImageConfig, LlmAuditContext};
use crate::prompts::TLDR_SYSTEM_PROMPT;
use crate::state::AppState;
use crate::tools::cwd_uploader::upload_image_bytes_to_cwd;
use crate::utils::progress::ProgressReporter;
use crate::utils::telegram::{send_message_with_retry, start_chat_action_heartbeat};
use crate::utils::timing::{complete_command_timer, start_command_timer, CommandTimer};

mod digest;
pub(crate) use digest::{digest_callback, digest_context};

/// Legacy single-call /tldr: the whole history in one prompt. Used below the
/// map-reduce threshold and as the fallback when the pipeline cannot start.
async fn tldr_single_call(
    model: &ResolvedTextModel,
    messages: &[crate::db::models::MessageRow],
    audit_context: Option<&LlmAuditContext>,
) -> Result<(String, String)> {
    let chat_content = crate::llm::prompting::wrap_chat_history(
        &crate::llm::prompting::format_tldr_chat_content(messages),
    );
    let mut system_prompt = TLDR_SYSTEM_PROMPT.replace("{bot_name}", &CONFIG.telegraph.author_name);
    system_prompt.push_str(DIGEST_INSTRUCTIONS);
    call_resolved_text_model(
        model,
        crate::llm::text_model::TextCallRequest {
            system_prompt: &system_prompt,
            user_content: &chat_content,
            response_title: "Message Summary",
            tools_enabled: true,
            use_pro: true,
            media_files: None,
            prompt_name: Some("TLDR_SYSTEM_PROMPT"),
            audit_context,
        },
    )
    .await
}

const TLDR_DEFAULT_MESSAGE_COUNT: i64 = 100;
const TLDR_FAILURE_TEXT: &str = "Failed to generate a summary. Please try again.";

/// Number of messages `/tldr <n>` should summarize, clamped to a sane range so
/// a negative or huge argument cannot turn into an unbounded fetch.
fn resolve_tldr_count(arg: Option<&str>, max_messages: usize) -> i64 {
    let max = i64::try_from(max_messages).unwrap_or(i64::MAX).max(1);
    arg.and_then(|value| value.trim().parse::<i64>().ok())
        .unwrap_or(TLDR_DEFAULT_MESSAGE_COUNT)
        .clamp(1, max)
}

pub async fn tldr_handler(
    bot: Bot,
    state: AppState,
    message: Message,
    count: Option<String>,
) -> Result<()> {
    let Some(mut owner) = check_command_access_and_rate_limit(&bot, &message, "tldr").await else {
        return Ok(());
    };
    if message.sender_chat.is_some() || message.from.as_ref().is_none_or(|user| user.is_bot) {
        owner = 0;
    }
    let heavy_permit = state.acquire_heavy_command_permit().await;

    let mut timer = start_command_timer("tldr", &message);
    let mut messages = match fetch_tldr_messages(&state, &message, count.as_deref()).await {
        Ok(messages) => messages,
        Err(err) => {
            send_message_with_retry(&bot, message.chat.id, TLDR_FAILURE_TEXT, Some(message.id))
                .await?;
            complete_command_timer(
                &mut timer,
                "error",
                Some("message_fetch_failed".to_string()),
            );
            return Err(err);
        }
    };
    if messages.is_empty() {
        send_message_with_retry(
            &bot,
            message.chat.id,
            "No messages found to summarize.",
            Some(message.id),
        )
        .await?;
        complete_command_timer(&mut timer, "error", Some("no_messages".to_string()));
        return Ok(());
    }

    // The bounded fetch includes one extra row to detect truncation.
    let truncated_to_cap = messages.len() > CONFIG.agents.tldr_max_messages;
    if truncated_to_cap {
        let skip = messages.len() - CONFIG.agents.tldr_max_messages;
        messages.drain(..skip);
    }
    let job = TldrJob {
        owner,
        chat_id: message.chat.id,
        messages,
        truncated_to_cap,
        audit_context: create_command_audit_context(&state, &message, "tldr").await,
        timer,
    };
    run_with_agent_model_choice(
        &bot,
        &state,
        &message,
        heavy_permit,
        AgentModelRequest {
            command: "tldr",
            capabilities: ModelRequestCapabilities {
                require_tools: true,
                ..Default::default()
            },
            processing_text: "Summarizing recent messages...".to_string(),
            status_note: None,
            run: Box::new(move |bot, state, model| Box::pin(run_tldr(bot, state, job, model))),
        },
    )
    .await
}

/// Messages `/tldr` summarizes: from the replied-to message on, or the last N.
async fn fetch_tldr_messages(
    state: &AppState,
    message: &Message,
    count: Option<&str>,
) -> Result<Vec<MessageRow>> {
    let messages = if let Some(reply) = message.reply_to_message() {
        // Fetch one past the cap so the truncation notice below still fires
        // without pulling the whole chat into memory.
        let fetch_limit = (CONFIG.agents.tldr_max_messages + 1) as i64;
        state
            .db
            .select_messages_from_id(message.chat.id.0, reply.id.0 as i64, fetch_limit)
            .await?
    } else {
        let n = resolve_tldr_count(count, CONFIG.agents.tldr_max_messages);
        state.db.select_messages(message.chat.id.0, n).await?
    };
    Ok(messages)
}

/// The inputs one summary attempt needs, so it can be repeated on another model.
struct TldrAttempt<'a> {
    bot: &'a Bot,
    chat_id: ChatId,
    status_message_id: MessageId,
    messages: &'a [MessageRow],
    audit_context: Option<&'a LlmAuditContext>,
}

impl TldrAttempt<'_> {
    /// Summarize on `final_model` within `clock`: map-reduce above the
    /// threshold, the single call below it or when the pipeline cannot start.
    async fn summarize(
        &self,
        clock: &WallClock,
        final_model: &ResolvedTextModel,
    ) -> Result<(String, String)> {
        clock
            .run(async {
                if self.messages.len() <= CONFIG.agents.tldr_map_reduce_threshold {
                    return tldr_single_call(final_model, self.messages, self.audit_context).await;
                }
                let mut progress_reporter =
                    ProgressReporter::new(self.bot.clone(), self.chat_id, self.status_message_id);
                match crate::agents::tldr::summarize_messages_map_reduce(
                    self.messages,
                    self.audit_context,
                    &mut progress_reporter,
                    clock,
                    final_model,
                )
                .await?
                {
                    crate::agents::tldr::TldrOutcome::Answer(
                        crate::agents::common::ModelAnswer {
                            text,
                            model_display,
                        },
                    ) => Ok((text, model_display)),
                    crate::agents::tldr::TldrOutcome::UseLegacy(reason) => {
                        clock.check()?;
                        info!("Map-reduce /tldr fell back to the single-call path: {reason}");
                        tldr_single_call(final_model, self.messages, self.audit_context).await
                    }
                }
            })
            .await
    }
}

/// What `/tldr` summarizes, gathered before the model is chosen.
struct TldrJob {
    owner: i64,
    chat_id: ChatId,
    messages: Vec<MessageRow>,
    truncated_to_cap: bool,
    audit_context: Option<LlmAuditContext>,
    timer: CommandTimer,
}

async fn run_tldr(bot: Bot, state: AppState, job: TldrJob, model: ChosenAgentModel) -> Result<()> {
    let TldrJob {
        owner,
        chat_id,
        messages,
        truncated_to_cap,
        audit_context,
        mut timer,
    } = job;
    let ChosenAgentModel {
        id,
        mut snapshot,
        capabilities,
        status_message_id,
        heavy_permit,
    } = model;
    let _heavy_permit = state.reuse_or_acquire_heavy_permit(heavy_permit).await;
    crate::utils::telegram::run_with_status_message(&bot, chat_id, status_message_id, TLDR_FAILURE_TEXT, async {
    let _chat_action =
        start_chat_action_heartbeat(bot.clone(), chat_id, ChatAction::Typing);

    let clock = WallClock::start().for_gemini_pipeline(id == "gemini", true);
    let final_model = clock.run(ResolvedTextModel::prepare(&id, &mut snapshot, None)).await?;
    let attempt = TldrAttempt {
        bot: &bot,
        chat_id,
        status_message_id,
        messages: &messages,
        audit_context: audit_context.as_ref(),
    };
    let response = match attempt.summarize(&clock, &final_model).await {
        Ok(response) => response,
        Err(error) => {
            // Codex refused the request for a spent usage window: summarize on
            // the model standing in for Codex rather than failing.
            let Some(stand_in) = final_model.quota_stand_in(&error, capabilities).await else {
                return Err(error);
            };
            announce_quota_stand_in(&bot, chat_id, status_message_id, "tldr", &stand_in, None).await;
            let clock = WallClock::start()
                .for_gemini_pipeline(matches!(stand_in.model, ResolvedTextModel::Gemini), true);
            attempt.summarize(&clock, &stand_in.model).await?
        }
    };

    let (summary_text, summary_model) = response;
    let (summary_body, digest) = digest::Digest::extract(&summary_text, chat_id, &messages);
    let mut summary_text = format!("{}{summary_body}", digest.markdown());
    if summary_text.trim().is_empty() {
        bot.edit_message_text(chat_id, status_message_id).text(TLDR_FAILURE_TEXT)
        .await?;
        complete_command_timer(&mut timer, "error", Some("empty_summary".to_string()));
        return Ok(());
    }
    if truncated_to_cap {
        summary_text = format!(
            "（注：消息数量超过上限，本次仅总结最近 {} 条消息。）\n\n{}",
            CONFIG.agents.tldr_max_messages, summary_text
        );
    }
    let mut infographic_url = None;
    if CONFIG.agents.enable_tldr_infographic {
        let _ = bot
            .edit_message_text(chat_id, status_message_id).text("Summary generated. Generating infographic...")
            .await;

        let infographic_prompt = format!(
            "Create a clear infographic (no walls of text) summarizing the key points below. \
Use a 16:9 layout with readable labels and visual hierarchy suitable for Telegram. \
Use the same language as the summary text for any labels.\
\n\n{}",
            summary_text
        );

        let infographic_config = Some(GeminiImageConfig {
            aspect_ratio: Some("16:9".to_string()),
            image_size: Some("4K".to_string()),
        });
        let (infographic_model, infographic_result) = generate_image_with_configured_default(
            &infographic_prompt,
            &[],
            infographic_config,
            None,
            false,
            audit_context.as_ref(),
        )
        .await;
        match infographic_result {
            Ok(images) => {
                if let Some(image) = images.into_iter().next() {
                    if CONFIG.cwd_pw.api_key.trim().is_empty() {
                        warn!("TLDR infographic generated but CWD_PW_API_KEY is not configured.");
                    } else {
                        let mime_type =
                            detect_mime_type(&image).unwrap_or_else(|| "image/png".to_string());
                        infographic_url = upload_image_bytes_to_cwd(
                            &image,
                            &CONFIG.cwd_pw.api_key,
                            &mime_type,
                            Some(infographic_model.as_str()),
                            Some(&infographic_prompt),
                        )
                        .await;
                        if infographic_url.is_none() {
                            warn!("Failed to upload TLDR infographic to cwd.pw.");
                        }
                    }
                } else {
                    warn!("TLDR infographic generation returned no image.");
                }
            }
            Err(err) => {
                error!("Error generating TLDR infographic: {}", err);
            }
        }
    }

    let mut telegraph_url = None;
    if let Some(url) = &infographic_url {
        let telegraph_content = format!(
            "![Infographic]({})\n\n{}",
            url, summary_text
        );
        telegraph_url =
            create_telegraph_answer("Message Summary with Infographic", &telegraph_content, Some(&summary_model), None).await;
    }

    let keyboard = digest.publish(chat_id, status_message_id, owner, &summary_text, &messages);
    let followup = "回复这条消息并使用 `/q 你的问题`，可以继续追问。";
    let final_message = if let Some(url) = telegraph_url {
        ResponseContent::new(format!("Chat summary with infographic: [View it here](<{url}>)\n\n{followup}")).with_model(&summary_model)
    } else if let Some(url) = infographic_url {
        ResponseContent::new(format!("{summary_text}\n\nInfographic: [View it here](<{url}>)\n\n{followup}")).with_model(&summary_model)
    } else {
        ResponseContent::new(format!("{summary_text}\n\n{followup}")).with_model(&summary_model)
    };

    if CONFIG.agents.enable_tldr_infographic {
        let _ = bot
            .edit_message_text(chat_id, status_message_id).text("Infographic step completed. Finalizing response...")
            .await;
    }

    if let Err(err) = send_response_with_keyboard(
        &bot,
        chat_id,
        status_message_id,
        &final_message,
        "Message Summary",
        Some(&keyboard),
    )
    .await
    {
        digest::remove_digest(chat_id, status_message_id);
        return Err(err);
    }
    complete_command_timer(&mut timer, "success", None);

    Ok(())
    }).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tldr_count_defaults_when_missing_or_unparsable() {
        assert_eq!(resolve_tldr_count(None, 2_000), TLDR_DEFAULT_MESSAGE_COUNT);
        assert_eq!(
            resolve_tldr_count(Some("lots"), 2_000),
            TLDR_DEFAULT_MESSAGE_COUNT
        );
        assert_eq!(resolve_tldr_count(Some(" 50 "), 2_000), 50);
    }

    #[test]
    fn tldr_count_is_clamped_to_a_bounded_range() {
        assert_eq!(resolve_tldr_count(Some("-1"), 2_000), 1);
        assert_eq!(resolve_tldr_count(Some("0"), 2_000), 1);
        assert_eq!(resolve_tldr_count(Some("9999999"), 2_000), 2_000);
    }
}
