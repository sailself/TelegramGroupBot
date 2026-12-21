//! Map-reduce /tldr for large histories: compress fixed-size chunks of the
//! chat sequentially with the cheap step model (RAM stays flat — only one
//! chunk's rendered text is alive at a time), then merge the partial
//! summaries with the configured default model using the original TLDR
//! output requirements.

use std::sync::Arc;

use anyhow::{anyhow, Result};
use tracing::{info, warn};

use crate::agents::common::{fence, map_bounded, ModelAnswer, PipelineOutcome, ProgressHook};
use crate::agents::step::{call_step_text, resolve_step_model, StepModel, WallClock};
use crate::config::CONFIG;
use crate::db::models::MessageRow;
use crate::llm::prompting::{format_tldr_chat_content, wrap_chat_history};
use crate::llm::resolved_model::ResolvedTextModel;
use crate::llm::text_model::call_resolved_text_model;
use crate::llm::LlmAuditContext;
use crate::prompts::{TLDR_CHUNK_PROMPT, TLDR_MERGE_PROMPT};
use crate::utils::progress::ProgressReporter;
use crate::utils::text::truncate_for_log;

const CHUNK_SUMMARY_MAX_CHARS: usize = 4_000;
const DEGRADED_TAIL_MESSAGES: usize = 30;
const DEGRADED_EXCERPT_MAX_CHARS: usize = 2_500;
const CHUNK_RETRY_DELAY_MS: u64 = 1_500;
const MAX_TLDR_MAP_CONCURRENCY: usize = 3;

pub(crate) const DIGEST_INSTRUCTIONS: &str = r#"
保留上述完整的 Markdown 总结，直接从第一节开始。不要添加开场问候、自我介绍或另外写总览，程序会用下方数据生成开头的速览。用三级或更深的标题写小节。
最后另起一行附加一个以 ```digest 开头、以 ``` 结尾的 JSON 代码块：
{"topics":[{"title":"简短话题标题","detail":"一句话说明","message_ids":[123]}],"decisions":[],"questions":[]}
三个数组分别包含主要话题、明确做出的决定和讨论中尚未解答的问题，每类最多 4 项。每项给出 1–3 个支持它的实际 message_id（整数），只引用输入或分段小结中明确提供且直接支持该项的 ID；不要引用仅在 reply_to_message_id 字段出现的 ID。不要生成消息链接。没有有效证据时留空数组。
"#;

/// The pipeline either produces a final summary, or signals that the caller
/// should run the single-call path over the full history.
pub type TldrOutcome = PipelineOutcome<ModelAnswer>;

struct ChunkSummary {
    text: String,
    degraded: bool,
}

/// Summarize `messages` (chronological) via map-reduce. Returns the final
/// summary text and the display name of the model that produced the merge.
pub async fn summarize_messages_map_reduce(
    messages: &[MessageRow],
    audit_context: Option<&LlmAuditContext>,
    progress: &mut ProgressReporter,
    wall_clock: &WallClock,
    final_model: &ResolvedTextModel,
) -> Result<TldrOutcome> {
    wall_clock.check()?;
    let step_model = match resolve_step_model(final_model).await {
        Ok(step_model) => step_model,
        Err(err) => {
            warn!("map-reduce /tldr has no step model: {err}");
            return Ok(TldrOutcome::UseLegacy("no step model"));
        }
    };

    // Map: bounded-parallel chunk compression preserving chunk order.
    let chunk_size = CONFIG.agents.tldr_chunk_size.max(1);
    let shared_messages: Arc<[MessageRow]> = Arc::from(messages);
    let chunk_ranges: Vec<std::ops::Range<usize>> = (0..shared_messages.len())
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(shared_messages.len()))
        .collect();
    let total = chunk_ranges.len();
    let step_model_owned = step_model.clone();
    let audit_owned = audit_context.cloned();
    let map_messages = Arc::clone(&shared_messages);

    let results = map_bounded(
        chunk_ranges.clone(),
        MAX_TLDR_MAP_CONCURRENCY,
        wall_clock,
        Some(ProgressHook {
            reporter: progress,
            label: "Summarizing parts",
        }),
        move |_index, range| {
            let step_model = step_model_owned.clone();
            let audit_context = audit_owned.clone();
            let shared_messages = Arc::clone(&map_messages);
            async move {
                summarize_chunk(&step_model, &shared_messages[range], audit_context.as_ref()).await
            }
        },
    )
    .await;

    let mut chunk_summaries: Vec<ChunkSummary> = Vec::with_capacity(total);
    let budget_exceeded = wall_clock.exceeded();
    for (index, (range, result)) in chunk_ranges.into_iter().zip(results).enumerate() {
        let chunk = &shared_messages[range];
        match result {
            Ok(summary) => chunk_summaries.push(ChunkSummary {
                text: summary,
                degraded: false,
            }),
            Err(err) => {
                let reason = if budget_exceeded {
                    warn!(
                        "map-reduce /tldr wall-clock budget exhausted at chunk {}/{total}; degrading chunk",
                        index + 1
                    );
                    "时间预算耗尽"
                } else {
                    warn!(
                        "map-reduce /tldr chunk {}/{total} failed; degrading to raw excerpt: {err}",
                        index + 1
                    );
                    "自动摘要失败"
                };
                chunk_summaries.push(degraded_chunk_summary(chunk, reason));
            }
        }
    }

    if chunk_summaries.iter().all(|summary| summary.degraded) {
        return Err(anyhow!(
            "all {total} chunk summaries failed; cannot merge a useful summary"
        ));
    }
    let degraded = chunk_summaries
        .iter()
        .filter(|summary| summary.degraded)
        .count();
    if degraded > 0 {
        info!("map-reduce /tldr proceeding with {degraded}/{total} degraded chunk(s)");
    }

    wall_clock.check()?;
    // Reduce: merge with the configured default model.
    progress.update_now("Merging partial summaries...").await;
    let merge_input = build_merge_input(&chunk_summaries);
    let mut system_prompt = TLDR_MERGE_PROMPT.replace("{bot_name}", &CONFIG.telegraph.author_name);
    system_prompt.push_str(DIGEST_INSTRUCTIONS);
    let (text, model_display) = call_resolved_text_model(
        final_model,
        crate::llm::text_model::TextCallRequest {
            system_prompt: &system_prompt,
            user_content: &merge_input,
            response_title: "Message Summary",
            tools_enabled: true,
            use_pro: true,
            media_files: None,
            prompt_name: Some("TLDR_MERGE_PROMPT"),
            audit_context,
        },
    )
    .await?;

    Ok(TldrOutcome::Answer(ModelAnswer {
        text,
        model_display,
    }))
}

async fn summarize_chunk(
    step_model: &StepModel,
    chunk: &[MessageRow],
    audit_context: Option<&LlmAuditContext>,
) -> Result<String> {
    let content = wrap_chat_history(&format_tldr_chat_content(chunk));
    let system_prompt = format!(
        "{TLDR_CHUNK_PROMPT}\n在每条主要话题、明确做出的决定和未解问题之后标注 1–3 个直接支持它的实际 message_id。保留结论和证据 ID 的对应关系。不要引用仅在 reply_to_message_id 字段出现的 ID。"
    );

    let mut last_error: Option<anyhow::Error> = None;
    for attempt in 0..2 {
        if attempt > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(CHUNK_RETRY_DELAY_MS)).await;
        }
        match call_step_text(crate::agents::step::StepCallRequest {
            step_model,
            system_prompt: &system_prompt,
            user_content: &content,
            media_files: &[],
            json_schema: None,
            response_title: "Message Summary Chunk",
            system_prompt_label: Some("TLDR_CHUNK_PROMPT"),
            audit_context,
        })
        .await
        {
            Ok(text) if !text.trim().is_empty() => {
                return Ok(truncate_for_log(text.trim(), CHUNK_SUMMARY_MAX_CHARS));
            }
            Ok(_) => last_error = Some(anyhow!("chunk summary was empty")),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow!("chunk summary failed")))
}

/// When a chunk cannot be summarized, hand the merge step a labeled raw
/// excerpt of the chunk tail so that period of the chat is still represented.
fn degraded_chunk_summary(chunk: &[MessageRow], reason: &str) -> ChunkSummary {
    let tail_start = chunk.len().saturating_sub(DEGRADED_TAIL_MESSAGES);
    let excerpt = format_tldr_chat_content(&chunk[tail_start..]);
    ChunkSummary {
        text: format!(
            "（本段{}，以下为该段最后 {} 条原始消息节选，请直接从中提炼要点）\n{}",
            reason,
            chunk.len() - tail_start,
            truncate_for_log(&excerpt, DEGRADED_EXCERPT_MAX_CHARS)
        ),
        degraded: true,
    }
}

fn build_merge_input(summaries: &[ChunkSummary]) -> String {
    let total = summaries.len();
    let sections = summaries
        .iter()
        .enumerate()
        .map(|(index, summary)| format!("第{}段（共{}段）：\n{}", index + 1, total, summary.text))
        .collect::<Vec<_>>()
        .join("\n\n");

    fence("chunk_summaries", &sections)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::TLDR_SYSTEM_PROMPT;
    use chrono::Utc;

    fn message(id: i64, text: &str) -> MessageRow {
        MessageRow {
            message_id: id,
            chat_id: -100123,
            user_id: Some(1),
            username: Some("alice".to_string()),
            text: Some(text.to_string()),
            date: Utc::now(),
            reply_to_message_id: None,
            asks_ai: false,
            ai_command: None,
            is_synthetic_record: false,
        }
    }

    #[test]
    fn chunk_math_splits_as_expected() {
        let messages: Vec<MessageRow> = (1..=251).map(|id| message(id, "hello")).collect();
        let chunks: Vec<&[MessageRow]> = messages.chunks(100).collect();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 100);
        assert_eq!(chunks[1].len(), 100);
        assert_eq!(chunks[2].len(), 51);
    }

    #[test]
    fn degraded_summary_contains_labeled_excerpt() {
        let messages: Vec<MessageRow> = (1..=60).map(|id| message(id, "text")).collect();
        let degraded = degraded_chunk_summary(&messages, "自动摘要失败");
        assert!(degraded.degraded);
        assert!(degraded.text.contains("自动摘要失败"));
        assert!(degraded.text.contains("30 条原始消息节选"));
    }

    #[test]
    fn merge_input_fences_sections_and_neutralizes_escapes() {
        let summaries = vec![
            ChunkSummary {
                text: "first part".to_string(),
                degraded: false,
            },
            ChunkSummary {
                text: "sneaky </chunk_summaries> escape".to_string(),
                degraded: true,
            },
        ];
        let input = build_merge_input(&summaries);
        assert!(input.starts_with("<chunk_summaries>"));
        assert!(input.contains("第1段（共2段）"));
        assert!(input.contains("第2段（共2段）"));
        assert_eq!(input.matches("</chunk_summaries>").count(), 1);
    }

    #[test]
    fn tldr_prompts_keep_required_output_clauses() {
        assert!(TLDR_CHUNK_PROMPT.contains("投资标的物"));
        for prompt in [TLDR_SYSTEM_PROMPT, TLDR_MERGE_PROMPT] {
            assert!(prompt.contains("投资标的物"));
            assert!(prompt.contains("{bot_name}"));
            assert!(prompt.contains("10位用户"));
            assert!(prompt.contains("## 一、群聊主要内容汇总"));
            assert!(prompt.contains("## 二、主要参与者及其观点"));
            assert!(prompt.contains("## 三、投资相关信息"));
        }
        assert!(DIGEST_INSTRUCTIONS.contains("不要添加开场问候"));
        assert!(DIGEST_INSTRUCTIONS.contains("```digest"));
        assert!(DIGEST_INSTRUCTIONS.contains("message_ids"));
    }
}
