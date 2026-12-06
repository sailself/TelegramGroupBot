//! Admin diagnostics: `/status` and `/diagnose`.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;
use chrono::Utc;
use teloxide::prelude::*;
use teloxide::types::ReplyParameters;

use crate::config::{Config, CONFIG};
use crate::handlers::access::check_admin_access;
use crate::llm::openai_codex;
use crate::llm::runtime_models::{runtime_model_count, selected_codex_model_record};
use crate::llm::web_search::is_search_enabled;
use crate::state::AppState;
use crate::utils::logging::read_recent_log_lines;
use crate::utils::text::truncate_with_suffix;

const DIAGNOSE_LOG_TAIL_LINES: usize = 12;
const DIAGNOSE_TEXT_LIMIT: usize = 3900;

fn bool_label(value: bool) -> &'static str {
    if value {
        "yes"
    } else {
        "no"
    }
}

/// Replace every non-empty secret in `secrets` with a placeholder.
fn redact_secrets(text: &str, secrets: &[String]) -> String {
    let mut result: Option<String> = None;
    for secret in secrets.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let current = result.as_deref().unwrap_or(text);
        if current.contains(secret) {
            result = Some(current.replace(secret, "[REDACTED]"));
        }
    }
    result.unwrap_or_else(|| text.to_string())
}

fn redact_sensitive_text(text: &str) -> String {
    let mut secrets: Vec<String> = CONFIG
        .secret_values()
        .into_iter()
        .map(str::to_string)
        .collect();
    secrets.extend(crate::llm::openai_codex::current_auth_secrets());
    redact_secrets(text, &secrets)
}

async fn append_log_tail(report: &mut String, base_name: &str, title: &str, max_lines: usize) {
    let _ = writeln!(report, "\n{title}");
    let base = base_name.to_string();
    let tail_result = tokio::task::spawn_blocking(move || read_recent_log_lines(&base, max_lines))
        .await
        .map_err(|err| std::io::Error::other(format!("log tail task panicked: {err}")))
        .and_then(|res| res);
    match tail_result {
        Ok(Some(tail)) => {
            let _ = writeln!(report, "source: {}", tail.path.display());
            if tail.lines.is_empty() {
                report.push_str("(no lines available)\n");
            } else {
                for line in tail.lines {
                    report.push_str(&line);
                    report.push('\n');
                }
            }
        }
        Ok(None) => {
            report.push_str("No matching log files found.\n");
        }
        Err(err) => {
            let _ = writeln!(report, "Failed to read log tail: {err}");
        }
    }
}

fn format_twitter_fetch_diagnostics(config: &Config) -> String {
    format!(
        "twitter_fetch_providers_order: {}\n\
twitter_fetch_total_timeout_secs: {}\n\
twitter_provider_timeout_secs: {}\n\
twitter_response_max_bytes: {}\n\
external_media_max_bytes: {}\n\
external_media_total_max_bytes: {}\n",
        config.twitter.fetch_providers.join(", "),
        config.twitter.fetch_total_timeout_secs,
        config.twitter.provider_timeout_secs,
        config.twitter.response_max_bytes,
        config.external_media.max_bytes,
        config.external_media.total_max_bytes,
    )
}

fn format_vid2_diagnostics(config: &Config) -> String {
    format!(
        "vid2_ready: {}\n\
vid2_base_url: {}\n\
vid2_resolution: {}x{}\n\
vid2_media_dir: {}\n",
        bool_label(config.vid2_api_available()),
        config.vid2.base_url,
        config.vid2.width,
        config.vid2.height,
        config.vid2.media_dir,
    )
}

async fn build_status_report(state: &AppState) -> String {
    let db_result = state.db.health_check().await;
    let db_status = if db_result.is_ok() { "ok" } else { "error" };
    let db_detail = db_result.err().map(|err| err.to_string());

    let queue_max = state.db.queue_max_capacity();
    let queue_pending = state.db.queue_len();
    let queue_available = state.db.queue_available_capacity();
    let heavy_active = state.heavy_command_active();
    let heavy_waiting = state.heavy_command_waiting();
    let media_group_count = state.media_group_count();
    let pending_q_requests = state.pending_q_requests.count();
    let pending_image_requests = state.pending_image_requests.count();
    let pending_agent_model_requests = state.pending_agent_model_requests.count();
    let pending_codex_model_requests = state.pending_codex_model_requests.count();
    let pending_codex_reasoning_requests = state.pending_codex_reasoning_requests.count();

    let brave_ready = CONFIG.search.enable_brave && !CONFIG.search.brave_api_key.trim().is_empty();
    let exa_ready = CONFIG.search.enable_exa && !CONFIG.search.exa_api_key.trim().is_empty();
    let jina_ready = CONFIG.jina.enable_mcp;
    let openrouter_ready =
        CONFIG.is_third_party_provider_ready(crate::config::ThirdPartyProvider::OpenRouter);
    let nvidia_ready =
        CONFIG.is_third_party_provider_ready(crate::config::ThirdPartyProvider::Nvidia);
    let ollama_ready =
        CONFIG.is_third_party_provider_ready(crate::config::ThirdPartyProvider::Ollama);
    let openai_ready =
        CONFIG.is_third_party_provider_ready(crate::config::ThirdPartyProvider::OpenAI);
    let codex_auth = openai_codex::auth_summary();
    let codex_selected_model = selected_codex_model_record();
    let codex_ready = crate::llm::runtime_models::is_runtime_provider_ready(
        crate::config::ThirdPartyProvider::OpenAICodex,
    );
    let active_codex_login = state.active_codex_login.lock().clone();

    let whitelist_path = Path::new(&CONFIG.access.whitelist_file_path);
    let whitelist_ready = whitelist_path.exists();
    let logs_ready = Path::new("logs").exists();

    let mut report = String::with_capacity(2048);
    report.push_str("Status snapshot\n");
    let _ = writeln!(report, "time_utc: {}", Utc::now().to_rfc3339());
    let _ = writeln!(report, "db: {db_status}");
    if let Some(detail) = db_detail {
        let _ = writeln!(report, "db_error: {detail}");
    }
    let _ = writeln!(
        report,
        "db_queue: pending={queue_pending} available={queue_available} max={queue_max}"
    );
    let _ = writeln!(
        report,
        "db_search_ready: {}",
        bool_label(state.db.is_search_ready())
    );
    let _ = writeln!(report, "db_max_connections: {}", CONFIG.db.max_connections);
    let _ = writeln!(
        report,
        "heavy_commands: active={heavy_active} waiting={heavy_waiting} max={}",
        CONFIG.limits.heavy_command_max_concurrency
    );
    let _ = writeln!(
        report,
        "pending_requests: q={pending_q_requests} image={pending_image_requests} agent_model={pending_agent_model_requests} codex_model={pending_codex_model_requests} codex_reasoning={pending_codex_reasoning_requests}"
    );
    let _ = writeln!(report, "media_groups_cached: {media_group_count}");
    let _ = writeln!(
        report,
        "gemini_configured: {}",
        bool_label(!CONFIG.gemini.api_key.trim().is_empty())
    );
    let _ = writeln!(
        report,
        "tldr_infographic_enabled: {}",
        bool_label(CONFIG.agents.enable_tldr_infographic)
    );
    let _ = writeln!(report, "openrouter_ready: {}", bool_label(openrouter_ready));
    let _ = writeln!(report, "nvidia_ready: {}", bool_label(nvidia_ready));
    let _ = writeln!(report, "ollama_ready: {}", bool_label(ollama_ready));
    let _ = writeln!(report, "openai_ready: {}", bool_label(openai_ready));
    let _ = writeln!(
        report,
        "img2_ready: {}",
        bool_label(crate::llm::img2_image::img2_available())
    );
    let _ = writeln!(
        report,
        "img2_health_url: {}",
        crate::llm::img2_image::img2_health_url()
    );
    let _ = writeln!(report, "img2_media_dir: {}", CONFIG.img2.media_dir);
    report.push_str(&format_vid2_diagnostics(&CONFIG));
    let _ = writeln!(report, "openai_codex_ready: {}", bool_label(codex_ready));
    match crate::llm::codex_quota::active_limit() {
        Some(limit) => {
            let _ = writeln!(
                report,
                "openai_codex_quota_hold: until unix time {} (about {})",
                limit.until,
                limit.wait_label(crate::utils::timing::now_unix_seconds())
            );
        }
        None => report.push_str("openai_codex_quota_hold: none\n"),
    }
    let _ = writeln!(report, "openai_codex_auth_file: {}", CONFIG.codex.auth_path);
    let _ = writeln!(
        report,
        "openai_codex_auth_present: {}",
        bool_label(codex_auth.auth_file_exists)
    );
    if let Some(auth_mode) = codex_auth.auth_mode {
        let _ = writeln!(report, "openai_codex_auth_mode: {auth_mode}");
    }
    if let Some(plan_type) = codex_auth.plan_type {
        let _ = writeln!(report, "openai_codex_plan_type: {plan_type}");
    }
    if let Some(account_id) = codex_auth.account_id {
        let _ = writeln!(report, "openai_codex_account_id: {account_id}");
    }
    if let Some(email) = codex_auth.email {
        let _ = writeln!(report, "openai_codex_email: {email}");
    }
    if let Some(last_refresh) = codex_auth.last_refresh {
        let _ = writeln!(
            report,
            "openai_codex_last_refresh: {}",
            last_refresh.to_rfc3339()
        );
    }
    let _ = writeln!(
        report,
        "openai_codex_model_file: {}",
        CONFIG.codex.model_path
    );
    let _ = writeln!(
        report,
        "openai_codex_client_version: {}",
        CONFIG.codex.client_version
    );
    let _ = writeln!(
        report,
        "openai_codex_web_search_mode: {}",
        CONFIG.codex.web_search_mode
    );
    if !CONFIG.codex.web_search_context_size.trim().is_empty() {
        let _ = writeln!(
            report,
            "openai_codex_web_search_context_size: {}",
            CONFIG.codex.web_search_context_size
        );
    }
    if !CONFIG.codex.web_search_allowed_domains.is_empty() {
        let _ = writeln!(
            report,
            "openai_codex_web_search_allowed_domains: {}",
            CONFIG.codex.web_search_allowed_domains.join(", ")
        );
    }
    if let Some(model) = codex_selected_model {
        let _ = writeln!(
            report,
            "openai_codex_selected_model: {} ({})",
            model.display_name, model.slug
        );
        let _ = writeln!(
            report,
            "openai_codex_selected_model_supports_native_search: {}",
            bool_label(model.supports_search_tool)
        );
        if let Some(level) = model.selected_reasoning_level {
            let _ = writeln!(report, "openai_codex_reasoning_override: {level}");
        } else if let Some(level) = model.default_reasoning_level {
            let _ = writeln!(report, "openai_codex_reasoning_default: {level}");
        }
    }
    let _ = writeln!(
        report,
        "openai_codex_login_pending: {}",
        bool_label(active_codex_login.is_some())
    );
    if let Some(login) = active_codex_login {
        let _ = writeln!(
            report,
            "openai_codex_login_user_id: {}",
            login.admin_user_id
        );
        let _ = writeln!(report, "openai_codex_login_chat_id: {}", login.chat_id);
        let _ = writeln!(
            report,
            "openai_codex_login_started_at: {}",
            login.started_at
        );
        let _ = writeln!(
            report,
            "openai_codex_login_status_message_id: {}",
            login.status_message_id
        );
    }
    let _ = writeln!(
        report,
        "third_party_models_config_path: {}",
        CONFIG.models.third_party_models_config_path.display()
    );
    let _ = writeln!(
        report,
        "third_party_models_count: {}",
        runtime_model_count()
    );
    let _ = writeln!(
        report,
        "web_search_enabled: {}",
        bool_label(is_search_enabled())
    );
    let _ = writeln!(
        report,
        "web_search_providers_order: {}",
        CONFIG.search.providers.join(", ")
    );
    let _ = writeln!(report, "brave_ready: {}", bool_label(brave_ready));
    let _ = writeln!(report, "exa_ready: {}", bool_label(exa_ready));
    let _ = writeln!(report, "jina_ready: {}", bool_label(jina_ready));
    let _ = writeln!(
        report,
        "whitelist_file: {}",
        CONFIG.access.whitelist_file_path
    );
    let _ = writeln!(report, "whitelist_present: {}", bool_label(whitelist_ready));
    let _ = writeln!(report, "logs_dir_present: {}", bool_label(logs_ready));
    report
}

async fn build_diagnose_report(state: &AppState) -> String {
    let mut report = String::new();
    report.push_str("Diagnosis report\n");
    report.push_str("Use /status for a compact health view.\n\n");

    let status = build_status_report(state).await;
    report.push_str(&status);

    report.push_str("\n\nConfig checks\n");
    report.push_str(&format!(
        "BOT_TOKEN_present: {}\n",
        bool_label(!CONFIG.telegram.bot_token.trim().is_empty())
    ));
    report.push_str(&format!(
        "GEMINI_API_KEY_present: {}\n",
        bool_label(!CONFIG.gemini.api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "OPENROUTER_API_KEY_present: {}\n",
        bool_label(!CONFIG.openrouter.api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "NVIDIA_API_KEY_present: {}\n",
        bool_label(!CONFIG.nvidia.api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "OLLAMA_API_KEY_present: {}\n",
        bool_label(!CONFIG.ollama.api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "OPENAI_API_KEY_present: {}\n",
        bool_label(!CONFIG.openai.api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "JINA_AI_API_KEY_present: {}\n",
        bool_label(!CONFIG.jina.api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "BRAVE_SEARCH_API_KEY_present: {}\n",
        bool_label(!CONFIG.search.brave_api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "EXA_API_KEY_present: {}\n",
        bool_label(!CONFIG.search.exa_api_key.trim().is_empty())
    ));
    report.push_str(&format!(
        "OPENAI_CODEX_AUTH_FILE_present: {}\n",
        bool_label(Path::new(&CONFIG.codex.auth_path).exists())
    ));
    report.push_str(&format!(
        "OPENAI_CODEX_MODEL_FILE_present: {}\n",
        bool_label(Path::new(&CONFIG.codex.model_path).exists())
    ));
    report.push_str("\nTwitter fetch diagnostics (sanitized)\n");
    report.push_str(&format_twitter_fetch_diagnostics(&CONFIG));

    append_log_tail(
        &mut report,
        "bot.log",
        "Recent bot log lines",
        DIAGNOSE_LOG_TAIL_LINES,
    )
    .await;
    append_log_tail(
        &mut report,
        "timing.log",
        "Recent timing log lines",
        DIAGNOSE_LOG_TAIL_LINES,
    )
    .await;

    let report = redact_sensitive_text(&report);
    truncate_with_suffix(
        &report,
        DIAGNOSE_TEXT_LIMIT,
        "\n\n[truncated to fit Telegram message size]",
    )
}

pub async fn status_handler(bot: Bot, state: AppState, message: Message) -> Result<()> {
    if !check_admin_access(&bot, &message, "status").await {
        return Ok(());
    }

    let report = build_status_report(&state).await;
    bot.send_message(message.chat.id, report)
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;
    Ok(())
}

pub async fn diagnose_handler(bot: Bot, state: AppState, message: Message) -> Result<()> {
    if !check_admin_access(&bot, &message, "diagnose").await {
        return Ok(());
    }

    let report = build_diagnose_report(&state).await;
    bot.send_message(message.chat.id, report)
        .reply_parameters(ReplyParameters::new(message.id))
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twitter_fetch_diagnostics_are_sanitized_and_complete() {
        let mut config = (*CONFIG).clone();
        config.twitter.fetch_providers = vec![
            "fxtwitter".to_string(),
            "vxtwitter".to_string(),
            "jina".to_string(),
        ];
        config.twitter.fetch_total_timeout_secs = 20;
        config.twitter.provider_timeout_secs = 8;
        config.twitter.response_max_bytes = 2_097_152;
        config.external_media.max_bytes = 20_971_520;
        config.external_media.total_max_bytes = 52_428_800;
        config.jina.api_key = "seeded-jina-secret".to_string();
        config.twitter.fxtwitter_api_base = "https://seeded-fxtwitter.invalid/api".to_string();
        config.twitter.vxtwitter_api_base = "https://seeded-vxtwitter.invalid/api".to_string();
        config.jina.reader_endpoint = "https://seeded-jina.invalid/reader".to_string();
        let report = format_twitter_fetch_diagnostics(&config);

        assert_eq!(
            report,
            "twitter_fetch_providers_order: fxtwitter, vxtwitter, jina\n\
twitter_fetch_total_timeout_secs: 20\n\
twitter_provider_timeout_secs: 8\n\
twitter_response_max_bytes: 2097152\n\
external_media_max_bytes: 20971520\n\
external_media_total_max_bytes: 52428800\n"
        );
        for secret in [
            "JINA_AI_API_KEY",
            "seeded-jina-secret",
            "Bearer seeded-jina-secret",
            "https://seeded-fxtwitter.invalid/api",
            "https://seeded-vxtwitter.invalid/api",
            "https://seeded-jina.invalid/reader",
        ] {
            assert!(!report.contains(secret), "diagnostic leaked {secret}");
        }
    }

    #[test]
    fn redact_secrets_masks_every_non_empty_secret() {
        let secrets = vec!["abc".to_string(), String::new(), "xyz".to_string()];
        assert_eq!(
            redact_secrets("key=abc token=xyz other=abc", &secrets),
            "key=[REDACTED] token=[REDACTED] other=[REDACTED]"
        );
    }

    #[test]
    fn vid2_diagnostics_show_readiness_without_credentials_and_redact_log_secrets() {
        let mut config = (*CONFIG).clone();
        config.vid2.enabled = true;
        config.vid2.base_url = "https://videos.example.com:8443".to_string();
        config.vid2.api_key = "seeded-vid2-secret".to_string();
        config.vid2.width = 1344;
        config.vid2.height = 768;
        config.vid2.media_dir = "data/media/vid2".to_string();
        let report = format_vid2_diagnostics(&config);
        assert_eq!(
            report,
            "vid2_ready: yes\n\
vid2_base_url: https://videos.example.com:8443\n\
vid2_resolution: 1344x768\n\
vid2_media_dir: data/media/vid2\n"
        );
        assert!(!report.contains("seeded-vid2-secret"));
        let secrets = config
            .secret_values()
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        assert_eq!(
            redact_secrets("X-API-Key: seeded-vid2-secret", &secrets),
            "X-API-Key: [REDACTED]"
        );
        config.vid2.enabled = false;
        assert!(format_vid2_diagnostics(&config).starts_with("vid2_ready: no\n"));
    }
}
