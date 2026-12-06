//! Step-model resolution and the single-call primitive used by pipeline
//! phases (claim extraction, query planning, reflection, chunk summaries).

use std::time::Duration;
use tokio::time::Instant;

use anyhow::{anyhow, Result};
use serde::de::DeserializeOwned;
use serde_json::Value;
use tracing::{debug, warn};

use crate::config::{
    parse_third_party_model_id, ThirdPartyModelConfig, ThirdPartyProvider, CONFIG,
};
use crate::llm::call_third_party_with_reasoning_config;
use crate::llm::gemini::call_gemini_model_simple;
use crate::llm::media::MediaFile;
use crate::llm::resolved_model::{ModelCatalogSnapshot, ResolvedTextModel};
use crate::llm::runtime_models::ResolvedExplicitCodexModel;
use crate::llm::text_model::MODEL_GEMINI;
use crate::llm::LlmAuditContext;

/// Model used for cheap orchestration steps inside a pipeline.
#[derive(Debug, Clone)]
pub enum StepModel {
    Gemini {
        model: String,
    },
    ThirdParty {
        config: ThirdPartyModelConfig,
        reasoning_override: Option<String>,
        explicit_codex: Option<Box<ResolvedExplicitCodexModel>>,
    },
}

impl StepModel {
    pub fn display_name(&self) -> String {
        match self {
            StepModel::Gemini { model } => model.clone(),
            StepModel::ThirdParty {
                config,
                reasoning_override,
                ..
            } => match reasoning_override {
                Some(level) => format!("{} {}", config.model, level),
                None => config.model.clone(),
            },
        }
    }
}

/// Resolve the step model for a pipeline whose final answer uses
/// `final_model_id`. `AGENT_STEP_MODEL` wins when set; otherwise the step
/// model is derived: a Codex/OpenAI final model runs steps on itself with the
/// `AGENT_STEP_REASONING` per-call override, a Gemini final model uses
/// `GEMINI_LITE_MODEL`, and other providers reuse the final model as-is.
pub async fn resolve_step_model(final_model: &ResolvedTextModel) -> Result<StepModel> {
    let final_model_id = final_model.model_id();
    let step_model = if CONFIG.agents.step_model.trim().is_empty() {
        let lookup = |id: &str| {
            (id == final_model_id)
                .then(|| final_model.config().cloned())
                .flatten()
        };
        let mut step_model = resolve_step_model_value(
            "",
            &CONFIG.agents.step_reasoning,
            final_model_id,
            &CONFIG.gemini.lite_model,
            &CONFIG.gemini.model,
            CONFIG.gemini_api_available(),
            lookup,
        )?;
        if let StepModel::ThirdParty {
            config,
            explicit_codex,
            ..
        } = &mut step_model
        {
            if config.id == final_model_id {
                *explicit_codex = final_model.explicit_codex().cloned().map(Box::new);
            }
        }
        step_model
    } else {
        let mut snapshot = ModelCatalogSnapshot::load();
        let lookup = |id: &str| {
            if id == final_model_id {
                final_model.config().cloned()
            } else {
                snapshot.config(id).cloned()
            }
        };
        let mut step_model = resolve_step_model_value(
            step_model_setting(
                &CONFIG.agents.step_model,
                snapshot.codex_quota_until.is_some(),
                lookup,
            ),
            &CONFIG.agents.step_reasoning,
            final_model_id,
            &CONFIG.gemini.lite_model,
            &CONFIG.gemini.model,
            CONFIG.gemini_api_available(),
            lookup,
        )?;
        if let StepModel::ThirdParty {
            config,
            explicit_codex,
            ..
        } = &mut step_model
        {
            if config.id == final_model_id {
                *explicit_codex = final_model.explicit_codex().cloned().map(Box::new);
            } else if snapshot.config(&config.id).is_some() {
                let resolved = ResolvedTextModel::prepare(&config.id, &mut snapshot, None).await?;
                *config = resolved
                    .config()
                    .expect("resolved third-party step config")
                    .clone();
                *explicit_codex = resolved.explicit_codex().cloned().map(Box::new);
            }
        }
        step_model
    };

    debug!(
        "agent step model resolved: {} (final model {})",
        step_model.display_name(),
        final_model_id
    );
    Ok(step_model)
}

/// `AGENT_STEP_MODEL` as it applies now. A Codex step model cannot run during
/// a quota hold, so it reads as unset: the step model is then derived from the
/// final model instead of every step failing.
fn step_model_setting(
    configured: &str,
    codex_on_hold: bool,
    lookup: impl Fn(&str) -> Option<ThirdPartyModelConfig>,
) -> &str {
    let configured = configured.trim();
    let is_codex = configured.eq_ignore_ascii_case("openai-codex")
        || matches!(
            parse_third_party_model_id(configured),
            Some((ThirdPartyProvider::OpenAICodex, _))
        )
        || lookup(configured)
            .is_some_and(|config| config.provider == ThirdPartyProvider::OpenAICodex);
    if codex_on_hold && is_codex {
        debug!("AGENT_STEP_MODEL '{configured}' is on a Codex quota hold; deriving the step model");
        return "";
    }
    configured
}

fn resolve_step_model_value(
    agent_step_model: &str,
    agent_step_reasoning: &str,
    final_model_id: &str,
    gemini_lite_model: &str,
    gemini_model: &str,
    gemini_available: bool,
    lookup: impl Fn(&str) -> Option<ThirdPartyModelConfig>,
) -> Result<StepModel> {
    let reasoning = Some(agent_step_reasoning.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_string);

    let explicit = agent_step_model.trim();
    if !explicit.is_empty() {
        if explicit.eq_ignore_ascii_case(MODEL_GEMINI) {
            if gemini_available {
                return Ok(StepModel::Gemini {
                    model: pick_gemini_step_model(gemini_lite_model, gemini_model)?,
                });
            }
            warn!("AGENT_STEP_MODEL=gemini but Gemini is unavailable; deriving the step model");
        } else if let Some(config) = lookup(explicit) {
            let reasoning_override = responses_reasoning(&config, reasoning.clone());
            return Ok(StepModel::ThirdParty {
                config,
                reasoning_override,
                explicit_codex: None,
            });
        } else if let Some((ThirdPartyProvider::OpenAICodex, slug)) =
            parse_third_party_model_id(explicit)
        {
            // Foreign Codex slug (e.g. openai-codex:gpt-5.4-mini): synthesize a
            // config — the backend rejects unknown slugs, and step callers fall
            // back when that happens.
            return Ok(StepModel::ThirdParty {
                config: ThirdPartyModelConfig {
                    id: explicit.to_string(),
                    provider: ThirdPartyProvider::OpenAICodex,
                    name: slug.to_string(),
                    model: slug.to_string(),
                    image: true,
                    video: false,
                    audio: false,
                    tools: false,
                },
                reasoning_override: reasoning,
                explicit_codex: None,
            });
        } else {
            warn!(
                "AGENT_STEP_MODEL '{}' did not resolve to a runtime model; deriving the step model",
                explicit
            );
        }
    }

    if final_model_id.eq_ignore_ascii_case(MODEL_GEMINI) {
        if gemini_available {
            return Ok(StepModel::Gemini {
                model: pick_gemini_step_model(gemini_lite_model, gemini_model)?,
            });
        }
        return Err(anyhow!(
            "Gemini is the final model but unavailable; no step model"
        ));
    }

    if let Some(config) = lookup(final_model_id) {
        let reasoning_override = responses_reasoning(&config, reasoning);
        return Ok(StepModel::ThirdParty {
            config,
            reasoning_override,
            explicit_codex: None,
        });
    }

    if gemini_available {
        return Ok(StepModel::Gemini {
            model: pick_gemini_step_model(gemini_lite_model, gemini_model)?,
        });
    }

    Err(anyhow!(
        "No agent step model available for final model '{final_model_id}'"
    ))
}

fn pick_gemini_step_model(lite: &str, standard: &str) -> Result<String> {
    let lite = lite.trim();
    if !lite.is_empty() {
        return Ok(lite.to_string());
    }
    let standard = standard.trim();
    if !standard.is_empty() {
        return Ok(standard.to_string());
    }
    Err(anyhow!("No Gemini model configured for agent steps"))
}

/// Per-call reasoning overrides only mean something to Responses-provider
/// models; other providers get `None` so the request payload is untouched.
pub(crate) fn responses_reasoning(
    config: &ThirdPartyModelConfig,
    reasoning: Option<String>,
) -> Option<String> {
    matches!(
        config.provider,
        ThirdPartyProvider::OpenAI | ThirdPartyProvider::OpenAICodex
    )
    .then_some(reasoning)
    .flatten()
}

fn json_output_instruction(schema: &Value) -> String {
    format!(
        "Respond with ONLY a single valid JSON object matching this JSON Schema — no prose, no Markdown code fences:\n{schema}"
    )
}

/// Run one bounded step call (no tools). With a schema, Gemini gets a native
/// `responseJsonSchema` while Responses/chat providers get a prompt-level JSON
/// instruction; parse the result with [`parse_lenient_json`] either way.
pub struct StepCallRequest<'a> {
    pub step_model: &'a StepModel,
    pub system_prompt: &'a str,
    pub user_content: &'a str,
    pub media_files: &'a [MediaFile],
    pub json_schema: Option<&'a Value>,
    pub response_title: &'a str,
    pub system_prompt_label: Option<&'a str>,
    pub audit_context: Option<&'a LlmAuditContext>,
}

pub async fn call_step_text(request: StepCallRequest<'_>) -> Result<String> {
    let StepCallRequest {
        step_model,
        system_prompt,
        user_content,
        media_files,
        json_schema,
        response_title,
        system_prompt_label,
        audit_context,
    } = request;
    match step_model {
        StepModel::Gemini { model } => {
            let result = call_gemini_model_simple(
                model,
                system_prompt,
                user_content,
                (!media_files.is_empty()).then(|| media_files.to_vec()),
                json_schema,
                system_prompt_label,
                audit_context,
                response_title,
            )
            .await?;
            Ok(result.text)
        }
        StepModel::ThirdParty {
            config,
            reasoning_override,
            explicit_codex,
        } => {
            let system_prompt = match json_schema {
                Some(schema) => {
                    format!("{system_prompt}\n\n{}", json_output_instruction(schema))
                }
                None => system_prompt.to_string(),
            };
            call_third_party_with_reasoning_config(
                &system_prompt,
                user_content,
                config,
                response_title,
                media_files,
                None,
                crate::llm::ThirdPartyCallOptions::new(
                    audit_context,
                    crate::llm::CodexPromptStyle::TaskSpecific,
                )
                .with_reasoning_override(reasoning_override.as_deref())
                .with_explicit_codex_model(explicit_codex.as_deref()),
            )
            .await
        }
    }
}

/// Lenient JSON extraction for model output: direct parse, then with code
/// fences stripped, then the first `{` through the last `}`.
pub fn parse_lenient_json<T: DeserializeOwned>(text: &str) -> Option<T> {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str::<T>(trimmed) {
        return Some(value);
    }

    let unfenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|value| value.strip_suffix("```"))
        .map(str::trim);
    if let Some(candidate) = unfenced {
        if let Ok(value) = serde_json::from_str::<T>(candidate) {
            return Some(value);
        }
    }

    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    (start < end)
        .then(|| &trimmed[start..=end])
        .and_then(|candidate| serde_json::from_str::<T>(candidate).ok())
}

/// One absolute deadline, shared by every phase and legacy fallback.
#[derive(Clone, Copy)]
pub struct WallClock {
    started_at: Instant,
    deadline: Instant,
}
impl WallClock {
    pub fn start() -> Self {
        Self::for_budget(Duration::from_secs(CONFIG.agents.max_wall_clock_secs))
    }
    pub(crate) fn for_budget(budget: Duration) -> Self {
        let started_at = Instant::now();
        Self {
            started_at,
            deadline: started_at + budget,
        }
    }
    /// Resolve the budget from the native model roles this pipeline will call.
    /// The original start instant is retained, including time spent selecting a model.
    pub(crate) fn for_gemini_pipeline(self, native_gemini: bool, use_pro: bool) -> Self {
        self.with_pipeline_budget(
            native_gemini,
            use_pro,
            &CONFIG.gemini,
            CONFIG.agents.max_wall_clock_secs,
        )
    }
    fn with_pipeline_budget(
        self,
        native_gemini: bool,
        use_pro: bool,
        gemini: &crate::config::GeminiConfig,
        normal_secs: u64,
    ) -> Self {
        let mut models = Vec::new();
        if native_gemini {
            // Main and Lite are reachable through steps and provider fallback even
            // when the final answer targets Pro. Third-party pipelines stay bounded
            // by the general budget regardless of Gemini configuration.
            models.extend([gemini.model.as_str(), gemini.lite_model.as_str()]);
            if use_pro {
                models.push(gemini.pro_model.as_str());
            }
        }
        self.with_model_budget(&models, normal_secs, gemini.argon_max_wall_clock_secs)
    }
    fn with_model_budget(self, models: &[&str], normal_secs: u64, argon_secs: u64) -> Self {
        let seconds = if models
            .iter()
            .any(|model| crate::config::is_gemini_argon_model(model))
        {
            argon_secs
        } else {
            normal_secs
        };
        Self {
            deadline: self.started_at + Duration::from_secs(seconds),
            ..self
        }
    }
    pub fn remaining(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }
    pub fn exceeded(&self) -> bool {
        self.remaining().is_zero()
    }
    pub fn check(&self) -> Result<()> {
        if self.exceeded() {
            return Err(crate::utils::timing::OperationDeadlineExceeded.into());
        }
        Ok(())
    }
    pub async fn run<T>(&self, work: impl std::future::Future<Output = Result<T>>) -> Result<T> {
        if self.exceeded() {
            return Err(crate::utils::timing::OperationDeadlineExceeded.into());
        }
        let result = tokio::time::timeout_at(self.deadline, work)
            .await
            .map_err(|_| anyhow::Error::from(crate::utils::timing::OperationDeadlineExceeded))?;
        if self.exceeded() {
            return Err(crate::utils::timing::OperationDeadlineExceeded.into());
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize, PartialEq)]
    struct Sample {
        answer: String,
    }

    fn config(provider: ThirdPartyProvider, model: &str) -> ThirdPartyModelConfig {
        ThirdPartyModelConfig {
            id: format!("{}:{}", provider.as_str(), model),
            provider,
            name: model.to_string(),
            model: model.to_string(),
            image: false,
            video: false,
            audio: false,
            tools: true,
        }
    }

    #[test]
    fn lenient_json_parses_raw_fenced_and_embedded() {
        let expected = Sample {
            answer: "ok".to_string(),
        };
        assert_eq!(
            parse_lenient_json::<Sample>(r#"{"answer":"ok"}"#).as_ref(),
            Some(&expected)
        );
        assert_eq!(
            parse_lenient_json::<Sample>("```json\n{\"answer\":\"ok\"}\n```").as_ref(),
            Some(&expected)
        );
        assert_eq!(
            parse_lenient_json::<Sample>("Here you go: {\"answer\":\"ok\"} hope it helps").as_ref(),
            Some(&expected)
        );
        assert_eq!(parse_lenient_json::<Sample>("no json here"), None);
        assert_eq!(parse_lenient_json::<Sample>("{broken"), None);
    }

    #[test]
    fn derives_codex_step_model_with_low_reasoning() {
        let codex = config(ThirdPartyProvider::OpenAICodex, "gpt-5.5");
        let resolved = resolve_step_model_value(
            "",
            "low",
            "openai-codex:selected",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
            true,
            |id| (id == "openai-codex:selected").then(|| codex.clone()),
        )
        .expect("step model should resolve");

        match resolved {
            StepModel::ThirdParty {
                config,
                reasoning_override,
                ..
            } => {
                assert_eq!(config.model, "gpt-5.5");
                assert_eq!(reasoning_override.as_deref(), Some("low"));
            }
            other => panic!("unexpected step model: {other:?}"),
        }
    }

    #[test]
    fn derives_gemini_lite_for_gemini_final_model() {
        let resolved = resolve_step_model_value(
            "",
            "low",
            "gemini",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
            true,
            |_| None,
        )
        .expect("step model should resolve");

        match resolved {
            StepModel::Gemini { model } => assert_eq!(model, "gemini-flash-lite-latest"),
            other => panic!("unexpected step model: {other:?}"),
        }
    }

    #[test]
    fn non_responses_providers_get_no_reasoning_override() {
        let nvidia = config(ThirdPartyProvider::Nvidia, "qwen/qwen3.5-397b-a17b");
        let resolved = resolve_step_model_value(
            "",
            "low",
            "nvidia:qwen/qwen3.5-397b-a17b",
            "",
            "",
            false,
            |id| (id == "nvidia:qwen/qwen3.5-397b-a17b").then(|| nvidia.clone()),
        )
        .expect("step model should resolve");

        match resolved {
            StepModel::ThirdParty {
                reasoning_override, ..
            } => assert_eq!(reasoning_override, None),
            other => panic!("unexpected step model: {other:?}"),
        }
    }

    #[test]
    fn explicit_foreign_codex_slug_synthesizes_config() {
        let resolved = resolve_step_model_value(
            "openai-codex:gpt-5.4-mini",
            "low",
            "openai-codex:selected",
            "",
            "",
            false,
            |_| None,
        )
        .expect("step model should resolve");

        match resolved {
            StepModel::ThirdParty {
                config,
                reasoning_override,
                ..
            } => {
                assert_eq!(config.provider, ThirdPartyProvider::OpenAICodex);
                assert_eq!(config.model, "gpt-5.4-mini");
                assert_eq!(reasoning_override.as_deref(), Some("low"));
            }
            other => panic!("unexpected step model: {other:?}"),
        }
    }

    #[test]
    fn quota_hold_unsets_a_codex_step_model() {
        let selected = config(ThirdPartyProvider::OpenAICodex, "gpt-6-astra");
        let lookup = |id: &str| (id == "openai-codex:selected").then(|| selected.clone());

        // A foreign slug, the selected alias, and the bare provider name.
        for configured in [
            " openai-codex:gpt-6-luna ",
            "openai-codex:selected",
            "openai-codex",
        ] {
            assert_eq!(
                step_model_setting(configured, true, lookup),
                "",
                "{configured}"
            );
            assert_eq!(
                step_model_setting(configured, false, lookup),
                configured.trim(),
                "{configured}"
            );
        }
    }

    #[test]
    fn quota_hold_keeps_a_step_model_that_is_not_codex() {
        let nvidia = config(ThirdPartyProvider::Nvidia, "qwen/qwen3.5-397b-a17b");
        let lookup = |id: &str| (id == "nvidia:qwen/qwen3.5-397b-a17b").then(|| nvidia.clone());

        for configured in ["nvidia:qwen/qwen3.5-397b-a17b", "gemini", ""] {
            assert_eq!(
                step_model_setting(configured, true, lookup),
                configured,
                "{configured}"
            );
        }
    }

    #[test]
    fn unresolvable_setup_errors_out() {
        let result =
            resolve_step_model_value("", "low", "openrouter:not-loaded", "", "", false, |_| None);
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod deadline_tests {
    use super::*;
    #[tokio::test(start_paused = true)]
    async fn native_argon_budget_preserves_selection_elapsed_time_and_provider_boundary() {
        let mut gemini = CONFIG.gemini.clone();
        gemini.model = "gemini-3.8-flash".into();
        gemini.pro_model = "gemini-4-argon".into();
        gemini.lite_model = "gemini-3.5-flash-lite".into();
        gemini.argon_max_wall_clock_secs = 1800;
        let clock = WallClock::for_budget(Duration::from_secs(480));
        tokio::time::advance(Duration::from_secs(20)).await;
        assert_eq!(
            clock
                .with_pipeline_budget(true, true, &gemini, 480)
                .remaining(),
            Duration::from_secs(1780)
        );
        assert_eq!(
            clock
                .with_pipeline_budget(true, false, &gemini, 480)
                .remaining(),
            Duration::from_secs(460)
        );
        // Codex/third-party requests never inherit the configured Argon allowance.
        assert_eq!(
            clock
                .with_pipeline_budget(false, true, &gemini, 480)
                .remaining(),
            Duration::from_secs(460)
        );
        gemini.pro_model = "gemini-3.8-flash".into();
        gemini.lite_model = "gemini-4-argon".into();
        let fallback_clock = clock.with_pipeline_budget(true, false, &gemini, 480);
        assert_eq!(fallback_clock.remaining(), Duration::from_secs(1780));
        tokio::time::advance(Duration::from_secs(1779)).await;
        let error = fallback_clock
            .run(async {
                tokio::time::sleep(Duration::from_secs(2)).await;
                Ok(())
            })
            .await
            .unwrap_err();
        assert!(error.is::<crate::utils::timing::OperationDeadlineExceeded>());
    }

    #[tokio::test(start_paused = true)]
    async fn fallback_inherits_remaining_deadline() {
        let clock = WallClock::for_budget(Duration::from_secs(10));
        let error = clock
            .run(async {
                tokio::time::sleep(Duration::from_secs(7)).await;
                assert_eq!(clock.remaining(), Duration::from_secs(3));
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(())
            })
            .await
            .unwrap_err();
        assert!(error.is::<crate::utils::timing::OperationDeadlineExceeded>());
    }
    #[tokio::test(start_paused = true)]
    async fn expired_deadline_does_not_start_fallback() {
        let clock = WallClock::for_budget(Duration::ZERO);
        let mut started = false;
        assert!(clock
            .run(async {
                started = true;
                Ok(())
            })
            .await
            .is_err());
        assert!(!started);
    }
}
