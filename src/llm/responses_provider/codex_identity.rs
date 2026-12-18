//! Who a Codex request is sent as, and the reasoning effort it uses.

use anyhow::{anyhow, Result};
use tracing::warn;

use crate::config::{ThirdPartyModelConfig, ThirdPartyProvider};
use crate::llm::runtime_models::CodexSelectedModelRecord;

/// Who a Codex request is sent as and how it reasons, resolved once per turn
/// from the active login and the catalog. Every request of the turn (tool-loop
/// iterations, retries) reuses it; the only later check is that the login
/// still belongs to `account_id` when the request headers are resolved.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CodexRequestIdentity {
    pub(crate) account_id: String,
    /// Catalog record bound to this account for the requested model: the
    /// selected alias's record, or the explicit record the caller resolved.
    /// `None` for foreign slugs, which carry no metadata.
    pub(crate) record: Option<CodexSelectedModelRecord>,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) use_responses_lite: bool,
}

impl CodexRequestIdentity {
    /// The execution snapshot is authoritative even when it has no metadata.
    pub(crate) fn resolve_pinned(
        model_config: &ThirdPartyModelConfig,
        record: Option<&CodexSelectedModelRecord>,
        reasoning_override: Option<&str>,
    ) -> Result<Option<Self>> {
        if model_config.provider != ThirdPartyProvider::OpenAICodex {
            return Ok(None);
        }
        let account_id = crate::llm::runtime_models::current_codex_account_id()
            .ok_or_else(|| anyhow!("Codex auth token does not include a ChatGPT account id"))?;
        Self::resolve_with(model_config, record, None, &account_id, reasoning_override).map(Some)
    }

    pub(super) fn resolve_with(
        model_config: &ThirdPartyModelConfig,
        explicit_record: Option<&CodexSelectedModelRecord>,
        selected_record: Option<&CodexSelectedModelRecord>,
        account_id: &str,
        reasoning_override: Option<&str>,
    ) -> Result<Self> {
        let account_id = account_id.trim();
        if account_id.is_empty() {
            return Err(anyhow!(
                "Codex auth token does not include a ChatGPT account id"
            ));
        }
        let record = match explicit_record.or(selected_record) {
            Some(record) => {
                if record.slug != model_config.model {
                    return Err(anyhow!(
                        "The Codex model metadata does not match the requested model"
                    ));
                }
                if record.account_id.as_deref().map(str::trim) != Some(account_id) {
                    return Err(anyhow!(
                        "The active ChatGPT account changed; retry the request"
                    ));
                }
                Some(record.clone())
            }
            None => None,
        };
        let reasoning_effort =
            effective_reasoning_effort(&model_config.model, record.as_ref(), reasoning_override);
        let use_responses_lite = record
            .as_ref()
            .is_some_and(|record| record.use_responses_lite);
        Ok(Self {
            account_id: account_id.to_string(),
            record,
            reasoning_effort,
            use_responses_lite,
        })
    }
}

/// Normalizes Codex UI-only reasoning aliases (`ultra`, `persistent`) to
/// the concrete `reasoning.effort` string expected on the Responses wire.
fn resolve_wire_reasoning_effort(
    effort: String,
    record: Option<&CodexSelectedModelRecord>,
) -> String {
    if effort.eq_ignore_ascii_case("persistent") {
        return "disabled".to_string();
    }
    if effort.eq_ignore_ascii_case("ultra") {
        if let Some(record) = record {
            let from_multi_agent = record
                .multi_agent_reasoning_effort
                .as_deref()
                .map(str::trim)
                .filter(|value| {
                    !value.is_empty()
                        && !crate::llm::openai_codex::is_codex_ui_only_reasoning_effort(value)
                        && (record.supported_reasoning_levels.is_empty()
                            || record
                                .supported_reasoning_levels
                                .iter()
                                .any(|option| option.effort.eq_ignore_ascii_case(value)))
                })
                .map(str::to_ascii_lowercase);
            if let Some(resolved) = from_multi_agent {
                return resolved;
            }
            if let Some(max_level) = record
                .supported_reasoning_levels
                .iter()
                .find(|option| option.effort.eq_ignore_ascii_case("max"))
            {
                return max_level.effort.trim().to_ascii_lowercase();
            }
            if let Some(last_native) =
                record
                    .supported_reasoning_levels
                    .iter()
                    .rev()
                    .find(|option| {
                        let candidate = option.effort.trim();
                        !candidate.is_empty()
                            && !crate::llm::openai_codex::is_codex_ui_only_reasoning_effort(
                                candidate,
                            )
                    })
            {
                return last_native.effort.trim().to_ascii_lowercase();
            }
        }
        return "medium".to_string();
    }
    effort.to_ascii_lowercase()
}

/// The `reasoning.effort` to send for `model`: the caller's override when the
/// catalog record supports it (or when no record is known, for foreign slugs),
/// otherwise the operator's selected level, then the catalog default.
pub(crate) fn effective_reasoning_effort(
    model: &str,
    record: Option<&CodexSelectedModelRecord>,
    reasoning_override: Option<&str>,
) -> Option<String> {
    let record = record.filter(|record| record.slug == model);
    let catalog_level = record.and_then(|record| {
        record
            .selected_reasoning_level
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .or_else(|| {
                record
                    .default_reasoning_level
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
            })
            .map(|value| resolve_wire_reasoning_effort(value.to_string(), Some(record)))
    });
    let Some(requested) = reasoning_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return catalog_level;
    };

    if let Some(record) = record {
        let supported = record.supported_reasoning_levels.is_empty()
            || record
                .supported_reasoning_levels
                .iter()
                .any(|option| option.effort.eq_ignore_ascii_case(requested));
        if !supported {
            warn!(
                "Reasoning override '{}' is not supported by Codex model '{}'; using the catalog level",
                requested, record.slug
            );
            return catalog_level;
        }
    }

    Some(resolve_wire_reasoning_effort(requested.to_string(), record))
}
