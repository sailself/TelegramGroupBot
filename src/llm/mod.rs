pub mod analytics;
pub(crate) mod answer_preview;
pub mod audit;
pub mod brave_search;
pub mod codex_gif;
pub mod codex_image;
pub mod codex_quota;
pub mod codex_selected_model;
pub mod exa_search;
pub mod gemini;
mod gif_artifacts;
mod gif_spritesheet;
pub mod img2_image;
pub mod jina_search;
pub mod media;
pub mod openai_codex;
pub mod prompting;
pub(crate) mod resolved_model;
pub mod responses_provider;
pub mod runtime_models;
pub mod text_model;
pub mod third_party;
pub mod tool_loop;
pub mod tool_prompts;
pub mod tool_runtime;
pub mod transport;
pub mod vid2_video;
pub mod web_search;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum CodexPromptStyle {
    #[default]
    TaskSpecific,
    FreeformAnswer,
}

pub use audit::{audit_context_from_id, LlmAuditContext};
pub use codex_image::{generate_image_with_codex, CodexImageConfig};
pub use gemini::{
    call_gemini, call_gemini_with_tool_runtime, generate_image_with_gemini,
    generate_music_with_lyria, generate_video_with_omni, GeminiCallRequest, GeminiImageConfig,
    VideoGenerationError, VideoGenerationRequest, VideoTask,
};
pub use img2_image::generate_image_with_img2;
pub use third_party::{call_third_party_with_reasoning_config, ThirdPartyCallOptions};
