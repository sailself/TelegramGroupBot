# Annual recap implementation review

**December 26, 2026 · Phase 1 + Phase 2 (local verification complete)**

The Python builder prepares a yearbook, group-personal portraits, opted-in DM portraits, style/OST prompts, and starter quiz questions from a read-only snapshot. A reviewer selects what to publish and explicitly approves which group-personal portraits may appear publicly in groups. The Rust bot serves the active edition without reading a year of chat history on each command. Group artwork is prepared offline; personal art and alternate styles can generate on demand with per-style caching.

The implementation lives under [scripts/recap_2026](../scripts/recap_2026/), [src/recaps](../src/recaps/), and [src/handlers/recap](../src/handlers/recap/). The original [design doc](annual-recap.md) keeps the historical rationale; where Phase 2 changed direction (direct in-group `/my2026` gated by `group_public`, dropped DM-to-group shares and `/vid`, added Style Switcher, Group OST, `/guess2026`, and hybrid encrypted DM Time Capsule), this document reflects the current code.

## What the owner saw

Group B's private preview, **《十一点，茶还热着》**, leads with activity totals and a verified quote. The painting clues start collapsed. The awards open by default, followed by compact rankings, memorable lines and a short closing story.

| Layer | What produced it |
| --- | --- |
| Snapshot | January 1 through December 24 inclusive, 358 complete days, 61 accounts, 130,149 eligible texts and captions, 38,367 direct replies between different accounts |
| Computed | Three accounts active every day, 512 replies among those three and four dates with a three-person reply cycle. Each date counts once regardless of the order of the replies |
| Editorial | A clock at eleven, three cups and a paper boat. The cover was generated separately from a scene description and inspected at 360 px. The tea house and its dialogue are imagined |
| Private edition | `tea_relay_v3` contains one group report with 13 sections, 10 tables, a pull quote and three artwork clues. The renderer adds the legend fold |

**What a rebuild reproduces.** The profiler computes the rankings. The pilot also used manually selected keywords, shortened display names, four checked excerpts, an extra reply-speed table and custom prose. The owner supplied the explanation about members living across timezones. The generator does not infer residence or sleeping habits. Running the profiler alone will produce a new draft without those editorial choices. Approval for this private preview does not authorize posting the named edition to a group.

## How a snapshot becomes an edition

1. **Choose the source and cutoff.** [archive.py](../scripts/recap_2026/archive.py) normalizes timestamps and selects records between local midnight on January 1 and midnight after the configured last day. The operator chooses the last complete day. A uses New York time, B uses `Asia/Shanghai` displayed as 北京时间（东八区）, and C uses Los Angeles time. Calendar boundaries follow local daylight saving rules.
2. **Separate authors and audiences.** Group metrics exclude empty text, commands, AI requests, synthetic records and configured bot or relay accounts. The snapshot lacks reliable bot flags, so the exclusion list matters. Reply edges require eligible endpoints within one chat. A group portrait's evidence contains the subject's own text. An opted-in DM prefers original audited input matched by chat, message and author, then falls back per message to recognized question wrappers. Ambiguous or enriched passages can be skipped. Audit coverage starts March 31.
3. **Write a draft.** [stories.py](../scripts/recap_2026/stories.py) and [rankings.py](../scripts/recap_2026/rankings.py) generate Chinese copy, a scene brief and motifs. Groups with at least five contributors outside the co-op theme get leaderboards. Mutual pairs need replies in both directions. Token totals use recorded provider usage. Signature phrases come from configured literal terms. Aliases default to numbered seats.
4. **Optionally run an editor.** [editor.py](../scripts/recap_2026/editor.py) validates one draft by default. An explicit run extracts observations, reduces them by quarter, writes a candidate and checks its citations with a critic. It saves checkpoints and a separate candidate, protects `cutoff`, `art_sha256`, and `group_public` from writer mutation, rejects `song_prompt` outside `group`, and preserves `scene_core`, `song_prompt`, `group_public`, and `quiz_questions` even when a Phase-1-only writer omits them. The [adapter guide](../scripts/recap_2026/EDITOR.md) describes local commands and opt-in Gemini processing. Local commands are trusted processes with no network sandbox. Replacing author IDs does not anonymize message text.
5. **Review and publish.** [recap.py](../scripts/recap_2026/recap.py) keeps scoped evidence chunks and an index beside editable drafts. The reviewer checks claims, aliases, quotes, audience, `group_public` consent, `song_prompt`, `quiz_questions`, and artwork. Approval checks evidence hashes, selected metrics, quote attribution and PNG structure. It binds a digest to each selected draft, evidence record and cover. Publishing repeats validation, writes the edition (including optional `quiz_questions`) and atomically replaces the pointer. Approval hashes detect changes; they cannot determine consent or prove that a joke is appropriate.

Keep transcripts, approval files, private mappings and credentials out of Git and deployment packages. The [operator guide](../scripts/recap_2026/README.md) includes commands for synthetic fixtures, profiling, approval, publication and rollback.

## What the normal bot does

[main.rs](../src/main.rs) dispatches commands, callbacks, and active DM capsule sessions. [recap.rs](../src/handlers/recap.rs) resolves the caller and source, applies access checks, and routes into [delivery.rs](../src/handlers/recap/delivery.rs), [style.rs](../src/handlers/recap/style.rs), [ost.rs](../src/handlers/recap/ost.rs), [guess.rs](../src/handlers/recap/guess.rs), and [capsule.rs](../src/handlers/recap/capsule.rs). The edition fixes the year at 2026. The report lookup key is `(scope_kind, chat_id, user_id)`.

| Entry point | Source key / gate | Destination & behavior |
| --- | --- | --- |
| `/group2026` in a group | `group`, current group, zero | Same group (preserving forum thread); collapsed clues; optional Style Switcher & Group OST buttons |
| `/my2026` in a group | `user_group`, current group, caller, `group_public == true` | Replies directly in the same group with all sections collapsed and compact plain-text fallback (omits folded bodies); legacy portraits without `group_public: true` fail closed |
| `/my2026` in a DM | `user_private`, caller, caller (`group_public` forbidden) | Caller’s DM with `protect_content(true)` |
| `/guess2026 [1-5] [--ranked]` | Group `quiz_questions`, `recap` + `guess2026` access, poll permissions | Native Telegram quiz polls with CSPRNG anti-repeat cycle and optional 30-minute ranked scoreboard (`"guess2026"`) |
| `/recap` | Requester-bound picker in the current chat | In groups: yearbook, in-group portrait, quiz launcher, and deep-link to DM Time Capsule. In DM: private portrait and Time Capsule menu |
| `🎨 换一种画风` (`recap:sp:*` / `recap:st:*`) | Report owner + `group_public` check on `user_group`, single-use picker claim | 4 curated style cards (`watercolor`, `ukiyoe`, `ghibli`, `pixel`) rendered from `scene_core` (fallback `image_prompt`) and cached per style |
| `🎵 生成/播放本群 2026 片尾曲` (`recap:ost`) | Group report, Gemini API, non-empty `GEMINI_MUSIC_MODEL`, `song_prompt` | Coalesced Lyria generation (180s timeout), replay/generation cooldowns, collapsed Telegram-only lyrics card, `cached_ost` reuse |
| `💌 2026 时光胶囊` / `/start capsule_2026` | DM only, `recap` access | Hybrid encrypted capsule (`RECAP_CAPSULE_KEY` standard mode + Argon2id passphrase mode) with honest in-memory disclosure, persistent lockout, and revision-bound create/replace/delete |
| `/recap_reload` | Owner DM only | Reload validated edition, `withdraw <negative-chat-id>`, or `resume <negative-chat-id> <new-edition-id>` |

DM-to-group share cards, the old group-to-DM private handoff (`getChatMember`), and `/vid` invocation were dropped. Bare `/start` retains its existing behavior.

### Storage, security, and delivery

- [RecapStore](../src/recaps.rs) loads `RECAP_DIR/2026/current.json`, defaulting to `data/recaps` as the root. [Edition validation](../src/recaps/edition.rs) checks the database digest, integrity, manifest, keys, `group_public` invariant, content, optional `quiz_questions`, and referenced PNGs. Normal startup tolerates a missing or invalid edition. The live message schema stays unchanged.
- [runtime.sqlite](../src/recaps/runtime.rs) uses `PRAGMA user_version = 4` (`PRAGMA secure_delete = ON`) and upgrades v1/v2/v3 databases transactionally, preserving editions, withdrawals, `suspended_editions`, `cached_media` (backfilling `style = 'default'`), `cached_ost`, and `capsules`. Time capsules work even before any edition is loaded and survive edition upgrades and rollbacks. Older binaries must not open a migrated v4 database; keep a consistent pre-upgrade backup before reverting binaries.
- **Time capsule hardening** ([capsule_crypto.rs](../src/recaps/capsule_crypto.rs), [capsule.rs](../src/handlers/recap/capsule.rs)):
  - Standard server-key mode uses a per-user SHA-256 subkey derived from `RECAP_CAPSULE_KEY` (32-byte hex or base64, redacted in logs) + ChaCha20-Poly1305. Passphrase mode (`口令加密模式（不保存口令）`) uses Argon2id (`m=19456,t=2,p=1` in `spawn_blocking`) + ChaCha20-Poly1305; passphrases are processed transiently in memory only and never persisted or logged (not advertised as zero-knowledge).
  - Active DM capsule sessions are intercepted in `dptree` **before** command dispatch. Claiming an entry calls `PendingEntryGuard::replace_without_timeout`, detaching the original 5-minute deadline so `Processing` cannot expire mid-operation and leak follow-up input to `bot.db` or auto-`/q`.
  - Prompts must be confirmed delivered before arming or advancing an input session; failed prompt sends leave no active session.
  - Creation (`ExpectedCapsule::Absent`), replacement (single-use revision-bound token + `UPDATE ... WHERE sealed_at = ? AND nonce = ?`), deletion (single-use revision-bound token + `DELETE ... WHERE sealed_at = ? AND nonce = ?`), and unlock-failure updates are all revision-bound.
  - Consecutive wrong passphrases persist in SQLite (`failed_unlocks`, `locked_until`: 15 min at 3, 60 min at 6+) with a 2s in-memory throttle and best-effort message deletion (including on too-fast and slash rejections).
- **Art & retry safety**: [Personal art](../src/handlers/recap/delivery/art.rs) and [style cards](../src/handlers/recap/style.rs) share the 10/hour, 60s-per-user budget and bounded vision check. [Delivery](../src/handlers/recap/delivery.rs), [style.rs](../src/handlers/recap/style.rs), [ost.rs](../src/handlers/recap/ost.rs), and [guess.rs](../src/handlers/recap/guess.rs) recheck withdrawal/edition currency before every send and again after every internal retry delay (`safe_retry_delay` or `RetryAfter`). Recognized rich-format rejection falls back to Telegram photo/split plain text (compact for in-group `/my2026`); recaps, style cards, and OST lyrics never use Telegraph.
- **Withdrawals & recovery**: `/my2026 withdraw confirm` blocks that portrait (and its quiz questions) across editions. `/recap_reload withdraw <group-id>` suspends the group, its portraits, OST, and quizzes; `/recap_reload resume <group-id> <new-edition-id>` lifts suspension only on a newly loaded reviewed edition while preserving individual withdrawals. Back up `runtime.sqlite` and `RECAP_CAPSULE_KEY` separately; losing or rotating the key makes existing standard-mode capsules undecryptable.

## Verification

```powershell
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python -B -m unittest discover -s scripts/recap_2026
# Optional owner-only offline preview fixture check
cargo run -- --check-recap-preview
```

All four suites (Rust formatting, strict all-target Clippy, Rust unit tests including capsule deadline/revision/prompt-failure and retry-delay withdrawal tests, and Python offline/editor regression tests) cover the Phase 1 and Phase 2 flows. Before production rollout: pull the final post-Dec-31 snapshot, confirm exclusions and display aliases, set `"group_public": true` only on reviewed group-personal portraits intended for in-group display, verify `lyria-4` Chinese lyrics in live testing, and configure/back up a dedicated production `RECAP_CAPSULE_KEY`.
