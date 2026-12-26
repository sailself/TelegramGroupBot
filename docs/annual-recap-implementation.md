# Annual recap implementation review

**December 25, 2026 · Local pilot · Base commit `cbf99f4`**

The Python builder prepares a yearbook from a read-only snapshot. A reviewer selects what to publish. The Rust bot serves the selected edition without reading a year of chat history on each command. Group artwork is prepared offline. A personal portrait can generate art on its first open.

**Review the working tree, including untracked files.** Most new code lives under [scripts/recap_2026](../scripts/recap_2026/), [src/recaps](../src/recaps/) and [src/handlers/recap](../src/handlers/recap/). A plain `git diff` misses those files and their parent modules. The [design](annual-recap.md) also describes future ideas. This document describes the code available for review.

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
4. **Optionally run an editor.** [editor.py](../scripts/recap_2026/editor.py) validates one draft by default. An explicit run extracts observations, reduces them by quarter, writes a candidate and checks its citations with a critic. It saves checkpoints and a separate candidate. The [adapter guide](../scripts/recap_2026/EDITOR.md) describes local commands and opt-in Gemini processing. Local commands are trusted processes with no network sandbox. Replacing author IDs does not anonymize message text.
5. **Review and publish.** [recap.py](../scripts/recap_2026/recap.py) keeps scoped evidence chunks and an index beside editable drafts. The reviewer checks claims, aliases, quotes, audience and artwork. Approval checks evidence hashes, selected metrics, quote attribution and PNG structure. It binds a digest to each selected draft, evidence record and cover. Publishing repeats validation, writes the edition and atomically replaces the pointer. Approval hashes detect changes. They cannot determine consent or prove that a joke is appropriate.

Keep transcripts, approval files, private mappings and credentials out of Git and deployment packages. The [operator guide](../scripts/recap_2026/README.md) includes commands for synthetic fixtures, profiling, approval, publication and rollback.

## What the normal bot does

[main.rs](../src/main.rs) dispatches commands and callbacks. [recap.rs](../src/handlers/recap.rs) resolves the caller and source, applies access checks and handles the private handoff. The edition fixes the year at 2026. The lookup key is `(scope_kind, chat_id, user_id)`.

| Command | Source key | Destination |
| --- | --- | --- |
| `/group2026` in a group | `group`, current group, zero | Same group, preserving the forum thread when present |
| `/my2026` in a group | `user_group`, current group, caller | Caller’s protected DM |
| `/my2026` in a DM | `user_private`, caller, caller | Caller’s protected DM |
| `/recap` | Requester-bound, single-use picker in the current chat | Same routes as the shortcuts. Availability is checked on selection |
| `/recap_reload` | Owner DM only | Load a validated edition, keeping the current one if reload fails |

The group portrait requires a positive membership lookup. When a DM cannot start, the bot sends a neutral placeholder and checks Telegram's ephemeral response before adding a private link. The link expires after five minutes and is bound to the caller, group, edition and report. Redemption checks the private sender, access, current membership and withdrawal status before consuming the token. A restart clears pending links. Bare `/start` retains its existing behavior.

### Storage and delivery

- [RecapStore](../src/recaps.rs) loads `RECAP_DIR/2026/current.json`, defaulting to `data/recaps` as the root. [Edition validation](../src/recaps/edition.rs) checks the database digest, integrity, manifest, keys, content and referenced PNGs. The bot retains validated reports in memory. Normal startup tolerates a missing or invalid edition. The live message schema stays unchanged.
- [runtime.sqlite](../src/recaps/runtime.rs) records immutable edition ID bindings, withdrawals and Telegram file references with their legends. A per-report lock serializes concurrent opens. Cache keys include the bot, edition, chat and subject. A new edition starts cold. Reusing an ID with a different database digest fails. Rollback restores an older pointer while preserving runtime state.
- [Personal art](../src/handlers/recap/delivery/art.rs) uses the configured image helper with the approved brief. The process admits ten generation attempts per hour with a 60-second per-user cooldown. A 120-second image timeout and 15-second vision timeout exclude queue and delivery time. Verification receives the image and object labels with tools disabled. Only confirmed motifs appear as visible clues. Others become inspiration. Provider retries and quota fallback may still occur inside the helpers.
- [Delivery](../src/handlers/recap/delivery.rs) checks the destination and rechecks access to the report. [Rendering](../src/handlers/recap/delivery/render.rs) builds native Telegram blocks. Recognized rich-format rejection allows a photo and split plain text, retaining table rows. Uncertain sends stop to avoid duplicates. Recaps never use Telegraph.
- `/my2026 withdraw confirm` blocks that personal report across editions. The owner can suspend an entire source group with `/recap_reload withdraw <group-id>`. A personal withdrawal does not rewrite a group report or erase delivered messages. Shared content requires editorial removal and a rebuild. There is currently no in-chat undo.

## What was actually tested

**Owner-only preview.** The test bot could not access Group B. [preview.rs](../src/handlers/recap/preview.rs) uses a separate directory, bot binding and whitelisted owner DM. It accepts one reviewed group report. It never starts the normal dispatcher or opens the chat database. Only one polling process should use the test token.

Earlier previews reached Telegram. Two subsequent requests reached the listener but failed with a generic error. A direct private resend confirmed all ten tables and the revised clock label. The updated listener caches the photo, retries failed connection establishment and short explicit flood waits, and records sanitized failure categories. The original cause remains unknown. The direct resend and mocked retry test do not establish that a live cached resend has succeeded through the updated listener.

**Local checks.** The last Rust run passed 1,036 tests with three existing ignored tests. Build, formatting and strict all-target Clippy passed. All 18 Python tests passed. The local preview passed offline validation. No production rollout occurred.

```powershell
git status --short --untracked-files=all
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo build --locked
cargo test --locked
python -B -m unittest discover -s scripts/recap_2026
# Requires the ignored local fixture and test bot configuration
cargo run -- --check-recap-preview
```

## Questions for a quick review

1. **Isolation.** Can a stale callback, replayed link, membership change or withdrawal during generation expose a report to another reader? Check the final send and every fallback.
2. **Evidence.** Can pasted text survive DM cleanup? Can edited rankings, credit lines or prose disagree with the underlying evidence despite passing approval? Inspect ties and truncated rankings.
3. **Operations.** How should a rebuilt group resume after a persistent suspension? What happens if a reload races with a cache write or a rollback? Check the differing retry behavior of the preview and normal delivery paths.
4. **Launch gaps.** Verify actual group permissions, a first-time Telegram DM handoff, live personal art and vision latency, and cached delivery. Other group covers, sharing, capsules, style switching and multimedia remain outside this pilot.
