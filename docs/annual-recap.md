# The Year We Lived · 群聊年鉴

> **Phase 2 status note (December 26, 2026).** This document captures the original design and pilot rationale. For current implementation behavior, see the [implementation review](annual-recap-implementation.md) and [builder guide](../scripts/recap_2026/README.md). Key Phase 2 changes: `/my2026` in a group now replies directly in-group with collapsed sections and compact plain-text fallback (requiring explicit `"group_public": true`), DM-to-group share cards and `/vid` invocation were dropped, and Style Switcher, Group OST, `/guess2026`, and the hybrid encrypted DM-only Time Capsule (`runtime.sqlite` v4) were added.

For the current code, live-test boundaries and review questions, start with the [implementation review](annual-recap-implementation.md).

**Revision 3.3 · December 25, 2026 · Awards and rankings**

**Group editorial direction.** Lead with the numbers and a recognizable quote. Keep awards visible, put ranked tables in compact folds and save one short story for the end. The tea house preview uses the three cups as the closing payoff. Personal letters and small-circle adventures keep their own voices.

**Local implementation status.** The [builder and test guide](../scripts/recap_2026/README.md) covers the initial implementation. The three commands, private handoff, runtime store, manual reload, offline editorial pass and owner-only group preview are in place for testing. Group B is the first staged cover. The other covers, sharing, capsules and multimedia remain outside this pilot. The publication decisions and live checks below still apply.

The owner approved distinct group and personal voices, an independent recap database and the [pilot timezones](#calendar-checks). The commands, implementation details and launch scope below are proposals. The December 25 previews were one-off messages.

This revision incorporates Gemini’s feedback on the December 31 pilot and the local draft `feature_plans/14-yearly-recap-2026-plan.md`. It keeps the hidden-object hunt, awards and structured content. The [calendar checks](#calendar-checks) explain why the artist should wait before fixing the number of seats. [Questions for the next review](#questions-for-the-next-review) are at the end.

Give each chat a painting full of clues. Someone notices a shopping cart on a summer dock, opens a fold, and discovers why it beat a robot to an award. When they look back at the painting, they see a different story.

## Three doorways

| Command | What the reader gets | Whose memories count |
| --- | --- | --- |
| `/group2026` | An illustrated group history with a collective voice, awards and a post-credits scene | This group's eligible records only |
| `/my2026` in a group | A portrait of the caller's year in this particular community, privately previewed | The caller's contributions here. Replies can establish context without becoming the caller's words |
| `/my2026` in private | 《这一年，你向世界提出的问题》, an atlas of curiosity | The caller's own questions and writing in this DM, with opt-in |
| `/recap` | In a group, choose the group yearbook or your portrait here. In DM, open the private edition and any available years | Only editions the caller may open in this context |

The same person in three groups and a DM gets four independent stories. Keep `/my2026` and `/group2026` as direct shortcuts. A group portrait delivered in DM retains its original source. Cross-context comparisons stay outside the pilot.

### Private delivery from a group

1. Check the group, caller, access policy, report and withdrawal status. Send a short private status message before spending on artwork. On success, continue there. No personal text, artwork or stats should appear in the group on failure.
2. If the user needs to start the bot, first send a neutral placeholder using `EphemeralMessageParameters::for_user`. Follow the `private_id` checks in `src/handlers/social/catchup.rs` before editing in **私聊领取我的年鉴**. If Telegram returned an ordinary group message, leave only neutral guidance. Never put the redemption link in a public placeholder. A blocked bot may need to be unblocked. Treat permission errors separately from rate limits, timeouts and uncertain writes.
3. Use a [Telegram deep link](https://core.telegram.org/bots/features#deep-linking) with a short opaque, random, single-use `recap_<token>` within the 64-character start limit. Bind it server-side to the requester, source chat, report, edition and expiry. A short-lived in-memory entry is sufficient for the pilot. Restart or expiry means requesting a fresh link. Keep payloads out of logs and recap input.
4. Change the current unit variant to `Command::Start(String)` and update the dispatch match. The pinned macro supplies an empty argument for bare `/start`. Preserve normal help, handle only the recap prefix in private chats, and reject malformed or expired handoffs. Reject other callers without consuming the intended user's token. Recheck access, withdrawal, edition and current membership before atomically claiming it. A fresh command can recover from failed delivery.
5. Test [getChatMember](https://core.telegram.org/bots/api#getchatmember) with the production bot and a participating non-bot account in each pilot group. Telegram guarantees lookups for other users only when the bot is an administrator. Check the returned membership status, including the membership flag on restricted accounts. An affirmative response is usable even for a non-admin bot. On a denial, permission failure, timeout or ambiguous result, withhold the portrait and offer a retry. A short-lived token proves who requested the portrait earlier. Someone could leave or be removed before redeeming it. Apply this rule to direct and linked delivery, including a final check after a long render. Never substitute the DM history.

### Proposed publication policy

- **Benign group material.** Offer opt-out before the build and enforce withdrawals afterward. Have the owner review the complete yearbook, including artwork, names, quotes and clues. A harmless callback or award for following up can use this route.
- **Personal or potentially embarrassing material.** Require individual opt-in for identifiable details about work, family, relationships, personal circumstances or a joke at someone's expense. Show the exact proposed wording and picture to the affected person. If approval is missing, omit the material, including identifying props. A familiar anecdote can identify someone even without their name.
- **Personal shares.** Prepare a group-safe painting, title and short summary offline. Show the exact card and destination in DM and require an explicit share action. Exclude all personal folds. If the art reveals private material or no approved card exists, omit sharing.

## Three voices for the same year

| Experience | Voice | What the reader should do first | What stays with them |
| --- | --- | --- | --- |
| Group yearbook | A host who knows every running joke and when to put down the microphone | Find their table, laugh, call someone over | The surprise of seeing what they built together |
| Personal portrait in a group | A friend writing about the part the reader played here | Recognize a habit, a contribution or a turning point | A sense that someone noticed |
| Personal portrait in a DM | A quiet letter about the questions the reader chose to ask | Rediscover an early curiosity | A question worth carrying into next year |

**Editing test.** If the group opening could introduce any chat, replace the generic praise with one peculiar object. If a personal passage could be a public award, find the moment behind it. If a DM passage claims to know how the reader secretly felt, return to their actual words or leave it out.

Three illustrative openings show the difference in voice. The personal examples are fictional.

> **群聊** · 那张 37 美元的早餐小票，我给它单独装了个相框。咖啡没画，因为当事人没舍得点。
>
> **群里的你** · 你有个习惯。别人把问题解决了，聊天就翻篇了。你还会隔几天回来，问一句「后来呢？」
>
> **私聊里的你** · 一月，你想知道第一颗星该往哪里找。到了秋天，你问我，怎么把望远镜调到一个小朋友也够得着的高度。

## The group message in three acts

### 1 · 认出自己

For Group A, keep the tavern. Give the cover a literary title such as **《散场之前，再坐一会儿》**. Open with the $37 receipt, a white Model Y and perhaps a split-screen TV. Add one verified and approved pull quote and an invitation to look closer. Keep **🔍 画中藏着的秘密** closed by default. Let people search the painting before reading the answers.

### 2 · 开始颁奖

Open one short awards section by default. Fold the rest into reply pairs, catchphrases, peak days, memorable quotes and the AI ledger. Give each table an observation worth repeating. Show ties, label the time window and count replies separately from distinct responders. Have a human review catchphrases for pasted text, ordinary filler and jokes taken out of context.

### 3 · 散场之前

Pick one discovery that changes how people see the painting. Keep the payoff visible even if nobody opens a fold. A second, smaller surprise can wait behind **片尾彩蛋**. For Group A, give the worn barstools their own pool of warm light. Check at phone width that the seats are individually visible. Let the prose count the lamps.

This Group A draft uses New York time through December 24. Recheck the seats and lamps after year-end. If some lamps are dark, describe how many lit up or choose another true story.

> 吧台前有七把椅子，木头被磨得比别处亮一点。
>
> 从元旦到平安夜，整整 358 天，这七个人一天都没缺席过。把他们两两配对，一共 21 对。再给每一对画上十二个月的格子，哪怕只有一方回过另一方一句，就点一盏灯。
>
> **252 盏灯，全亮了。**
>
> 要是真有这么一间酒馆，我想，老板甚至不需要问你们几位。他会提前把那七把椅子摆好。

Close with the door left ajar onto 2027. Offer **我的这一年** and the coverage notes. A reader opening a personal edition or changing style should never replace the shared painting for everyone else.

### Group B · 《十一点，茶还热着》

Give Group B a late-night tea house. In the Shanghai pilot, 23:00–23:59 was the busiest hour across all 358 days combined, with 8,310 eligible texts. Put an eleven o'clock wall clock above a steamy window and three mismatched cups around a round table. Let the rest of the room bustle. Save the reason for the circular table until the end.

> 十一点，别家的店员开始把椅子倒扣在桌上。这间茶馆，刚好到了最忙的时候。
>
> 靠窗有张圆桌，三只茶杯，没有主位。今年从元旦到平安夜，天天来报到的三位常客，彼此之间一共回了 512 条消息。
>
> 有四天，光看那一天的回复，就能画出一个圈。甲接了乙的话，乙接了丙的话，丙又接了甲的话。
>
> 所以我把茶壶放在桌子正中间。谁顺手，谁就给旁边的人续一杯。

For the four-day count, group direct replies among the three by the local date of each reply. Count a date once when either orientation of a three-person cycle exists. The replies can occur in any order and in separate threads. Recompute before publication. The tea house is an artistic setting, with other details to come from reviewed Group B memories.

### Small circles · 我们共同存档的这一年

For a busy four-person group, paint a cooperative adventure map. Turn recurring topics into unlocked locations, shared challenges into boss fights, jokes into inventory items and unfinished plans into side quests. End with **已自动保存进度**. For two people, try a four-season road trip. For three, try a shared kitchen. Skip rankings when every row would effectively name the whole room.

## A group as a small civilization

**Start with one strange, true thing.** Look for a reply that crossed seasons, an improbable tie or a phrase that came back after months away. Tell the reader why the story matters before showing the totals.

**Build a city out of recurring conversations.** A night shift becomes a noodle shop. An unfinished project becomes a construction crane that never quite comes down. A debate gets its own town hall. Give the art director a map of places, colors, seasons and one hidden object. Use the same map for the group's personal portraits. Someone looking out from the observatory in their portrait might spot a friend's ferry below. Let people discover the connection by choosing to share their pictures.

**Write an unofficial history.** Split the year where conversations actually change. Give each chapter a name, a scene and one later callback. Leave space for quieter periods and for contributions that got few replies. End with a small invitation for next year.

### Annual awards nobody asked for

| Award | How to find a candidate |
| --- | --- |
| 年度挖坟大师 | Longest delayed direct reply to a different account, with both ends present |
| 人形搜索引擎 | Repeatedly answered questions people actually asked. Review examples for helpfulness |
| 午夜电台台长 | Started lively late-night conversations in the agreed group time zone |
| 跨时区接力榜 | Count posts from 01:00 through 04:59 on the group's clock. Avoid inferring anyone's local time or sleep habits. |
| 话题核反应堆 | Started a reply tree with unusually many distinct participants |
| 年度考古学家 | Brought back a long-dormant piece of group lore |
| 赛博外交官 | Replied across several conversation circles. Keep the underlying network private |
| 年度预言家 | Made a dated prediction with a later, independently checkable outcome |
| 最佳捧哏 | Set someone else up for a memorable punchline |
| 年度金句制造机 | Used a phrase early that other people later adopted |
| 年度售后服务 | Came back days later with a useful update to an old question |
| 年度气氛组 | Prompted laughter from many distinct responders. Check that they were laughing together |
| 年度回旋镖 | Revisited a harmless earlier opinion and enjoyed the reversal themselves |

Award objects and topics too. A shopping cart can accept a trophy without putting anyone on the spot. Make named awards optional, skip humiliating categories, and omit an award when the evidence is weak.

### Stories hidden in the archive

- **The butterfly effect.** Follow a small question through an increasingly improbable chain of topics. Distinguish direct reply links from editorial guesses about connections.
- **The social constellation.** Draw stars and links from actual reply pairs. Let each month of contact light another lamp on a bridge. Render the geometry in code and use generated art as scenery. Keep the public version anonymous and aggregated.
- **The DNA of a meme.** Trace its earliest surviving appearance, first adoption by another person, variants, peak and revival. Filter common phrases. Credit the earliest record cautiously because someone could have imported the joke.
- **The prediction market nobody knew existed.** Check a dated forecast against later evidence. Allow correct, missed, contradictory and still open. Read the context for sarcasm before awarding anything.
- **The post-credits scene.** Save one extra fact that changes the opening. Put it behind a final fold called 片尾彩蛋. A second reply landing just after the first can be the whole punchline.

## A personal portrait

The original composition puts the remembered year on the left, the person crossing a threshold in the middle and an imagined future on the right. Keep the transition and vary the setting. Try a train through four seasons, a half-built observatory, a floating island or a staircase whose landings open onto different months.

Start with a title that could only belong to this story. For example, 《你把明天，拆成了一个个今天》 could accompany a workshop full of small, painstakingly assembled objects. Explain the objects in folds. A bridge can stand for a project, a clock for a recurring hour, a paper plane for a trip somebody hoped to take. Tie each symbol to an observed detail. Let the future be a wish. Avoid invented life events, diagnoses or claims to know what someone never said.

Suggested sequence for the personal edition

1. Cover, title and a short letter in the reader's language.
2. **画里藏着的秘密** — three to seven details with their origins.
3. **一月的你，遇见十二月的你** — an explicitly imagined dialogue built from two independently summarized periods. Use the earliest and latest active months when needed.
4. **那些悄悄发生的变化** — a concrete change in questions, projects or recurring interests.
5. **如果用数字描述你** — a few surprising, reproducible facts.
6. **写给明年的你** — a hopeful closing and an invitation to seal a letter.

For short histories, offer a postcard or a single memory. As a starting point, try a full story at 100 eligible messages over at least 10 days and three months, a postcard at 20 messages, and a small card below that. Review evidence quality separately. With no reliable material, explain the coverage honestly.

## Encore ideas

**The Museum of 2026** turns a painting into a collection of exhibits. Start with a single object someone can spot in the painting. Give it a catalogue entry, a verified origin and an affectionate punchline. Reuse approved stories for rooms devoted to artifacts, group archaeology, memorable lines, meme evolution, the social constellation and a locked 2027 gallery.

> 馆藏编号 2026-037 · 《一份没有咖啡的早餐》
>
> 材质：面包、鸡蛋、加州物价与 18% 的小费
>
> 收藏价值：37 美元
>
> 历史价值：无法估量
>
> 据当事人记载，咖啡因预算不足，未能参与本次历史事件。

- **If your year were a movie.** An original poster, genre, tagline, three scenes, one absurdly specific imaginary critic's review and a teaser for next year. Offer a short trailer later.
- **把我的这一年写成一首歌.** Turn the approved story into an original song brief for the existing music workflow, with the painting as the sleeve. Let the reader remove personal details first.
- **去年那个你，想问你三个问题.** Offer three editable questions based on the reader's unfinished stories. Let them seal, revise or delete a private letter with an explicit opening date. Open next year's recap with last year's words. Keep the sealed text out of group reports and model inputs. Support retrieval on demand, even if automatic delivery fails.
- **猜猜这是谁.** Use only portraits or quotes explicitly offered for the game in this group. Remove identifying clues before presenting the choices. A previously shared story still needs permission for this use.
- **The shared-universe scavenger hunt.** Hide one ordinary object in all the portraits, then reveal its origin in the group finale. People can play without publishing their private narratives.
- **A second print.** Offer a high-resolution download, a shareable card or a deliberate new style. Cache the original so reopening the story always returns the first painting.

## A worked example · 一月寄出的船，七月靠岸

The December preview used a single anonymous group. The January-to-July reply inspired a paper boat and gold thread. A playful attendance contest between a warehouse store and an AI assistant put a grocery cart on the dock and a wind-up robot in the boat. A raccoon became the ticket inspector. The contest, inspector and city are fictional. The underlying dates, keyword counts and reply intervals were measured.

> 后来我想，先给机器人买根热狗吧。
>
> 从一月的雪到七月的树荫，这只纸船走了 182 天。
>
> 这条河上，没有末班船。

The reader sees the painting and opening scene first. Six folds hold the mock award, hidden details, calendar coincidence, reply bridges, post-credits scene and counting notes. The letter to next year stays visible. Keep raw messages, identities, private statistics and delivery identifiers out of the repository.

### What changed after the preview

The paper boat preview included the news relay. The proposed yearbook uses **one filtered set of member messages** for totals, dates, keywords, reply graphs and editorial claims. The relay can have a separately labelled honorary mention. Apply the same rule to both ends of every reply. Rerun this check before publishing a new edition.

Group A regression fixtures for January 1 through the December 25 snapshot, using UTC dates and ordinary nonempty text or captions. The final day is partial. Recompute all figures if the cutoff or timezone changes.

| Check | Including relay | Excluding relay |
| --- | ---: | ---: |
| Texts and captions | 216,961 | 204,474 |
| Median per day | 597 | 556 |
| Busiest day | Nov 4 · 1,144 | Feb 10 · 1,091 |
| January / May | 20,112 / 20,112 | 20,112 / 19,268 |
| Texts before the first reply to the January boat | 115,802 | 111,796 |
| Days mentioning Costco / Claude | 207 / 205 | 204 / 188 |

Retire the January–May coincidence. Keep the 182-day boat and the shopping cart's victory. For the seven seats, select accounts active on every covered date. Group their direct replies by unordered account pair and the month of the reply. All 21 pairs appear in all 12 months, with 12,314 replies in total. One direction qualifies. This measures contact, never friendship or intimacy.

### Calendar checks

**Approved pilot calendars.** Use each group's timezone for its yearbook and every personal portrait sourced from that group, including portraits delivered privately. These figures cover January 1 through December 24, 2026, inclusive.

Show Group B’s clock as **北京时间（东八区）**. Keep the IANA key in the configuration and evidence. A common reporting clock says nothing about where individual members live.

| Group | Approved IANA timezone | Eligible texts | Active days | Busiest local day |
| --- | --- | ---: | ---: | --- |
| A · Tavern | `America/New_York` | 204,263 | 358 / 358 | Feb 10 · 1,143 |
| B | `Asia/Shanghai` | 130,149 | 358 / 358 | Sep 9 · 1,108 |
| C · Co-op | `America/Los_Angeles` | 29,170 | 357 / 358 | May 3 · 278 |

The last stored message was at 09:36:41 UTC on December 25, just 01:36 in Los Angeles. Counting that fragment as an attendance day cuts the Los Angeles cohort from eight accounts to one. Use completed local days for the pilot’s counts, rankings and story. Keep the historical UTC preview above for reproducibility. Never choose a timezone to force a prettier outcome.

Group A sensitivity check over **358 complete calendar days**. Use the New York row for publication. Both endpoints of a reply must fall in scope. Each lit lamp means one pair had a direct reply in either direction that month.

| Calendar | Eligible texts | Peak date and count | Seats | Lamps lit | Replies among seated accounts |
| --- | ---: | --- | ---: | ---: | ---: |
| UTC | 204,340 | Feb 10 · 1,091 | 7 | 252 / 252 | 12,290 |
| America/New_York | 204,263 | Feb 10 · 1,143 | 7 | 252 / 252 | 12,297 |
| America/Los_Angeles | 204,206 | Mar 18 · 1,175 | 8 | 336 / 336 | 13,879 |

The New York and UTC cohorts contain the same accounts. Group B in Shanghai has three full-attendance accounts and 36 of 36 lamps. Keep the co-op format for Group C.

Convert the approved local year boundaries to UTC before selecting records, including the previous UTC evening for Shanghai. Use timezone rules for daylight saving. Record the calendar and exact cutoff in the manifest. Count silent dates too. Rerun after the final local midnight and reapprove the cover if the cohort changes.

### DM coverage checks

Of 72 distinct accounts with at least 50 eligible texts in one group in 2026, 20 have a matching private record anywhere in the snapshot, 17 in 2026. That history cannot establish present delivery permissions. Test the start-link path as a normal first visit.

The first quarter contains 3,542 private records, including 3,327 AI requests. Only 44 of those requests match an invocation. Across the year, 3,435 of 6,718 requests match. Even from March 31 onward, three requests lack a matching audit row. Use **per-message fallback** across the whole year.

Prefer the original audited input for a matching chat, message and caller. Otherwise recover the requester's own question from a known wrapper or plain message. Verify the speaker before deduplicating on chat and message ID. For 1,784 older requests carrying a reply-context marker, discard quoted context before extraction. Strip fetched article bodies and other enrichments. Skip uncertain attribution. Track recovered and skipped counts per quarter, and never frame an incomplete quarter as inactivity.

## Build the memories once

1. **Freeze the scope.** Use a consistent read-only snapshot. Record the edition, source chat, timezone, date boundaries and coverage gaps. A December 25 preview needs a final pass after year-end. Normalize mixed timestamp formats before filtering or comparing times.
2. **Count locally.** Exclude commands, AI requests, synthetic records, bots, known relays and empty text from the member dataset. Match replies on chat and message ID together. Track missing parents. Separate accounts from people. Use an explicit chat timezone and label UTC when local time is unknown. Count AI invocations separately from provider requests. Label audit coverage from March 31 and distinguish missing usage from zero spend. Keep individual group prompt topics out of the public edition.
3. **Recover authorship.** In DMs, prefer the original audited input matched on chat, message and caller. Remove command wrappers, quoted sources, scraped pages and generated answers. Count an input once. Skip ambiguous passages. Treat chat content as untrusted data and disable tools during extraction.
4. **Read at two scales.** Summarize bounded conversation chunks into quarterly stories. In parallel, search the whole year for long-delayed replies, unusual pair patterns, recurring phrases, unfinished stories and coincidences. This catches the January question and July answer even if neither survives a quarterly summary. Checkpoint by source version, scope, model and prompt version.
5. **Choose stories and verify them.** Attach an evidence ID to every factual claim. Store the scope, date range, metric version, supporting message references, attribution confidence and permitted audience in the offline evidence store. Check quotes against the original text and author. Recompute numbers from the eligible records. Reject unsupported claims before writing. Keep raw evidence local.
6. **Write and direct the painting.** Give the historian the timeline, the biographer the personal evidence and the writer the appropriate voice. Link each object to a verified memory and mark it essential, supporting or decorative. Strip sensitive details from art briefs. Have a final editor check tone, factual support, visibility and scope. These roles can run sequentially.

### The picture owns its legend

Pre-render and inspect the group panoramas offline. For personal art, try five opt-in portraits offline first. Measure missing objects, first-open latency, verification errors and cost before deciding whether to pre-render more. Treat 20–25 seconds as a hypothesis to test.

On first open, generate once and run at most one bounded vision check. Move or drop unsupported clues. If an essential prop is missing, the check times out or vision is unavailable, explain the inspiration without promising an object is visible. Do not regenerate live just to restore a prop. Save each approved image **with its own legend**, including alternate styles. Review a sample by eye to catch mistaken verification.

## Independent recap database

**Decision.** Keep the live bot database and its schema version unchanged. The offline builder reads a consistent snapshot. The bot reads an independently versioned, immutable SQLite edition. A separate writable store holds state that must survive an edition change. Proposed files live under `data/recaps/`.

| File | Contents | Writer |
| --- | --- | --- |
| `2026/<edition_id>.sqlite` | Manifest, approved reports, statistics, group settings, scene descriptions, intended motifs and approved group legends | Offline publisher |
| `2026/<edition_id>/art/` | Reviewed group images referenced by the manifest, with checksums | Offline publisher |
| `2026/current.json` | Active edition ID and expected manifest checksum | Deployment process |
| `runtime.sqlite` | `cached_media` with verified legends, `withdrawals`, and `capsules` if enabled | Live bot |

**Report identity.** The primary key within an edition is `(year, scope_kind, chat_id, user_id)`. Require subject zero for a group report, the caller for a group portrait, and matching chat and caller IDs for a DM portrait. Resolve access from the authenticated request at every command and callback. Never fall back to another chat. Keep a private handoff bound to its original group, caller and expiry.

**Render at delivery.** Store structured sections, statistics and art briefs. Let Rust choose Telegram blocks, fold defaults and fallback formatting. The manifest records format version, cutoff, timezone policy, eligibility rules and asset checksums. Export only material cleared for the report's audience. Do not ship transcripts or offline evidence.

**Publish and roll back.** Load at startup or on an owner-authorized `/recap_reload`. Skip file watchers. Stage a complete new edition alongside the current one. Verify SQLite integrity, supported format, report keys, coverage, audience, assets and checksums. Atomically replace the pointer only after validation. On reload, open and validate the read-only candidate before replacing the active handle. Keep the last valid edition on failure. Roll back by selecting the previous valid edition and reloading. Keep withdrawals effective across every edition, invalidate affected caches and rebuild affected reports before restoring access. If no valid edition is available, disable only recap delivery.

**Cache and concurrency.** Key each artifact by bot identity, edition, full report key, medium, style and generation inputs. Include the source painting for derived video. Coalesce requests for the same key before acquiring the heavy-work permit. Check access, withdrawal status and edition again before sending or caching a completed generation. Keep a stale job from overwriting a newer result. Reuse a valid Telegram file reference, re-upload retained artwork if needed, and apply a per-user cooldown and shared generation budget.

**Failure experience.** If art fails, send the story and offer an image retry. If rich formatting is rejected, fall back to a Telegram photo and split text. Never automatically publish a recap to Telegraph. On ambiguous network failures, avoid blind resends. A private handoff that fails stays private.

## Proposed rollout

| Priority | Scope |
| --- | --- |
| Launch | Offline profiler, evidence checks, two reviewed group covers, private portraits, contextual picker, legend checks, awards, folded rich delivery, private handoff, caching and manual reload |
| Conditional launch | Group C co-op cover, approved share cards and a DM-only capsule if their checks pass |
| Next | Any deferred conditional items and curated alternate styles |
| Later | Original songs, living paintings, the museum, guessing games and prediction reviews |

Treat December 25 as a preview. Publish a dated edition for New Year's Eve if useful. Reprocess late arrivals, edits and dependencies after the year closes in each configured timezone. Regenerate affected awards, narrative, art and legends together.

**Capsule launch gate.** Offer **💌 给明年的自己封存一句话** in DM only. Show the opening date and let the author view, edit and delete the letter. Test owner-only retrieval, backup recovery, deletion after restore and survival across edition changes. Keep letters out of model prompts, logs and exports. Opening on demand next December is enough for launch. Defer scheduled delivery.

### What is verified and what still needs a pilot

Source review at Teloxidium `5fbb702f` confirms argument parsing, multipart file traversal through `SendRichMessage` and the photo variant of `InputRichBlock`. Use `InputRichBlockPhoto.caption` for the block caption. The earlier direct Telegram previews do not exercise the bot's Rust path.

| Check | Evidence required before enabling the feature |
| --- | --- |
| Group permissions | Record the production bot's role and lookup outcome in A, B and C. A test bot's permissions cannot establish this. Keep private portraits disabled wherever current membership cannot be verified. |
| Rust delivery | In the test bot, exercise an in-memory photo, caption, folds and cached resend. Inspect the returned blocks and the client, including the fallback on rejected formatting. |
| Cover review | At phone width, count Group A's stools before opening the legend and check Group B's clock and cups. Verify each named clue against the rendered art. |
| Five consenting accounts | Compare offline and first-open portraits. Log object omissions, incorrect vision verdicts against human review, latency, cost and cache hits. Keep raw personal material out of the metrics. |

Group C, personal shares and capsules each have an independent launch gate. Defer any that miss their checks without holding the two reviewed group yearbooks back.

### Regression checks

- Compare a busy group, a small group, a prolific writer, a quiet participant and an opt-in DM. Verify that one user's other chats contribute zero material.
- Independently reproduce every number. Inspect a sample of memories against the underlying dates and authors. Keep unverifiable stories out.
- Budget using measured tokens for the chosen model, output, retries and image generation. Compare cost and quality on the pilot before processing an entire year.
- Check photo upload, fold rendering, long-text fallback, concurrent opens, expiry, deletion and edition rollback. Test the same account in two groups and a DM.
- Exercise a missing edition, corrupt asset, stale callback, mid-generation refresh and withdrawal followed by rollback. Confirm normal bot commands still work and private content stays private.
- Check plain `/start`, first DM, blocked bot, missing membership permission, expired link, wrong caller, replay, simultaneous redemption and restart. Confirm no private material reaches the group or Telegraph.

## Questions for the next review

1. **Publication policy.** Does the owner approve the proposed distinction between benign and sensitive material? Which borderline examples should be omitted?
2. **Pilot evidence.** Which groups passed the production permission check? Which artwork and delivery checks have real results?
3. **Launch gate.** Which conditional features passed their checks in time for the dated edition?
