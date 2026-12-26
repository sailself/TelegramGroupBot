# 2026 recap builder

See the [implementation review](../../docs/annual-recap-implementation.md) for the end-to-end flow, test evidence and remaining launch checks.

Run from the repository root with Python 3.11+ and an installed IANA timezone
database. The profiler and publisher use the standard library and work offline.
Keep the snapshot, settings and review files in a private directory outside Git.
The review directory contains message text, account IDs and audit-derived inputs.

## Synthetic smoke test

Use a new output directory or a dedicated test bot. Each invocation activates the
new edition immediately. Substitute the actual test group and requester locally.

~~~powershell
python -B scripts/recap_2026/recap.py demo --group-id=-123 --user-id 456 --edition preview1 --output data/recaps/2026
python -B scripts/recap_2026/recap.py demo --user-id 456 --dm-opt-in --edition dm1 --output data/recaps/2026
~~~

The first command creates a group story and a private group portrait. Add
**--dm-opt-in** for a fictional DM story in the same edition. The second command
creates only a fictional DM story. Use **--art path/to/approved.png** for a shared
illustration, or **--generate-personal** to supply an image brief for the personal
reports. Without either option the demo is text-only.

## Profile one consistent snapshot

Create a local settings file. The date is the last **complete** local day in
each configured timezone. Check the snapshot watermark and known coverage gaps
before choosing it. The approved pilot timezones are America/New_York for the
tavern, Asia/Shanghai for the tea house and America/Los_Angeles for the co-op.

~~~json
{
  "through": "2026-12-24",
  "exclude": [900],
  "groups": [
    {
      "chat_id": -123,
      "timezone": "America/New_York",
      "theme": "tavern",
      "exclude": [901],
      "portraits": [456],
      "keywords": ["纸船", "灯"],
      "names": {"456": "小舟"}
    }
  ],
  "dms": [{"user_id": 456, "timezone": "UTC", "opt_in": true}]
}
~~~

- List known bots, relays and withdrawn accounts under **exclude**. The deployed
  messages schema lacks a bot flag. A global exclusion applies to every chat.
- Themes are **tavern**, **tea**, **coop** and **city** (default). Timezones default to UTC.
- Portraits require an explicit list or **"all"** for all eligible authors in that
  group. Omit the field to build only its yearbook. Each DM requires a separate
  account entry and affirmative opt-in.
- Keywords are reviewed literal terms, matched case-insensitively and counted
  once per local date. Names are optional, explicitly approved display aliases.
  The builder never copies database usernames. Omit names for anonymous drafts.

## Group awards and rankings

For groups of five or more outside the co-op theme, the opening gives the
activity totals and the first open fold lists the winners. Compact tables cover
message volume, replies received, two-way conversations, night hours, peak
dates and hours, recorded AI usage and reviewed terms. Missing aliases use
numbered seats. Ranks use ties such as 1, 1, 3, with a fixed maximum number
of rows. Both sides of a pair must have replied at least once to qualify for
the mutual ranking. The two counts follow the order of the displayed names.

The signature phrase table only considers the configured keywords. A term must
occur on at least five days and be used by multiple accounts. A unique leader
must have used it in eight or more messages and contributed at least 25% of
its occurrences. Check quoted text, common expressions and name collisions
before publication. Never transfer approval for a private preview to a group.

An optional `table` on a section is a list of equal-width rows of plain strings.
The first row supplies headers. Use 2–5 columns and 2–16 rows including the
header. The Telegram text fallback retains the rows. A `highlight` on the
content object has `text` and `credit` and renders as a pull quote. Supply
the matching exact text in the draft's `quotes` with the source message and
author IDs. Review the credit separately. The IDs stay in the offline files.

~~~powershell
python -B scripts/recap_2026/recap.py profile --snapshot data/snapshot.db --config data/settings.json --review data/review1
~~~

The review directory must be new. The reader uses a read-only SQLite transaction,
normalizes timestamps before filtering and converts local midnight boundaries to UTC.
Group eligibility uses nonempty text or captions and excludes commands, AI requests,
synthetic records and configured exclusions. Both endpoints of a direct reply must
be eligible in the same chat. Dates without messages count for attendance and the
daily median. Time ties are summarized in the draft and retained in the index.

DMs use only rows authored by the opted-in caller in that DM. A matching original
audit input takes precedence per message. The fallback recognizes plain writing
and known question wrappers. It strips known reply context and fenced sources,
rejects ambiguous wrappers, generated answers and legacy enriched passages, and
tracks recovered and skipped records by quarter. Audit counts start March 31.
Provider requests and invocations have separate totals. Unknown usage stays unknown.

## Review and publish

**index.json** lists each report's scope, calendar, eligibility version, facts and
checksums. Its first item corresponds to **0001.json** and **0001/**. The numbered
directory holds quarterly JSONL evidence chunks of up to 100 records and 64 KiB.
Personal chunks contain only the subject's text. For optional agent-assisted
editing, see [EDITOR.md](EDITOR.md).

Edit the numbered draft's **content** directly. Use plain text and leave
**art_sha256** null. The bot builds the legend and inspiration folds from motifs.
Attach a reviewed PNG using the draft's **art** field, for example **"cover.png"**
relative to the review directory. Limit images to 10,000,000 bytes, 4096 pixels
on each side and a 20:1 aspect ratio. Check each clue at phone width.

Add evidence references for edited claims and identify each exact quotation.

~~~json
{"field":"intro","messages":[12,35]}
~~~

Add this object to **evidence**. For a quotation, add the following object to **quotes**.

~~~json
{"id":12,"user":456,"text":"纸船"}
~~~

Check the original context, attribution, wording, audience, artwork and required
individual approvals. The script checks evidence references, quote substrings,
source hashes and recomputed message statistics. A human editor must confirm that
the prose means what the evidence supports.

~~~powershell
python -B scripts/recap_2026/recap.py approve --review data/review1 --only 0001 0002
python -B scripts/recap_2026/recap.py publish --review data/review1 --edition preview2 --output data/recaps/2026
~~~

**approve** replaces the selection. Omitting **--only** approves all drafts. Approval
binds the exact draft, evidence and artwork. Rerun approval after any changes.
**publish** builds a complete edition from the approved selection only. It checks
the SQLite database and artwork, then atomically replaces **current.json** with
the edition ID and database SHA-256. Use a new ID for each edition. Keep earlier
editions for rollback. The live bot loads the pointer at startup or on reload.

The edition contains the format-1 manifest, scoped reports and calendar coverage.
The evidence, raw messages, review notes and approval files stay local.

## Run the normal bot

Set `RECAP_DIR` to the directory **above** `2026`. The default is `data/recaps`.
Start the bot with `cargo run` or send `/recap_reload` in the owner's private chat
after publishing an edition. Set `RECAP_OWNER_ID` if multiple positive user IDs
appear in the whitelist. A group whitelist entry cannot authorize a reload.
The active version stays available on a bad reload. To roll back, restore the
previous pointer and reload. Keep `runtime.sqlite` and its withdrawal records
in place. Every edition ID is permanently bound to a single checksum.

- Use `/recap`, `/group2026` or `/my2026` in the source chat. The menu is bound to
  the requester for five minutes. Group portraits go to the requester privately.
  A first-time reader may need to open the private start link. If Telegram
  cannot verify membership, the bot withholds the portrait. Test membership
  lookups before launch.
- Access checks apply to `recap` as well as the selected command. Use
  `ACCESS_CONTROLLED_COMMANDS` to restrict them when appropriate.
- `/my2026 withdraw` describes how to withdraw that portrait. A confirmed
  withdrawal blocks future opens across editions. To suspend a group and its
  portraits, the owner can DM `/recap_reload withdraw <negative-chat-id>`.
  These actions persist. This release has no in-chat undo. Neither action
  deletes previously delivered messages. To remove a contribution from
  shared content, suspend the group and rebuild excluding the contributor.
- Only an approved personal art prompt without a prebuilt cover can invoke
  the configured image provider and a bounded verification request. The
  in-process budget allows ten generations per hour with a 60-second user
  cooldown. Cache entries include the bot identity and edition. Use a fixture
  with prebuilt art or an empty prompt for tests without model calls.

## Owner-only preview with a dedicated test bot

Use this to review one group painting and its rankings privately before releasing it.
Publish a **single group report with an approved PNG** to
`data/recap-preview/2026`. The preview uses a separate runtime database.
Create `data/recap-preview/target.json` with the following local bindings.
Use numeric IDs, never a token, in this file.

~~~json
{"owner_id":456,"bot_id":789,"group_id":-123,"edition_id":"preview2"}
~~~

~~~powershell
cargo run -- --check-recap-preview
cargo run -- --recap-preview
~~~

The first command verifies the fixture offline. The second polls the configured
test bot and answers `/group2026` only in the bound owner's DM. Stop it with
Ctrl+C. Use a dedicated test bot without a webhook or another polling process.
The preview consumes its updates and ignores other users. It never opens the
conversation database, serves personal portraits, or publishes a command list.
For the actual group flow, run the normal bot with the edition under
`RECAP_DIR/2026` and a bot that can access that group.

## Tests

~~~powershell
python -B -m unittest discover -s scripts/recap_2026
~~~
