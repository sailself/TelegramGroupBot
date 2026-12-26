"""Scoped read-only extraction and reproducible calendar, reply and audit metrics."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from statistics import median
from zoneinfo import ZoneInfo

YEAR = 2026
START = date(YEAR, 1, 1)
AUDIT_START = date(YEAR, 3, 31)
UTC = timezone.utc
RULES = "2026.v3.2.1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def timestamp(value):
    raw = str(value).strip()
    if re.fullmatch(r"\d{10}(?:\.\d+)?|\d{13}", raw):
        seconds = int(raw) / 1000 if len(raw) == 13 else float(raw)
        return datetime.fromtimestamp(seconds, UTC)
    parsed = datetime.fromisoformat(raw)
    return (
        parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    )


@dataclass(frozen=True)
class Calendar:
    zone: ZoneInfo
    through: date

    @property
    def label(self):
        """Display the reporting clock separately from its IANA identifier."""
        return {
            "Asia/Shanghai": "北京时间（东八区）",
            "America/New_York": "北美东部时间",
            "America/Los_Angeles": "北美太平洋时间",
        }.get(self.zone.key, self.zone.key)

    @property
    def start(self):
        return datetime.combine(START, datetime.min.time(), self.zone).astimezone(UTC)

    @property
    def end(self):
        next_day = self.through + timedelta(days=1)
        return datetime.combine(next_day, datetime.min.time(), self.zone).astimezone(
            UTC
        )

    @property
    def dates(self):
        return [
            START + timedelta(days=i) for i in range((self.through - START).days + 1)
        ]

    def local(self, value):
        moment = timestamp(value)
        if self.start <= moment < self.end:
            return moment.astimezone(self.zone)
        return None


@dataclass(frozen=True)
class Message:
    id: int
    user: int
    when: datetime
    text: str
    parent: int | None
    source: str = "message"

    @property
    def day(self):
        return self.when.date()


def quarter(day):
    return (day.month - 1) // 3 + 1


def authored_input(raw, ai, synthetic):
    """Recognize only the bot's known question wrappers. Drop ambiguous context."""
    text = (raw or "").strip()
    if not text:
        return ""
    if synthetic and not ai:
        return ""
    if re.search(
        r"(?i)\[(?:telegraph|twitter|webpage|article|url|link|youtube)\s+(?:content|text|extracted)"
        r"|(?:^|\s)Model:\s*[^\n]+$|I have too much to say\.?\s*View it here"
        r"|\[(?:assistant|bot|system|user|reply|context|quoted|forwarded)\b"
        r"|(?:^|\n)\s*(?:forwarded from|quoted from|reply to|bot|system)\s*:",
        text,
    ):
        return ""
    command = re.match(r"^/(?:qq|qc|q|factcheck)(?:@\w+)?\s+", text, re.IGNORECASE)
    wrapper = re.match(r"^ask (?:about chat )?[^:\n]{1,100}:\s*", text, re.IGNORECASE)
    if command or wrapper:
        if not ai:
            return ""
        text = text[(command or wrapper).end() :].strip()
    elif synthetic or text.startswith("/"):
        return ""
    if re.match(r"^Context from replied message\s*:", text, re.IGNORECASE):
        parts = re.split(r'"\r?\n\r?\nQuestion:\s*', text, flags=re.IGNORECASE)
        if len(parts) != 2:
            return ""
        text = parts[1]
    text = re.split(
        r"\n\s*(?:<source\b|<reply_context\b|<article\b|Content inside <source>|"
        r"(?:Article|Extracted content|Full text|Webpage|Tweet|Source|Answer|Assistant)\s*:)",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if re.search(
        r"(?i)Context from replied message|(?:^|\n)\s*(?:Question|Answer|Assistant|User)\s*:"
        r"|</?(?:source|article|reply_context|factcheck_target|selected_passage)\b"
        r"|(?:^|\n)\s*>|^/|^ask |(?:^|\n)\s*(?:回复|引用|转发|原文|回答|上下文)[：:]",
        text,
    ):
        return ""
    return text


def read_chat(db, chat, calendar, excluded, private=False):
    """Read one chat inside the caller's snapshot transaction."""
    rows = db.execute("SELECT * FROM messages WHERE chat_id=?", (chat,))
    columns = {col[0] for col in rows.description}
    require(
        {
            "message_id",
            "user_id",
            "date",
            "text",
            "reply_to_message_id",
            "is_command",
            "asks_ai",
            "is_synthetic_record",
        }
        <= columns,
        "missing message provenance",
    )
    audits = defaultdict(list)
    ledger = defaultdict(Counter)
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='llm_invocations'"
    ).fetchone():
        for row in db.execute("SELECT * FROM llm_invocations WHERE chat_id=?", (chat,)):
            user = row["user_id"]
            if not user or user in excluded or (private and user != chat):
                continue
            when = calendar.local(row["created_at"])
            if when is None:
                continue
            audits[(row["message_id"], user)].append(row)
            if when.date() >= AUDIT_START:
                ledger[user]["invocations"] += 1
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='llm_requests'"
        ).fetchone():
            requests = db.execute(
                "SELECT i.user_id,i.created_at,r.total_tokens,r.input_tokens,r.output_tokens "
                "FROM llm_requests r JOIN llm_invocations i ON i.id=r.invocation_id WHERE i.chat_id=?",
                (chat,),
            )
            for user, created, total, incoming, outgoing in requests:
                if user not in ledger:
                    continue
                when = calendar.local(created)
                if not when or when.date() < AUDIT_START:
                    continue
                count = ledger[user]
                count["requests"] += 1
                if total is None and incoming is not None and outgoing is not None:
                    total = incoming + outgoing
                if total is not None:
                    count["known_requests"] += 1
                    count["tokens"] += total

    accepted = {}
    conflicts = set()
    coverage = {q: Counter() for q in range(1, quarter(calendar.through) + 1)}
    for row in rows:
        user, mid = row["user_id"], row["message_id"]
        if not user or user < 0 or user in excluded or (private and user != chat):
            continue
        if any(
            row[c] for c in ("is_bot", "sender_chat_id", "is_relay") if c in columns
        ):
            continue
        when = calendar.local(row["date"])
        if when is None:
            continue
        raw = (row["text"] or "").strip()
        ai = bool(row["asks_ai"] or ("ai_command" in columns and row["ai_command"]))
        synthetic = bool(row["is_synthetic_record"])
        source = "message"
        match = audits.get((mid, user), [])
        if private:
            if synthetic and not ai:
                continue
            if row["is_command"] and not ai and not match:
                continue
            originals = {
                r["message_text"].strip()
                for r in match
                if r["message_text"] and r["message_text"].strip()
            }
            if len(originals) > 1:
                raw = ""
            elif originals:
                raw = originals.pop()
                source = "audit"
                synthetic = False
            else:
                source = "fallback"
            raw = authored_input(raw, ai or bool(match), synthetic)
            if source == "fallback" and row["reply_to_message_id"] and ai and raw:
                # Historical reply-only asks may contain a quoted message but no
                # authored question. Require a wrapper that isolates the question.
                original = (row["text"] or "").strip()
                if not re.search(
                    r'"\r?\n\r?\nQuestion:\s*|^/(?:qq|qc|q|factcheck)(?:@\w+)?\s+',
                    original,
                    re.IGNORECASE,
                ):
                    raw = ""
            if not raw:
                coverage[quarter(when)]["skipped"] += 1
                continue
        elif not raw or ai or synthetic or row["is_command"]:
            continue
        msg = Message(mid, user, when, raw, row["reply_to_message_id"], source)
        if mid in accepted and accepted[mid] != msg:
            conflicts.add(mid)
        accepted[mid] = msg
    for mid in conflicts:
        msg = accepted.pop(mid)
        coverage[quarter(msg.day)]["skipped"] += 1
    messages = sorted(accepted.values(), key=lambda m: (m.when.astimezone(UTC), m.id))
    if private:
        for msg in messages:
            coverage[quarter(msg.day)][msg.source] += 1
    return messages, ledger, coverage


def reply_edges(messages):
    by_id = {m.id: m for m in messages}
    edges = []
    missing = 0
    for msg in messages:
        if msg.parent is None:
            continue
        parent = by_id.get(msg.parent)
        if not parent or parent.when.astimezone(UTC) > msg.when.astimezone(UTC):
            missing += 1
        elif parent.user != msg.user:
            edges.append((msg, parent))
    return edges, missing


def cohort(messages, edges, calendar):
    appearances = defaultdict(set)
    for msg in messages:
        appearances[msg.user].add(msg.day)
    seats = sorted(
        user for user, days in appearances.items() if len(days) == len(calendar.dates)
    )
    members = set(seats)
    lamps = set()
    directed = defaultdict(set)
    replies = []
    for child, parent in edges:
        if child.user in members and parent.user in members:
            pair = tuple(sorted((child.user, parent.user)))
            lamps.add((*pair, child.when.month))
            directed[child.day].add((child.user, parent.user))
            replies.append(child.id)
    cycles = []
    if len(seats) == 3:
        a, b, c = seats
        ring = {(a, b), (b, c), (c, a)}
        reverse = {(v, u) for u, v in ring}
        cycles = [
            day.isoformat()
            for day, links in directed.items()
            if ring <= links or reverse <= links
        ]
    return {
        "seats": seats,
        "lamps": len(lamps),
        "possible": len(seats) * (len(seats) - 1) // 2 * calendar.through.month,
        "replies": replies,
        "cycles": cycles,
    }


def metrics(messages, edges, missing, calendar, keywords):
    daily = Counter(m.day.isoformat() for m in messages)
    hours = Counter(m.when.hour for m in messages)
    months = Counter(m.when.month for m in messages)
    counts = Counter(m.user for m in messages)
    pairs = defaultdict(list)
    responses = defaultdict(set)
    for child, parent in edges:
        pairs[tuple(sorted((child.user, parent.user)))].append(child.id)
        responses[parent.id].add(child.user)
    delays = []
    for child, parent in edges:
        elapsed = child.when.astimezone(UTC) - parent.when.astimezone(UTC)
        delays.append((elapsed, child, parent))
    longest = max((e[0] for e in delays), default=None)
    terms = {}
    for word in keywords:
        if (
            word
            and word.isascii()
            and (word[0].isalnum() or word[0] == "_")
            and (word[-1].isalnum() or word[-1] == "_")
        ):
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
        else:
            pattern = re.compile(re.escape(word), re.IGNORECASE)
        matches = [m for m in messages if pattern.search(m.text)]
        terms[word] = {
            "days": len({m.day for m in matches}),
            "refs": [m.id for m in matches],
        }
    repeated = defaultdict(list)
    for msg in messages:
        if (
            4 <= len(msg.text) <= 30
            and "\n" not in msg.text
            and not re.search(r"[@:/]", msg.text)
        ):
            repeated[msg.text].append(msg)
    phrases = [
        values for values in repeated.values() if len({m.user for m in values}) >= 2
    ]
    phrases.sort(key=lambda values: -len(values))
    return {
        "total": len(messages),
        "accounts": len(counts),
        "daily": dict(daily),
        "months": dict(months),
        "hours": dict(hours),
        "median": median(daily[d.isoformat()] for d in calendar.dates),
        "replies": len(edges),
        "missing": missing,
        "pairs": [
            {"users": users, "refs": refs}
            for users, refs in sorted(pairs.items(), key=lambda p: -len(p[1]))
        ],
        "delays": [
            {
                "child": c.id,
                "parent": p.id,
                "seconds": elapsed.total_seconds(),
                "calendar_days": (c.day - p.day).days,
            }
            for elapsed, c, p in delays
            if elapsed == longest
        ],
        "responders": {mid: len(users) for mid, users in responses.items()},
        "phrases": [[m.id for m in values] for values in phrases[:20]],
        "keywords": terms,
        "cohort": cohort(messages, edges, calendar),
    }
