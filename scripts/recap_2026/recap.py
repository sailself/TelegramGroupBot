"""Offline 2026 recap profiler, review gate and immutable SQLite publisher."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import struct
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from archive import (
    RULES,
    START,
    Calendar,
    Message,
    metrics,
    quarter,
    read_chat,
    reply_edges,
    require,
)
from stories import SETTINGS, starter_quiz_questions, story

LIMIT = 10_000_000


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def identifier(value):
    require(type(value) is int and 0 < abs(value) < 2**63, "invalid account or chat ID")
    return value


def accounts(values):
    require(isinstance(values, list), "expected list of accounts")
    ids = {identifier(v) for v in values}
    require(all(v > 0 for v in ids), "account must be positive")
    return ids


def scope(kind, chat, user):
    identifier(chat)
    valid = (
        (kind == "group" and chat < 0 and type(user) is int and user == 0)
        or (kind == "user_group" and chat < 0 and identifier(user) > 0)
        or (kind == "user_private" and chat == identifier(user) and user > 0)
    )
    require(valid, "invalid report scope")
    return kind, chat, user


def plain(value, limit, optional=False):
    require(
        isinstance(value, str) and len(value) <= limit and (optional or value.strip()),
        "invalid content field",
    )
    require(
        not re.search(r"[\x00-\x08\x0b-\x1f\x7f]", value),
        "control characters in content",
    )
    return value


def utf16_len(value: str) -> int:
    require(isinstance(value, str), "expected string")
    return len(value.encode("utf-16-le")) // 2


def validate_quiz_questions(questions):
    require(
        isinstance(questions, list) and len(questions) <= 64,
        "invalid quiz questions list",
    )
    expected_keys = {
        "kind",
        "question",
        "options",
        "correct_index",
        "explanation",
        "subject_user_id",
    }
    for item in questions:
        require(
            isinstance(item, dict) and set(item) == expected_keys,
            "invalid quiz question",
        )
        plain(item["kind"], 32)
        question = plain(item["question"], 300)
        require(utf16_len(question) <= 300, "quiz question exceeds UTF-16 limit")
        options = item["options"]
        require(
            isinstance(options, list) and 2 <= len(options) <= 4,
            "invalid quiz option count",
        )
        seen = set()
        for option in options:
            text = plain(option, 100)
            require(utf16_len(text) <= 100, "quiz option exceeds UTF-16 limit")
            folded = text.strip().casefold()
            require(folded not in seen, "duplicate quiz option")
            seen.add(folded)
        correct_index = item["correct_index"]
        require(
            type(correct_index) is int and 0 <= correct_index < len(options),
            "invalid quiz correct_index",
        )
        explanation = plain(item["explanation"], 200)
        require(
            utf16_len(explanation) <= 200,
            "quiz explanation exceeds UTF-16 limit",
        )
        subject = item["subject_user_id"]
        require(
            subject is None or (type(subject) is int and 0 < subject < 2**63),
            "invalid quiz subject_user_id",
        )
    return questions


def validate(content):
    require(
        set(content) - {"highlight", "scene_core", "song_prompt", "group_public"}
        == {
            "title",
            "intro",
            "sections",
            "closing",
            "cutoff",
            "image_prompt",
            "motifs",
            "art_sha256",
        },
        "unexpected report field",
    )
    if "group_public" in content:
        require(type(content["group_public"]) is bool, "invalid group_public flag")
    plain(content["title"], 180)
    plain(content["intro"], 4096)
    if "highlight" in content:
        quote = content["highlight"]
        require(set(quote) == {"text", "credit"}, "invalid highlight")
        plain(quote["text"], 500)
        plain(quote["credit"], 180)
    plain(content["closing"], 4096, True)
    plain(content["cutoff"], 256)
    plain(content["image_prompt"], 8192, True)
    for field in ("scene_core", "song_prompt"):
        if field in content and content[field] is not None:
            plain(content[field], 4096, True)
    for key, limit in (("sections", 24), ("motifs", 12)):
        require(
            isinstance(content[key], list) and len(content[key]) <= limit,
            "invalid report list",
        )
    rows = 0
    for section in content["sections"]:
        require(
            set(section) - {"table"} == {"title", "body", "open"}
            and type(section["open"]) is bool,
            "invalid section",
        )
        plain(section["title"], 180)
        plain(section["body"], 8192)
        if "table" in section:
            table = section["table"]
            require(
                isinstance(table, list) and 2 <= len(table) <= 16,
                "invalid table height",
            )
            rows += len(table)
            require(rows <= 200, "too many rows")
            for row in table:
                require(
                    isinstance(row, list)
                    and 2 <= len(row) <= 5
                    and len(row) == len(table[0]),
                    "invalid table width",
                )
                for cell in row:
                    plain(cell, 120)
        require(
            not re.search(r"画[中里].*秘密|画[中里].*线索|创作灵感", section["title"]),
            "the renderer owns the legend and inspiration folds",
        )
    for motif in content["motifs"]:
        require(set(motif) == {"object", "meaning"}, "invalid motif")
        plain(motif["object"], 120)
        plain(motif["meaning"], 512)
    art = content["art_sha256"]
    require(art is None or re.fullmatch("[0-9a-f]{64}", art), "invalid art checksum")
    require(len(encode(content).encode()) <= 128 * 1024, "report too large")


def evidence_chunks(folder, messages, edges):
    """Store bounded JSONL slices with a quarterly index. Never cross report scopes."""
    folder.mkdir()
    parents = {child.id: parent.id for child, parent in edges}
    chunks = {}
    chunk = []
    size = 0
    current = 0

    def flush():
        name = f"q{current}-{len(chunks) + 1:05}.jsonl"
        blob = "".join(chunk).encode()
        (folder / name).write_bytes(blob)
        chunks[name] = digest(blob)
        chunk.clear()

    for msg in messages:
        q = quarter(msg.day)
        row = {
            "id": msg.id,
            "user": msg.user,
            "when": msg.when.isoformat(),
            "text": msg.text,
            "source": msg.source,
            "parent": parents.get(msg.id),
            "reply_to": msg.parent,
        }
        line = encode(row) + "\n"
        length = len(line.encode())
        if chunk and (q != current or len(chunk) >= 100 or size + length > 65536):
            flush()
            size = 0
        require(length <= 65536, "oversize evidence record")
        chunk.append(line)
        current = q
        size += length
    if chunk:
        flush()
    return chunks


def save_review(
    folder,
    number,
    key,
    calendar,
    messages,
    edges,
    missing,
    ledger,
    coverage,
    theme,
    keywords,
    names,
    usage=None,
):
    name = f"{number:04}"
    facts = metrics(messages, edges, missing, calendar, keywords)
    facts["ledger"] = Counter(ledger)
    if usage is not None:
        facts["usage"] = usage
    facts["coverage"] = coverage
    facts["messages"] = messages
    content = story(facts, calendar, key[0], theme, names, edges)
    validate(content)
    quiz_questions = (
        starter_quiz_questions(facts, calendar, theme, names)
        if key[0] == "group"
        else []
    )
    validate_quiz_questions(quiz_questions)
    del facts["messages"]
    chunks = evidence_chunks(folder / name, messages, edges)
    metadata = {
        "scope": key,
        "metric_version": RULES,
        "audience": key[0],
        "timezone": calendar.zone.key,
        "start_utc": calendar.start.isoformat(),
        "end_utc_exclusive": calendar.end.isoformat(),
        "theme": theme,
        "chunks": chunks,
        "facts": facts,
    }
    metadata["source_version"] = digest(encode(metadata).encode())
    draft = {
        "content": content,
        "art": None,
        "quotes": [],
        "evidence": ["calendar", "activity", "replies", "cohort", "audit", "keywords"],
        "reviewer_notes": "",
    }
    if key[0] == "group":
        draft["quiz_questions"] = quiz_questions
    write(folder / f"{name}.json", draft)
    return metadata


def review_chat(db, folder, index, config, through, excluded, private):
    if private:
        require(
            set(config) <= {"user_id", "opt_in", "timezone"}, "unknown DM configuration"
        )
        require(config.get("opt_in") is True, "DM requires opt_in")
        chat = identifier(config["user_id"])
        require(
            chat > 0 and chat not in excluded, "invalid or excluded private account"
        )
        theme = "city"
    else:
        require(
            set(config)
            <= {
                "chat_id",
                "timezone",
                "exclude",
                "portraits",
                "theme",
                "keywords",
                "names",
            },
            "unknown group configuration",
        )
        chat = identifier(config["chat_id"])
        require(chat < 0, "expected group ID")
        excluded = excluded | accounts(config.get("exclude", []))
        theme = config.get("theme", "city")
        require(theme in SETTINGS, "unknown group theme")
    calendar = Calendar(ZoneInfo(config.get("timezone", "UTC")), through)
    messages, ledger, coverage = read_chat(db, chat, calendar, excluded, private)
    if not messages:
        return
    edges, missing = reply_edges(messages)
    if private:
        key = scope("user_private", chat, chat)
        index.append(
            save_review(
                folder,
                len(index) + 1,
                key,
                calendar,
                messages,
                [],
                0,
                ledger[chat],
                coverage,
                theme,
                [],
                {},
            )
        )
        return
    by_author = defaultdict(list)
    for message in messages:
        by_author[message.user].append(message)
    names = {
        int(user): plain(name, 40) for user, name in config.get("names", {}).items()
    }
    require(names.keys() <= by_author.keys(), "named account outside eligible group")
    require(len(set(names.values())) == len(names), "duplicate display names")
    words = config.get("keywords", [])
    require(isinstance(words, list) and len(words) <= 20, "invalid keywords")
    keywords = [plain(word, 40) for word in words]
    require(
        len({word.casefold() for word in keywords}) == len(keywords),
        "duplicate keyword",
    )
    totals = Counter()
    for user in by_author:
        totals.update(ledger[user])
    key = scope("group", chat, 0)
    index.append(
        save_review(
            folder,
            len(index) + 1,
            key,
            calendar,
            messages,
            edges,
            missing,
            totals,
            {},
            theme,
            keywords,
            names,
            {user: ledger[user] for user in by_author if ledger[user]},
        )
    )
    selected = config.get("portraits", [])
    selected = set(by_author) if selected == "all" else accounts(selected)
    own_edges = defaultdict(list)
    for child, parent in edges:
        own_edges[child.user].append((child, parent))
    for user in sorted(selected & by_author.keys()):
        key = scope("user_group", chat, user)
        index.append(
            save_review(
                folder,
                len(index) + 1,
                key,
                calendar,
                by_author[user],
                own_edges[user],
                0,
                ledger[user],
                {},
                theme,
                keywords,
                {},
            )
        )


def profile(args):
    config = read(args.config)
    require(
        set(config) <= {"through", "groups", "dms", "exclude"}, "unknown config key"
    )
    through = date.fromisoformat(config["through"])
    require(START <= through <= date(2026, 12, 31), "invalid cutoff")
    excluded = accounts(config.get("exclude", []))
    folder = args.review
    folder.mkdir(mode=0o700, parents=True)
    index = []
    seen = set()
    with closing(
        sqlite3.connect(args.snapshot.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        for private, field in ((False, "groups"), (True, "dms")):
            for entry in config.get(field, []):
                chat = entry["user_id" if private else "chat_id"]
                require(chat not in seen, "duplicate chat")
                seen.add(chat)
                review_chat(db, folder, index, entry, through, excluded, private)
    require(index, "no eligible material")
    write(folder / "index.json", index)
    print(f"Prepared {len(index)} reports for local review.")


def artwork(path):
    require(path.stat().st_size <= LIMIT, "image exceeds 10 MB")
    blob = path.read_bytes()
    require(
        len(blob) <= LIMIT and blob.startswith(b"\x89PNG\r\n\x1a\n"), "expected PNG"
    )
    offset = 8
    kinds = []
    while offset + 12 <= len(blob):
        size, kind = struct.unpack_from(">I4s", blob, offset)
        end = offset + 12 + size
        require(end <= len(blob), "truncated PNG")
        expected = struct.unpack_from(">I", blob, end - 4)[0]
        require(
            zlib.crc32(blob[offset + 4 : end - 4]) == expected, "PNG checksum mismatch"
        )
        if kind == b"IHDR":
            require(size == 13 and not kinds, "invalid PNG header")
            width, height = struct.unpack_from(">II", blob, offset + 8)
            require(
                0 < width <= 4096
                and 0 < height <= 4096
                and max(width, height) <= 20 * min(width, height),
                "invalid PNG dimensions",
            )
        kinds.append(kind)
        offset = end
        if kind == b"IEND":
            break
    require(
        offset == len(blob)
        and kinds[:1] == [b"IHDR"]
        and b"IDAT" in kinds
        and kinds[-1:] == [b"IEND"],
        "invalid PNG",
    )
    return blob


def _reviewed_with_quizzes(folder, name, record):
    key = scope(*record["scope"])
    require(
        record["metric_version"] == RULES and record["audience"] == key[0],
        "wrong evidence scope",
    )
    source = {
        field: value for field, value in record.items() if field != "source_version"
    }
    require(
        record["source_version"] == digest(encode(source).encode()),
        "evidence index changed",
    )
    draft = read(folder / f"{name}.json")
    content = draft["content"]
    require(content["art_sha256"] is None, "set art using the draft art field")
    validate(content)
    if key[0] == "user_private":
        require(
            content.get("group_public") is not True,
            "private DM report cannot be marked group_public",
        )
    quiz_questions = draft.get("quiz_questions", [])
    if key[0] != "group":
        require(quiz_questions == [], "personal reports cannot include quiz questions")
    validate_quiz_questions(quiz_questions)
    quoted = {q["id"]: q for q in draft["quotes"]}
    if "highlight" in content:
        require(
            any(
                item["text"] == content["highlight"]["text"] for item in quoted.values()
            ),
            "missing highlight evidence",
        )
    require(len(quoted) == len(draft["quotes"]), "duplicate quote reference")
    zone = ZoneInfo(record["timezone"])
    local_end = datetime.fromisoformat(record["end_utc_exclusive"]).astimezone(zone)
    calendar = Calendar(zone, local_end.date() - timedelta(days=1))
    require(
        record["start_utc"] == calendar.start.isoformat()
        and record["end_utc_exclusive"] == calendar.end.isoformat(),
        "invalid calendar",
    )
    messages = []
    for filename, sha in record["chunks"].items():
        require(
            re.fullmatch(r"q[1-4]-\d{5,}\.jsonl", filename), "invalid evidence filename"
        )
        blob = (folder / name / filename).read_bytes()
        require(len(blob) <= 65536 and digest(blob) == sha, "evidence changed")
        rows = blob.splitlines()
        require(0 < len(rows) <= 100, "invalid evidence chunk")
        for line in rows:
            row = json.loads(line)
            require(
                type(row["id"]) is int and identifier(row["user"]) > 0,
                "wrong evidence identity",
            )
            require(key[0] == "group" or row["user"] == key[2], "wrong evidence author")
            when = calendar.local(row["when"])
            require(
                when is not None and filename.startswith(f"q{quarter(when)}-"),
                "evidence outside calendar",
            )
            messages.append(
                Message(
                    row["id"],
                    row["user"],
                    when,
                    row["text"],
                    row["reply_to"],
                    row["source"],
                )
            )
            if row["id"] in quoted:
                quote = quoted.pop(row["id"])
                require(
                    quote["user"] == row["user"]
                    and plain(quote["text"], 4096) in row["text"]
                    and quote["text"] in encode(content).replace("\\n", "\n"),
                    "quote does not match its source",
                )
    require(not quoted, "unknown quote")
    facts = record["facts"]
    require(
        len({m.id for m in messages}) == len(messages) == facts["total"],
        "wrong source count",
    )
    sources = {m.id for m in messages}
    for claim in draft["evidence"]:
        if isinstance(claim, dict):
            require(
                claim.get("messages") and set(claim["messages"]) <= sources,
                "unverified claim",
            )
        else:
            require(
                claim
                in {"calendar", "activity", "replies", "cohort", "audit", "keywords"},
                "unknown evidence category",
            )
    if key[0] == "group":
        if "usage" in facts:
            summed = Counter()
            authors = {m.user for m in messages}
            for user, stats in facts["usage"].items():
                require(int(user) in authors, "foreign usage record")
                summed.update(stats)
            require(summed == Counter(facts["ledger"]), "usage totals disagree")
        edges, missing = reply_edges(messages)
        calculated = metrics(messages, edges, missing, calendar, facts["keywords"])
        require(
            all(
                encode(value) == encode(facts[field])
                for field, value in calculated.items()
            ),
            "recomputed group statistics differ",
        )
    else:
        calculated = metrics(messages, [], 0, calendar, facts["keywords"])
        for field in (
            "total",
            "accounts",
            "daily",
            "months",
            "hours",
            "median",
            "keywords",
        ):
            require(
                encode(calculated[field]) == encode(facts[field]),
                "recomputed personal statistics differ",
            )
    art = None
    if draft["art"] is not None:
        path = (folder / draft["art"]).resolve()
        require(
            path.is_relative_to(folder.resolve()), "art must be inside review directory"
        )
        art = artwork(path)
        content["art_sha256"] = digest(art)
    require(draft["evidence"], "missing evidence")
    validate(content)
    return key, content, art, digest(encode([record, draft]).encode()), quiz_questions


def reviewed(folder, name, record):
    return _reviewed_with_quizzes(folder, name, record)[:4]


def approvals(args):
    folder = args.review
    index = read(folder / "index.json")
    selected = args.only or [f"{i + 1:04}" for i in range(len(index))]
    required = {f"{i + 1:04}": row for i, row in enumerate(index)}
    require(set(selected) <= required.keys(), "unknown draft number")
    approved = {name: reviewed(folder, name, required[name])[3] for name in selected}
    write(folder / "approved.json", approved)
    print(f"Approved {len(approved)} reports.")


def publish(args):
    folder = args.review
    index = read(folder / "index.json")
    reports = []
    coverage = []
    quiz_questions = {}
    for name, signature in read(folder / "approved.json").items():
        require(
            re.fullmatch(r"\d{4,}", name) and 0 < int(name) <= len(index),
            "invalid draft number",
        )
        record = index[int(name) - 1]
        key, content, art, actual, quizzes = _reviewed_with_quizzes(
            folder, name, record
        )
        require(actual == signature, "draft or art changed after approval")
        reports.append((key, content, art))
        if quizzes:
            quiz_questions[key[1]] = quizzes
        coverage.append(
            (
                *key,
                record["timezone"],
                record["start_utc"],
                record["end_utc_exclusive"],
                record["metric_version"],
            )
        )
    install(args, reports, coverage, quiz_questions)


def install(args, reports, coverage=None, quiz_questions=None):
    edition = args.edition
    require(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", edition), "invalid edition ID"
    )
    require(reports, "empty edition")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{edition}.sqlite"
    artdir = root / edition / "art"
    require(not target.exists(), "edition already exists")
    artdir.mkdir(parents=True)
    with TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / "edition.sqlite"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE manifest(year INTEGER,edition_id TEXT,format_version INTEGER)"
            )
            db.execute("INSERT INTO manifest VALUES(2026,?,1)", (edition,))
            if coverage:
                db.execute(
                    "CREATE TABLE coverage(scope_kind TEXT,chat_id INTEGER,user_id INTEGER,"
                    "timezone TEXT,start_utc TEXT,end_utc_exclusive TEXT,metric_version TEXT,"
                    "PRIMARY KEY(scope_kind,chat_id,user_id))"
                )
                db.executemany("INSERT INTO coverage VALUES(?,?,?,?,?,?,?)", coverage)
            db.execute(
                "CREATE TABLE reports(scope_kind TEXT,chat_id INTEGER,user_id INTEGER,"
                "content_json TEXT,PRIMARY KEY(scope_kind,chat_id,user_id))"
            )
            db.execute(
                "CREATE TABLE quiz_questions("
                "chat_id INTEGER NOT NULL,"
                "question_index INTEGER NOT NULL,"
                "kind TEXT NOT NULL,"
                "question TEXT NOT NULL,"
                "options_json TEXT NOT NULL,"
                "correct_index INTEGER NOT NULL,"
                "explanation TEXT NOT NULL,"
                "subject_user_id INTEGER,"
                "PRIMARY KEY(chat_id, question_index))"
            )
            group_chats = set()
            for key, content, art in reports:
                scope(*key)
                validate(content)
                if key[0] == "user_private":
                    require(
                        content.get("group_public") is not True,
                        "private DM report cannot be marked group_public",
                    )
                if key[0] == "group":
                    group_chats.add(key[1])
                db.execute(
                    "INSERT INTO reports VALUES(?,?,?,?)", (*key, encode(content))
                )
                if art:
                    asset = artdir / (content["art_sha256"] + ".png")
                    asset.write_bytes(art)
                    require(
                        digest(asset.read_bytes()) == content["art_sha256"],
                        "art write failed",
                    )
            if quiz_questions:
                for chat_id, items in quiz_questions.items():
                    identifier(chat_id)
                    require(chat_id < 0, "quiz chat_id must be a group")
                    require(chat_id in group_chats, "quiz chat missing from edition")
                    validate_quiz_questions(items)
                    for index, item in enumerate(items):
                        db.execute(
                            "INSERT INTO quiz_questions VALUES(?,?,?,?,?,?,?,?)",
                            (
                                chat_id,
                                index,
                                item["kind"],
                                item["question"],
                                encode(item["options"]),
                                item["correct_index"],
                                item["explanation"],
                                item["subject_user_id"],
                            ),
                        )
            require(
                db.execute("PRAGMA integrity_check").fetchone() == ("ok",),
                "integrity error",
            )
        checksum = digest(path.read_bytes())
        path.rename(target)
        pointer = Path(temp) / "current.json"
        write(pointer, {"edition_id": edition, "sha256": checksum})
        os.replace(pointer, root / "current.json")
    print(f"Activated {edition} with {len(reports)} reports.")


def demo(args):
    """Fictional stories, explicitly bound to a local test chat and requester."""
    chat, user = args.group_id, args.user_id
    arts = artwork(args.art) if args.art else None
    reports = []
    quiz_questions = {}
    keys = []
    if chat is not None:
        keys.extend([scope("group", chat, 0), scope("user_group", chat, user)])
    if args.dm_opt_in:
        keys.append(scope("user_private", user, user))
    for key in keys:
        kind = key[0]
        group = kind == "group"
        private = kind == "user_private"
        title = (
            "《一月寄出的船，七月靠岸》"
            if group
            else "《这一年，你向世界提出的问题》"
            if private
            else "《你把一条河折进了口袋》"
        )
        intro = (
            "一月的第一场雪里，有人问纸船能漂多远。七月，河对岸传来一句「到这儿了」。"
            if group
            else "年初，你问我，纸船为什么能浮在水上。入秋，你又问，怎么才能让它顺流走得更远。"
            if private
            else "那天你在纸船上写了个问号。半年后，你回来给它添了一面小旗。"
        )
        sections = [
            {
                "title": "🔍 画的灵感",
                "body": "一月的问号折成了纸船，七月的回信化作岸边的灯。",
                "open": False,
            },
            {
                "title": "🏆 最慢的快递" if group else "写给七月的你",
                "body": "这封信在河面上走了整整半年。有人给它留了个靠岸的地方。",
                "open": True,
            },
            {
                "title": "片尾彩蛋",
                "body": "船底还有一行小字。明年，换你来掌舵。",
                "open": False,
            },
        ]
        if private:
            sections[0]["body"] = "这只纸船，来自你年初问起的那个小小的物理谜题。"
            sections[1]["title"] = "写给秋天的你"
            sections[1]["body"] = (
                "你把问题从水面带到了河流里。下一次，试着给船加一面帆？"
            )
            sections[2]["body"] = "给明年的自己留一张纸，等你来折。"
        prompt = (
            "温暖的水彩插画，窗边灯光，河面上的小纸船，一个人走过夏天的桥。无文字。"
        )
        generate = args.generate_personal and not group
        art = None if generate else arts
        motifs = (
            [{"object": "小纸船", "meaning": "载着一月的问号。"}] if generate else []
        )
        scene_core = "横幅插画，窗边灯光，河面上的小纸船，一个人走过夏天的桥。" + (
            "画中清晰可辨的物件有" + "、".join(m["object"] for m in motifs) + "。"
            if motifs
            else ""
        )
        content = {
            "title": title,
            "intro": intro,
            "sections": sections,
            "closing": "明年见。留一盏灯，等你回来。",
            "cutoff": "2026 · 虚构示例",
            "image_prompt": prompt if generate else "",
            "scene_core": scene_core,
            "motifs": motifs,
            "art_sha256": digest(art) if art else None,
        }
        if kind == "user_group":
            content["group_public"] = True
        if group:
            content["song_prompt"] = (
                "Dreamy city-pop indie, electric piano, warm bassline, muted brass, "
                "gentle reverb guitar, 94 BPM, twilight riverside glow. "
                "Chinese lyrics with airy wistful vocals. "
                "Structure: [Intro][Verse][Chorus][Bridge][Outro]. "
                "Theme: 《一月寄出的船，七月靠岸》. Grounded in fictional 2026 demo data. "
                "No usernames, IDs, or direct quotes."
            )
            quiz_questions[chat] = [
                {
                    "kind": "lore",
                    "question": "在这则虚构示例里，纸船是在哪个月份寄出的？",
                    "options": ["一月", "三月", "七月", "十月"],
                    "correct_index": 0,
                    "explanation": "故事开头写到，一月的第一场雪里有人问纸船能漂多远。",
                    "subject_user_id": None,
                },
                {
                    "kind": "lore",
                    "question": "纸船最终在哪个月份靠岸并收到回信？",
                    "options": ["五月", "六月", "七月", "九月"],
                    "correct_index": 2,
                    "explanation": "七月，河对岸传来一句「到这儿了」。",
                    "subject_user_id": None,
                },
                {
                    "kind": "stats",
                    "question": "这封信在河面上大约走了多久？",
                    "options": ["一个月", "三个月", "半年", "一整年"],
                    "correct_index": 2,
                    "explanation": "从一月到七月，这封信在河面上走了整整半年。",
                    "subject_user_id": None,
                },
            ]
        reports.append((key, content, art))
    install(args, reports, quiz_questions=quiz_questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, action in (
        ("profile", profile),
        ("approve", approvals),
        ("publish", publish),
        ("demo", demo),
    ):
        command = sub.add_parser(name)
        command.set_defaults(action=action)
        if name != "demo":
            command.add_argument("--review", type=Path, required=True)
        if name in ("demo", "publish"):
            command.add_argument("--edition", required=True)
            command.add_argument(
                "--output", type=Path, default=Path("data/recaps/2026")
            )
        if name == "profile":
            command.add_argument("--snapshot", type=Path, required=True)
            command.add_argument("--config", type=Path, required=True)
        elif name == "approve":
            command.add_argument("--only", nargs="+")
        elif name == "demo":
            command.add_argument("--group-id", type=int)
            command.add_argument("--user-id", type=int, required=True)
            command.add_argument("--art", type=Path)
            command.add_argument("--generate-personal", action="store_true")
            command.add_argument("--dm-opt-in", action="store_true")
    args = parser.parse_args()
    try:
        args.action(args)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        sqlite3.Error,
        OverflowError,
    ) as exc:
        parser.exit(
            1, f"Failed ({type(exc).__name__}). Check inputs and review files.\n"
        )


if __name__ == "__main__":
    main()
