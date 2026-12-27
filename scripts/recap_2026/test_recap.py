import json
import sqlite3
import struct
import unittest
import zlib
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from archive import Calendar, Message, authored_input, cohort, metrics, reply_edges
from rankings import ranked
from recap import (
    approvals,
    artwork,
    demo,
    digest,
    profile,
    publish,
    read,
    save_review,
    utf16_len,
    validate,
    validate_quiz_questions,
    write,
)
from stories import SONG_STYLES, starter_quiz_questions


def pixel():
    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload))
        )

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\0\0\0\0"))
        + chunk(b"IEND", b"")
    )


class CalendarTests(unittest.TestCase):
    def test_boundaries_and_dst(self):
        shanghai = Calendar(ZoneInfo("Asia/Shanghai"), date(2026, 12, 24))
        self.assertEqual(shanghai.label, "北京时间（东八区）")
        self.assertEqual(shanghai.zone.key, "Asia/Shanghai")
        self.assertEqual(len(shanghai.dates), 358)
        self.assertIsNone(shanghai.local("2025-12-31T15:59:59Z"))
        self.assertEqual(shanghai.local("2025-12-31 16:00:00").date(), date(2026, 1, 1))
        self.assertIsNone(shanghai.local("2026-12-24T16:00:00Z"))
        ny = Calendar(ZoneInfo("America/New_York"), date(2026, 12, 24))
        start = ny.local("2026-03-08 01:30:00-05:00")
        end = ny.local("2026-03-08 03:30:00-04:00")
        self.assertEqual(
            start.astimezone(timezone.utc) + timedelta(hours=1),
            end.astimezone(timezone.utc),
        )
        self.assertEqual(ny.local(int(end.timestamp()) * 1000), end)

    def test_cycles_and_lamps(self):
        calendar = Calendar(ZoneInfo("UTC"), date(2026, 2, 1))
        messages = []
        for day in calendar.dates:
            when = datetime.combine(day, datetime.min.time(), timezone.utc)
            for user in (1, 2, 3):
                messages.append(Message(len(messages) + 1, user, when, "x", None))
            if day.day == 1:
                start = len(messages) - 3
                for user, parent in ((1, 2), (2, 3), (3, 1), (1, 3), (3, 2), (2, 1)):
                    messages.append(
                        Message(len(messages) + 1, user, when, "y", start + parent)
                    )
        edges, missing = reply_edges(messages)
        result = cohort(messages, edges, calendar)
        self.assertEqual(missing, 0)
        self.assertEqual(result["lamps"], 6)
        self.assertEqual(result["possible"], 6)
        self.assertEqual(result["cycles"], ["2026-01-01", "2026-02-01"])
        self.assertEqual(len(result["replies"]), 12)
        missing_day = [
            m for m in messages if not (m.user == 1 and m.day == date(2026, 1, 2))
        ]
        self.assertEqual(cohort(missing_day, edges, calendar)["seats"], [2, 3])

    def test_dm_enrichment(self):
        for label in ["Telegraph", "Twitter", "Webpage", "Article"]:
            text = f"Ask AI bot: What? [{label} content extracted from https://example.org] private"
            self.assertEqual(authored_input(text, True, True), "")
        for text in [
            "Ask AI bot: Question: ambiguous",
            "Ask AI bot: generated\nModel: test",
            "Ask AI bot: Context from replied message: old\nQuestion: new",
            "Ask AI bot: I have too much to say. View it here.",
        ]:
            self.assertEqual(authored_input(text, True, True), "")
        self.assertEqual(
            authored_input(
                "/q What?\n\n<source kind='twitter'>private</source>", True, False
            ),
            "What?",
        )
        self.assertEqual(
            authored_input(
                'Ask AI bot: Context from replied message: "old"\n\nQuestion: new',
                True,
                True,
            ),
            "new",
        )
        self.assertEqual(authored_input("Ask AI bot: secret", False, True), "")
        for text in [
            "Ask AI bot: [assistant] private",
            "Quoted from: someone else",
            "Ask AI bot: [Forwarded] private",
            "回复：冲突",
            "Ask AI bot: > private",
            "Ask AI bot: [Telegraph content extracted from x]",
        ]:
            self.assertEqual(authored_input(text, True, True), "")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = SimpleNamespace(
            snapshot=root / "source.db",
            config=root / "config.json",
            review=root / "review",
            output=root / "published",
            edition="demo1",
            only=None,
        )
        self.config = {
            "through": "2026-12-24",
            "groups": [
                {
                    "chat_id": -1,
                    "timezone": "America/New_York",
                    "portraits": "all",
                    "theme": "tavern",
                    "exclude": [44],
                    "keywords": ["船"],
                },
                {"chat_id": -2, "portraits": [10]},
            ],
            "dms": [{"user_id": 10, "opt_in": True}],
        }
        write(self.args.config, self.config)
        db = sqlite3.connect(self.args.snapshot)
        db.executescript("""
            CREATE TABLE messages(chat_id INTEGER,message_id INTEGER,user_id INTEGER,date TEXT,text TEXT,
             reply_to_message_id INTEGER,is_command INTEGER,asks_ai INTEGER,is_synthetic_record INTEGER,is_bot INTEGER);
            CREATE TABLE llm_invocations(id INTEGER,chat_id INTEGER,message_id INTEGER,user_id INTEGER,created_at TEXT,message_text TEXT);
            CREATE TABLE llm_requests(invocation_id INTEGER,total_tokens INTEGER,input_tokens INTEGER,output_tokens INTEGER);
        """)
        db.executemany(
            "INSERT INTO messages VALUES(?,?,?,?,?,?,?,?,?,?)",
            [
                (-1, 1, 10, "2026-01-01T05:00:00Z", "纸船", None, 0, 0, 0, 0),
                (-1, 2, 11, "2026-07-02 04:00:00", "回信", 1, 0, 0, 0, 0),
                (-1, 3, 44, "2026-01-04", "relay", 1, 0, 0, 0, 0),
                (-1, 4, 11, "2026-09-04", "answer", 2, 0, 0, 1, 0),
                (-1, 5, 11, "2026-09-05", "/q question", 1, 1, 1, 0, 0),
                (-1, 6, 11, "2026-09-06", "船", 3, 0, 0, 0, 0),
                (-1, 7, 10, "2026-12-25T05:00:00Z", "partial", 1, 0, 0, 0, 0),
                (-1, 8, 12, "2026-09-06", "robot", 1, 0, 0, 0, 1),
                (-2, 1, 10, "2026-06-03", "OTHER", None, 0, 0, 0, 0),
                (-2, 2, 10, "2026-06-06", "more", 1, 0, 0, 0, 0),
                (10, 1, 10, "2026-01-03", "Ask AI bot: stale", None, 1, 1, 1, 0),
                (
                    10,
                    2,
                    10,
                    "2026-02-05",
                    'Ask AI bot: Context from replied message: "secret"\n\nQuestion: Why?',
                    1,
                    1,
                    1,
                    1,
                    0,
                ),
                (
                    10,
                    3,
                    10,
                    "2026-03-05",
                    "Ask AI bot: [Twitter content extracted from x] hidden",
                    1,
                    1,
                    1,
                    1,
                    0,
                ),
                (10, 4, 10, "2026-04-01", "writing", None, 0, 0, 0, 0),
                (10, 4, 11, "2026-04-01", "intruder", None, 0, 0, 0, 0),
                (10, 5, 10, "2026-04-01", "answer", None, 0, 0, 1, 0),
                (10, 6, 10, "2026-04-01", "Ask AI bot: quoted-only", 5, 1, 1, 1, 0),
            ],
        )
        db.executemany(
            "INSERT INTO llm_invocations VALUES(?,?,?,?,?,?)",
            [
                (1, 10, 1, 10, "2026-01-03", "/q original"),
                (2, 10, 2, 11, "2026-02-05", "/q stolen"),
                (3, -2, 2, 10, "2026-02-05", "/q unrelated"),
                (4, -1, 5, 11, "2026-09-05", "/q question"),
            ],
        )
        db.executemany(
            "INSERT INTO llm_requests VALUES(?,?,?,?)",
            [(4, None, 3, 4), (4, None, None, None)],
        )
        db.commit()
        db.close()

    def test_scope_and_reproducibility(self):
        original = self.args.snapshot.read_bytes()
        profile(self.args)
        self.assertEqual(self.args.snapshot.read_bytes(), original)
        index = read(self.args.review / "index.json")
        self.assertEqual(len(index), 6)
        group = index[0]["facts"]
        self.assertEqual(group["total"], 3)
        self.assertEqual(group["keywords"]["船"]["days"], 2)
        self.assertEqual(group["missing"], 1)
        self.assertEqual(group["replies"], 1)
        self.assertEqual(group["delays"][0]["calendar_days"], 182)
        self.assertEqual(
            group["ledger"],
            {"invocations": 1, "requests": 2, "known_requests": 1, "tokens": 7},
        )
        self.assertEqual(index[1]["facts"]["total"], 1)
        self.assertEqual(index[2]["facts"]["total"], 2)
        self.assertEqual(index[4]["facts"]["total"], 2)
        dm = index[-1]["facts"]
        self.assertEqual(dm["total"], 3)
        self.assertEqual(dm["coverage"]["1"], {"audit": 1, "fallback": 1, "skipped": 1})
        raw = "".join(
            path.read_text(encoding="utf-8")
            for path in (self.args.review / "0006").glob("*.jsonl")
        )
        self.assertIn("original", raw)
        self.assertIn("Why?", raw)
        for excluded in (
            "secret",
            "intruder",
            "OTHER",
            "hidden",
            "stale",
            "stolen",
            "unrelated",
            "answer",
            "quoted-only",
        ):
            self.assertNotIn(excluded, raw)
        approvals(self.args)
        publish(self.args)
        pointer = read(self.args.output / "current.json")
        path = self.args.output / "demo1.sqlite"
        self.assertEqual(digest(path.read_bytes()), pointer["sha256"])
        self.assertNotIn(b"OTHER", path.read_bytes())
        self.assertNotIn(b"original", path.read_bytes())
        self.assertNotIn(b"secret", path.read_bytes())
        db = sqlite3.connect(path)
        self.assertEqual(
            db.execute("SELECT * FROM manifest").fetchall(), [(2026, "demo1", 1)]
        )
        self.assertEqual(db.execute("SELECT COUNT(*) FROM reports").fetchone(), (6,))
        db.close()
        with self.assertRaises(ValueError):
            publish(self.args)

    def test_dm_requires_opt_in(self):
        self.config["dms"][0]["opt_in"] = False
        write(self.args.config, self.config)
        with self.assertRaises(ValueError):
            profile(self.args)

    def test_index_and_claim_checks(self):
        profile(self.args)
        self.args.only = ["0001"]
        path = self.args.review / "0001.json"
        draft = read(path)
        draft["evidence"].append({"field": "intro", "messages": [1234]})
        write(path, draft)
        with self.assertRaises(ValueError):
            approvals(self.args)
        draft["evidence"].pop()
        draft["content"]["sections"].append(
            {"title": "画里藏着的秘密", "body": "duplicate", "open": False}
        )
        write(path, draft)
        with self.assertRaises(ValueError):
            approvals(self.args)
        draft["content"]["sections"].pop()
        write(path, draft)
        approvals(self.args)
        index_path = self.args.review / "index.json"
        index = read(index_path)
        index[0]["facts"]["total"] = 99
        write(index_path, index)
        with self.assertRaises(ValueError):
            publish(self.args)
        self.assertFalse((self.args.output / "current.json").exists())

    def test_ties_and_anonymous_default(self):
        calendar = Calendar(ZoneInfo("UTC"), date(2026, 12, 31))
        messages = [
            Message(
                i,
                10,
                datetime.combine(day, datetime.min.time(), timezone.utc),
                "private phrase",
                None,
            )
            for i, day in enumerate(calendar.dates, 1)
        ]
        self.args.review.mkdir()
        for i, key in enumerate([("group", -1, 0), ("user_group", -1, 10)], 1):
            save_review(
                self.args.review,
                i,
                key,
                calendar,
                messages,
                [],
                0,
                {},
                {},
                "tavern",
                [],
                {},
            )
            content = read(self.args.review / f"{i:04}.json")["content"]
            self.assertNotIn("private phrase", str(content))
            self.assertIn("365 个日期并列", str(content))
            self.assertNotIn("12月31日、", str(content))
            self.assertNotIn("秘密", str(content["sections"]))

    def test_dm_only_demo(self):
        args = self.args
        args.group_id = None
        args.user_id = 10
        args.dm_opt_in = True
        args.generate_personal = False
        args.art = self.args.config.with_suffix(".png")
        args.art.write_bytes(pixel())
        demo(args)
        db = sqlite3.connect(args.output / "demo1.sqlite")
        self.assertEqual(
            db.execute("SELECT scope_kind,chat_id,user_id FROM reports").fetchall(),
            [("user_private", 10, 10)],
        )
        db.close()

    def test_quote_and_art_approval(self):
        profile(self.args)
        self.args.only = ["0001"]
        path = self.args.review / "0001.json"
        draft = read(path)
        draft["content"]["highlight"] = {"text": "回信", "credit": "Fixture"}
        write(path, draft)
        with self.assertRaises(ValueError):
            approvals(self.args)
        draft["content"]["intro"] += "「回信」"
        draft["quotes"] = [{"id": 2, "user": 10, "text": "回信"}]
        write(path, draft)
        with self.assertRaises(ValueError):
            approvals(self.args)
        draft["quotes"][0]["user"] = 11
        draft["art"] = "cover.png"
        image = self.args.review / "cover.png"
        image.write_bytes(pixel())
        write(path, draft)
        approvals(self.args)
        draft["content"]["intro"] += "changed"
        write(path, draft)
        with self.assertRaises(ValueError):
            publish(self.args)
        approvals(self.args)
        publish(self.args)
        asset = self.args.output / "demo1" / "art" / (digest(pixel()) + ".png")
        self.assertEqual(asset.read_bytes(), pixel())
        image.write_bytes(pixel()[:-1])
        with self.assertRaises(ValueError):
            artwork(image)

    def test_large_group_tables_keep_ties_weights_and_private_aliases(self):
        self.assertEqual(
            list(ranked({5: 7, 2: 7, 3: 3})), [("1", 2, 7), ("1", 5, 7), ("3", 3, 3)]
        )
        self.args.review.mkdir()
        calendar = Calendar(ZoneInfo("UTC"), date(2026, 1, 2))
        authors = [10, 11, 10, 11, 10, 12, 13, 14]
        messages = [
            Message(
                i,
                u,
                datetime(2026, 1, 1, 2, 0, i, tzinfo=timezone.utc),
                "private phrase",
                i - 1 if i else None,
            )
            for i, u in enumerate(authors)
        ]
        edges, missing = reply_edges(messages)
        use = Counter(tokens=250, invocations=2, requests=2, known_requests=2)
        index = [
            save_review(
                self.args.review,
                1,
                ("group", -1, 0),
                calendar,
                messages,
                edges,
                missing,
                use,
                {},
                "tea",
                [],
                {10: "Boat", 11: "Moon"},
                {10: use},
            )
        ]
        write(self.args.review / "index.json", index)
        content = read(self.args.review / "0001.json")["content"]
        self.assertNotIn("private phrase", str(content))
        sections = content["sections"]
        self.assertTrue(sections[0]["open"])

        def table(title):
            return next(s["table"] for s in sections if title in s["title"])

        self.assertEqual(table("发言榜")[1], ["1", "Boat", "3", "1"])
        self.assertEqual(table("互回榜")[1:], [["1", "Boat × Moon", "4", "2 / 2"]])
        self.assertEqual(table("AI 用量")[1], ["1", "Boat", "2", "250"])
        self.assertEqual(table("跨时区接力榜")[1], ["1", "Boat", "3", "100.0%"])
        self.args.only = ["0001"]
        approvals(self.args)
        table("发言榜")[1].pop()
        with self.assertRaises(ValueError):
            validate(content)

    def test_ascii_keyword_uses_word_boundaries(self):
        cal = Calendar(ZoneInfo("UTC"), date(2026, 12, 24))
        base = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
        msgs = [
            Message(1, 10, base, "wait for my email", None),
            Message(2, 10, base, "用 AI 写代码", None),
            Message(3, 10, base, "ai?", None),
            Message(4, 10, base, "去Costco买菜", None),
        ]
        result = metrics(msgs, [], 0, cal, ["ai", "Costco"])
        self.assertEqual(result["keywords"]["ai"]["refs"], [2, 3])
        self.assertEqual(result["keywords"]["Costco"]["refs"], [4])

    def test_synthetic_demo(self):
        args = self.args
        args.group_id = -1
        args.user_id = 10
        args.dm_opt_in = False
        args.generate_personal = False
        args.art = None
        demo(args)
        db = sqlite3.connect(args.output / "demo1.sqlite")
        self.assertEqual(
            db.execute("SELECT scope_kind,chat_id,user_id FROM reports").fetchall(),
            [("group", -1, 0), ("user_group", -1, 10)],
        )
        group_content = json.loads(
            db.execute(
                "SELECT content_json FROM reports WHERE scope_kind='group'"
            ).fetchone()[0]
        )
        self.assertIn("scene_core", group_content)
        self.assertIn("song_prompt", group_content)
        quizzes = db.execute(
            "SELECT chat_id,question_index,kind,question,options_json,correct_index,explanation,subject_user_id "
            "FROM quiz_questions ORDER BY question_index"
        ).fetchall()
        self.assertEqual(len(quizzes), 3)
        self.assertEqual([row[1] for row in quizzes], [0, 1, 2])
        self.assertTrue(all(row[0] == -1 and row[7] is None for row in quizzes))
        db.close()

    def test_optional_scene_core_and_song_prompt_validation(self):
        base = {
            "title": "标题",
            "intro": "开场",
            "sections": [],
            "closing": "收尾",
            "cutoff": "2026",
            "image_prompt": "插画",
            "motifs": [],
            "art_sha256": None,
        }
        # Omitted fields remain valid for backward compatibility.
        validate(dict(base))
        validate({**base, "scene_core": None, "song_prompt": None})
        validate({**base, "scene_core": "横幅插画", "song_prompt": SONG_STYLES["city"]})
        with self.assertRaises(ValueError):
            validate({**base, "scene_core": "a" * 4097})
        with self.assertRaises(ValueError):
            validate({**base, "song_prompt": "bad\x00prompt"})

    def test_validate_quiz_questions_enforces_limits_and_uniqueness(self):
        valid_item = {
            "kind": "stats",
            "question": "哪一天最热闹？",
            "options": ["1月1日", "2月2日"],
            "correct_index": 0,
            "explanation": "1月1日消息最多。",
            "subject_user_id": None,
        }
        validate_quiz_questions([valid_item])
        validate_quiz_questions([{**valid_item, "subject_user_id": 42}])
        self.assertEqual(utf16_len("🙂"), 2)
        invalid_cases = [
            {**valid_item, "options": ["🙂" * 51, "乙"]},
            {**valid_item, "options": ["Yes ", "yes"]},
            {**valid_item, "options": ["Only one"]},
            {**valid_item, "options": ["A", "B", "C", "D", "E"]},
            {**valid_item, "correct_index": 2},
            {**valid_item, "correct_index": True},
            {**valid_item, "question": "🙂" * 151},
            {**valid_item, "explanation": "🙂" * 101},
            {**valid_item, "subject_user_id": 0},
            {**valid_item, "subject_user_id": -5},
            {**valid_item, "subject_user_id": True},
            {**valid_item, "extra": "nope"},
        ]
        for bad in invalid_cases:
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate_quiz_questions([bad])

    def test_starter_quiz_questions_big_and_small_groups(self):
        cal = Calendar(ZoneInfo("UTC"), date(2026, 2, 10))
        # Big group (>= 5 accounts) with unique peak day, peak hour, keyword winner, and full-attendance seat.
        big_msgs = []
        mid = 1
        for day in cal.dates:
            for user in (10, 11, 12, 13, 14):
                text = "喝茶" if day.day % 2 == 0 else "散步"
                if day == date(2026, 1, 15) and user == 10:
                    text = "咖啡"
                hour = 22 if day.day % 3 else 10
                big_msgs.append(
                    Message(
                        mid,
                        user,
                        datetime(day.year, day.month, day.day, hour, 0, tzinfo=timezone.utc),
                        text,
                        None,
                    )
                )
                mid += 1
        for extra in range(5):
            big_msgs.append(
                Message(
                    mid,
                    10,
                    datetime(2026, 1, 20, 22, extra, tzinfo=timezone.utc),
                    "喝茶",
                    None,
                )
            )
            mid += 1
        big_edges, big_missing = reply_edges(big_msgs)
        big_facts = metrics(big_msgs, big_edges, big_missing, cal, ["喝茶", "咖啡"])
        big_quizzes = starter_quiz_questions(big_facts, cal, "tea", {10: "Alice"})
        validate_quiz_questions(big_quizzes)
        self.assertGreaterEqual(len(big_quizzes), 4)
        self.assertNotIn("Alice", str(big_quizzes))

        # Small group (< 5 accounts) with replies and multi-day delay.
        small_msgs = [
            Message(1, 10, datetime(2026, 1, 2, 20, 0, tzinfo=timezone.utc), "早", None),
            Message(2, 11, datetime(2026, 1, 12, 20, 5, tzinfo=timezone.utc), "晚", 1),
            Message(3, 12, datetime(2026, 1, 15, 20, 10, tzinfo=timezone.utc), "来啦", 2),
            Message(4, 10, datetime(2026, 1, 15, 20, 12, tzinfo=timezone.utc), "嗯", 3),
            Message(5, 11, datetime(2026, 1, 15, 20, 14, tzinfo=timezone.utc), "好", 4),
            Message(6, 12, datetime(2026, 1, 16, 11, 0, tzinfo=timezone.utc), "再见", 5),
        ]
        small_edges, small_missing = reply_edges(small_msgs)
        small_facts = metrics(small_msgs, small_edges, small_missing, cal, [])
        small_quizzes = starter_quiz_questions(small_facts, cal, "coop", {10: "Bob"})
        validate_quiz_questions(small_quizzes)
        self.assertGreaterEqual(len(small_quizzes), 4)
        self.assertNotIn("Bob", str(small_quizzes))
        self.assertTrue(all(q["subject_user_id"] is None for q in small_quizzes))

    def test_publish_populates_quiz_questions_and_blocks_personal_quizzes(self):
        profile(self.args)
        index = read(self.args.review / "index.json")
        group_draft = read(self.args.review / "0001.json")
        self.assertIn("scene_core", group_draft["content"])
        self.assertIn("song_prompt", group_draft["content"])
        self.assertTrue(group_draft["quiz_questions"])
        personal_draft = read(self.args.review / "0002.json")
        self.assertIn("scene_core", personal_draft["content"])
        self.assertNotIn("song_prompt", personal_draft["content"])
        self.assertNotIn("quiz_questions", personal_draft)

        # Reject quizzes attached to a personal report.
        personal_draft["quiz_questions"] = [group_draft["quiz_questions"][0]]
        write(self.args.review / "0002.json", personal_draft)
        self.args.only = ["0002"]
        with self.assertRaises(ValueError):
            approvals(self.args)
        del personal_draft["quiz_questions"]
        write(self.args.review / "0002.json", personal_draft)

        self.args.only = None
        approvals(self.args)
        publish(self.args)
        db = sqlite3.connect(self.args.output / "demo1.sqlite")
        rows = db.execute(
            "SELECT chat_id,question_index FROM quiz_questions ORDER BY chat_id,question_index"
        ).fetchall()
        group_chats = {row["scope"][1] for row in index if row["scope"][0] == "group"}
        self.assertTrue(rows)
        self.assertTrue({chat for chat, _ in rows} <= group_chats)
        ug_json = db.execute(
            "SELECT content_json FROM reports WHERE scope_kind='user_group' LIMIT 1"
        ).fetchone()[0]
        self.assertIs(json.loads(ug_json)["group_public"], False)
        db.close()

    def test_group_public_validation_and_demo_flag(self):
        from recap import demo, validate

        base = {
            "title": "T",
            "intro": "I",
            "sections": [],
            "closing": "",
            "cutoff": "Dec 24",
            "image_prompt": "",
            "motifs": [],
            "art_sha256": None,
            "group_public": "yes",
        }
        with self.assertRaises(ValueError):
            validate(base)
        base["group_public"] = True
        validate(base)

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            demo(
                SimpleNamespace(
                    edition="demo_pub",
                    output=output,
                    group_id=-42,
                    user_id=7,
                    art=None,
                    generate_personal=False,
                    dm_opt_in=True,
                )
            )
            db = sqlite3.connect(output / "demo_pub.sqlite")
            rows = dict(
                (scope, json.loads(raw))
                for scope, raw in db.execute(
                    "SELECT scope_kind, content_json FROM reports"
                ).fetchall()
            )
            self.assertIs(rows["user_group"]["group_public"], True)
            self.assertNotIn("group_public", rows["group"])
            self.assertNotIn("group_public", rows["user_private"])
            db.close()
