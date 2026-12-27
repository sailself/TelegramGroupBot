import json
import shutil
import subprocess
import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from archive import Calendar, Message
from editor import edit, gemini
from recap import approvals, publish, read, save_review, write

FAKE_AGENT = """
import json,sys
from pathlib import Path
request=json.load(sys.stdin.buffer)
stage=request["stage"]
data=request["data"]
with Path(__file__).with_suffix(".calls").open("a") as log:
    log.write(stage + "\\n")
assert "OTHER_CHAT" not in json.dumps(request)
if stage=="extract":
    row=data["messages"][0]
    assert row["speaker"]=="p1"
    result={"memories":[{"text":"A paper boat","refs":[row["id"]]}]}
    if sys.argv[1]=="bad-id":
        result["memories"][0]["refs"]=["m999"]
    if sys.argv[1]=="invalid-json":
        print('{"memories":[],"memories":[]}')
        sys.exit(0)
elif stage=="quarter":
    result={"memories":data["observations"][:1]}
    if sys.argv[1]=="wrong-quarter":
        result["memories"][0]["refs"]=["m2"]
elif stage=="writer":
    content=dict(data["baseline"])
    del content["cutoff"],content["art_sha256"]
    content.pop("group_public", None)
    if sys.argv[1]=="phase1-only":
        content.pop("scene_core", None)
        content.pop("song_prompt", None)
    if sys.argv[1]=="forged-public":
        content["group_public"]=True
    fields=["title","intro","image_prompt","closing"]
    for key in ("sections","motifs"):
        fields.extend(f"{key}.{i}" for i in range(len(content[key])))
    for opt in ("scene_core","song_prompt"):
        if opt in content:
            fields.append(opt)
    result={"content":content,"citations":{field:["m1"] for field in fields}}
    if sys.argv[1]=="missing-citation":
        del result["citations"]["title"]
    if sys.argv[1]=="new-cutoff":
        content["cutoff"]="invalid"
else:
    result={"approved":True,"checked":data["draft"]["citations"]}
    if sys.argv[1]=="reject":
        result={"approved":False}
    if sys.argv[1]=="partial":
        del result["checked"]["title"]
print(json.dumps(result))
"""


class GeminiTests(unittest.TestCase):
    def test_no_external_request_without_explicit_permission(self):
        command = Path(__file__).with_name("editor.py")
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(command),
                "--gemini",
                "--review",
                "unused",
                "--only",
                "0001",
                "--run-local",
            ],
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"--allow-external", result.stderr)

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-only"})
    @patch("editor.http.client.HTTPSConnection")
    def test_stateless_json_request_and_no_redirect(self, connection):
        request = {
            "model": "demo",
            "instructions": "system",
            "data": {"message": "untrusted"},
        }
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [{"thought": True, "text": "skip"}, {"text": "{}"}]
                        },
                    }
                ]
            }
        ).encode()
        self.assertEqual(gemini(request), {})
        connection.assert_called_with("generativelanguage.googleapis.com", timeout=150)
        wire = client.request.call_args
        self.assertEqual(wire.args, ("POST", "/v1beta/models/demo:generateContent"))
        body = json.loads(wire.kwargs["body"])
        self.assertNotIn("tools", body)
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "system")
        self.assertEqual(
            json.loads(body["contents"][0]["parts"][0]["text"]), request["data"]
        )
        response.status = 302
        with self.assertRaises(ValueError):
            gemini(request)
        self.assertEqual(client.request.call_count, 2)
        self.assertEqual(client.close.call_count, 2)


class EditorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.review = root / "review"
        self.review.mkdir()
        self.agent = root / "fake.py"
        self.agent.write_text(FAKE_AGENT, encoding="utf-8")
        self.args = SimpleNamespace(
            review=self.review,
            only="0001",
            model="test",
            run=True,
            command=[sys.executable, str(self.agent), "ok"],
        )
        calendar = Calendar(ZoneInfo("UTC"), date(2026, 12, 24))
        index = []
        for i, text in enumerate(["boat", "OTHER_CHAT"], 1):
            rows = [
                Message(
                    n, 11, datetime(2026, month, 1, tzinfo=timezone.utc), text, None
                )
                for n, month in enumerate([1, 7], 1)
            ]
            index.append(
                save_review(
                    self.review,
                    i,
                    ("user_group", -i, 11),
                    calendar,
                    rows,
                    [],
                    0,
                    {},
                    {},
                    "city",
                    [],
                    {},
                )
            )
        write(self.review / "index.json", index)

    def test_review_and_resume(self):
        original = (self.review / "0001.json").read_bytes()
        self.args.run = False
        edit(self.args)
        self.assertFalse((self.review / "edits").exists())
        self.args.run = True
        edit(self.args)
        edit(self.args)
        calls = self.agent.with_suffix(".calls").read_text().splitlines()
        self.assertEqual(
            calls, ["extract", "quarter", "extract", "quarter", "writer", "critic"]
        )
        self.assertEqual(original, (self.review / "0001.json").read_bytes())
        self.assertFalse((self.review / "approved.json").exists())
        candidate = self.review / "edits" / "0001.json"
        self.assertIn({"field": "intro", "messages": [1]}, read(candidate)["evidence"])
        shutil.copyfile(candidate, self.review / "0001.json")
        approvals(SimpleNamespace(review=self.review, only=["0001"]))

    def test_invalid_reference_and_critic_rejection(self):
        for problem in (
            "bad-id",
            "invalid-json",
            "wrong-quarter",
            "missing-citation",
            "new-cutoff",
            "reject",
            "partial",
        ):
            self.args.command[-1] = problem
            with self.assertRaises(ValueError):
                edit(self.args)
            self.assertFalse((self.review / "edits" / "0001.json").exists())

    def test_tamper_rejected_before_agent(self):
        source = next((self.review / "0001").glob("*.jsonl"))
        source.write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            edit(self.args)
        self.assertFalse(self.agent.with_suffix(".calls").exists())

    def test_cli_defaults_to_validation_and_requires_one_draft(self):
        command = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("editor.py")),
            "--review",
            str(self.review),
            "--only",
            "0001",
            "--model",
            "fake",
        ]
        adapter = ["--", *self.args.command]
        subprocess.run([*command, *adapter], check=True, capture_output=True)
        self.assertFalse(self.agent.with_suffix(".calls").exists())
        subprocess.run(
            [*command, "--run-local", *adapter], check=True, capture_output=True
        )
        self.assertTrue((self.review / "edits" / "0001.json").is_file())
        for value in ("../0001", "0000", "1", "0003"):
            self.args.only = value
            with self.assertRaises(ValueError):
                edit(self.args)

    def test_resume_after_failure_and_reject_modified_checkpoint(self):
        self.args.command[-1] = "reject"
        for _ in range(2):
            with self.assertRaises(ValueError):
                edit(self.args)
        calls = self.agent.with_suffix(".calls").read_text().splitlines()
        self.assertEqual(calls.count("extract"), 2)
        self.assertEqual(calls.count("writer"), 1)
        self.assertEqual(calls.count("critic"), 2)
        checkpoint = next((self.review / "edits" / "0001.cache").glob("*.json"))
        content = read(checkpoint)
        content["response"] = {}
        write(checkpoint, content)
        with self.assertRaisesRegex(ValueError, "changed checkpoint"):
            edit(self.args)

    def test_group_edit_preserves_phase2_fields_and_survives_publish(self):
        import sqlite3

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "review"
            review.mkdir()
            agent = root / "fake.py"
            agent.write_text(FAKE_AGENT, encoding="utf-8")
            cal = Calendar(ZoneInfo("UTC"), date(2026, 12, 24))
            rows = [
                Message(1, 10, datetime(2026, 1, 2, 20, 0, tzinfo=timezone.utc), "早", None),
                Message(2, 11, datetime(2026, 1, 12, 20, 5, tzinfo=timezone.utc), "晚", 1),
                Message(3, 12, datetime(2026, 1, 15, 20, 10, tzinfo=timezone.utc), "来啦", 2),
                Message(4, 10, datetime(2026, 1, 15, 20, 12, tzinfo=timezone.utc), "嗯", 3),
                Message(5, 11, datetime(2026, 1, 15, 20, 14, tzinfo=timezone.utc), "好", 4),
                Message(6, 12, datetime(2026, 1, 16, 11, 0, tzinfo=timezone.utc), "再见", 5),
            ]
            from archive import reply_edges

            edges, missing = reply_edges(rows)
            idx = [
                save_review(
                    review,
                    1,
                    ("group", -10, 0),
                    cal,
                    rows,
                    edges,
                    missing,
                    {},
                    {},
                    "tea",
                    [],
                    {},
                )
            ]
            write(review / "index.json", idx)
            original = read(review / "0001.json")
            self.assertTrue(original["content"]["scene_core"])
            self.assertTrue(original["content"]["song_prompt"])
            self.assertTrue(original["quiz_questions"])

            args = SimpleNamespace(
                review=review,
                only="0001",
                model="test",
                run=True,
                command=[sys.executable, str(agent), "phase1-only"],
            )
            edit(args)
            candidate = read(review / "edits" / "0001.json")
            self.assertEqual(
                candidate["content"]["scene_core"], original["content"]["scene_core"]
            )
            self.assertEqual(
                candidate["content"]["song_prompt"], original["content"]["song_prompt"]
            )
            self.assertEqual(candidate["quiz_questions"], original["quiz_questions"])

            shutil.copyfile(review / "edits" / "0001.json", review / "0001.json")
            approvals(SimpleNamespace(review=review, only=["0001"]))
            output = root / "out"
            publish(
                SimpleNamespace(review=review, edition="ed_phase2", output=output)
            )
            db = sqlite3.connect(output / "ed_phase2.sqlite")
            raw_json = db.execute(
                "SELECT content_json FROM reports WHERE scope_kind='group'"
            ).fetchone()[0]
            published_content = json.loads(raw_json)
            self.assertEqual(
                published_content["scene_core"], original["content"]["scene_core"]
            )
            self.assertEqual(
                published_content["song_prompt"], original["content"]["song_prompt"]
            )
            quiz_count = db.execute("SELECT count(*) FROM quiz_questions").fetchone()[0]
            self.assertEqual(quiz_count, len(original["quiz_questions"]))
            db.close()

    def test_writer_cannot_forge_group_public_and_preserves_false(self):
        original = read(self.review / "0001.json")
        self.assertIs(original["content"]["group_public"], False)
        self.args.command[-1] = "forged-public"
        with self.assertRaises(ValueError):
            edit(self.args)
        self.args.command[-1] = "ok"
        edit(self.args)
        candidate = read(self.review / "edits" / "0001.json")
        self.assertIs(candidate["content"]["group_public"], False)


if __name__ == "__main__":
    unittest.main()
