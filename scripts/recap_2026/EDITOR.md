# Optional editorial pass

Run from `scripts/recap_2026` after `recap.py profile`. Check the numbered entry in the local review directory's `index.json`. Each call selects one draft. A group, one person's portrait in that group and that person's opted-in DM are separate inputs. Run this step before attaching artwork or adding quotes.

## Validate and run

PowerShell example using a review directory outside the repository.

```powershell
$review = 'D:\private\review-2026'
python -B editor.py --review $review --only 0001
```

This checks the review, evidence hashes, scope, calendar and source counts without running a command. To use a trusted offline adapter, supply its executable and arguments after `--`.

```powershell
python -B editor.py --review $review --only 0001 --model local-v1 --run-local -- python -B D:\private\local_adapter.py
```

For an adapter that sends material to a provider, first confirm consent for that specific processing. An opt-in to a private recap alone does not authorize that transfer.

The built-in Gemini adapter requires an explicitly selected model and `GEMINI_API_KEY` in the process environment. It does not read the bot's credentials from disk. This example sends the selected report's evidence to Gemini and can incur substantial usage. Review a small synthetic fixture first.

```powershell
python -B editor.py --review $review --only 0001 --model $env:GEMINI_MODEL --allow-external --gemini
```

Alternatively, bring your own provider command.

```powershell
python -B editor.py --review $review --only 0001 --model provider-model-v1 --allow-external -- python -B D:\private\provider_adapter.py
```

The commands execute directly, without a shell. The editor does not provide a sandbox. Use a trusted adapter and restrict its network access for offline runs. Keep credentials out of argv. Message text and the baseline draft can contain names, links and other private details even though the editor replaces numeric message and author IDs with report-local labels.

## Adapter contract

The editor starts a fresh process per request. Read one UTF-8 JSON object from stdin until EOF. Write one UTF-8 JSON object to stdout and exit zero. On failure, exit nonzero. The editor discards stderr, sets a 180-second timeout, limits the request to 256 KiB and rejects responses over 128 KiB. Do not print progress, markdown fences or a provider response envelope.

The request contains `version`, `model`, `stage`, `instructions` and `data`. Use the instructions as the system prompt and serialize only `data` as user input. Disable tools, browsing, memory and cross-request conversation state. Use the model's JSON-object output mode. The model label identifies your adapter and model revision for checkpoint reuse.

For example, if your trusted provider wrapper already exposes a stateless `complete_json` function returning a JSON string, the adapter can be this small.

```python
import json
import sys
from my_provider import complete_json

request = json.load(sys.stdin.buffer)
response = complete_json(
    model=request["model"],
    system=request["instructions"],
    user=json.dumps(request["data"], ensure_ascii=False),
    tools=[],
    response_format="json_object",
)
sys.stdout.buffer.write(response.encode("utf-8"))
```

Implement `my_provider` with your own local or approved external client. The editor validates all outputs independently of the client's JSON mode.

| Stage | Input | Required output |
| --- | --- | --- |
| `extract` | Quarter and up to 100 messages from one 64 KiB evidence chunk | Up to four observations, each citing one to four messages in this chunk |
| `quarter` | Up to 32 observations from one quarter | Up to six observations citing only references in that window. Larger quarters are reduced in successive passes |
| `writer` | Quarterly observations, baseline draft and audience-specific voice | Story, art brief and motifs, with one to four citations per field or indexed item |
| `critic` | Candidate, baseline and cited source messages | Explicit approval with identical citations, or rejection |

Extraction and synthesis return the same shape. An empty `memories` list is valid for a sparse batch. An entire report without supported observations stops before writing.

```json
{"memories":[{"text":"一月有人折了纸船。","refs":["m1"]}]}
```

The writer uses the following structure. The editor supplies the cutoff and artwork checksum field. Add a citation key for each additional section and motif, starting at zero.

```json
{
  "content": {
    "title": "《纸船靠岸》",
    "intro": "一月，你折了只纸船。",
    "sections": [{"title": "窗边的船", "body": "把那只小船放回窗边吧。", "open": false}],
    "closing": "明年，让它再走一段。",
    "image_prompt": "水彩画，窗边的纸船，晨光，无文字。",
    "motifs": [{"object": "纸船", "meaning": "一月的折纸。"}]
  },
  "citations": {
    "title": ["m1"], "intro": ["m1"], "sections.0": ["m1"],
    "closing": ["m1"], "image_prompt": ["m1"], "motifs.0": ["m1"]
  }
}
```

The critic returns `{"approved":false}` when it finds a problem. Otherwise return `{"approved":true,"checked":{...}}` with the exact writer citation map under `checked`.

## Resume and review

Repeat the same command after an interruption. Each validated response is saved under `edits/0001.cache/` with a checksum. The checkpoint key includes the scoped source and draft signature, command, model, prompt and input. Change the model label when the adapter or model changes. Keep the entire review directory private.

The candidate appears at `edits/0001.json`. The editor preserves the original draft and approval files. To run another version, move the previous candidate aside first. The candidate's `evidence` maps each field to message IDs in the selected draft's JSONL files. A valid ID establishes a source link. Read the cited messages to verify the actual claim, attribution and permitted audience. Check every statistic against the baseline, confirm coverage notes, remove sensitive details and inspect the painting before approving.

After human review, copy the edited candidate into the corresponding numbered draft. Use the normal `recap.py approve` process with the complete intended selection. It replaces the existing approval list. Publication remains a separate action.

Run the offline synthetic tests with `python -B -m unittest test_editor`.
