"""Chinese copy grounded in scoped facts. Raw sentences stay in the review files."""

from datetime import date, timedelta

from archive import require
from rankings import standings

SETTINGS = {
    "tavern": ("《散场之前，再坐一会儿》", "木质酒馆，窗外飘雪，吧台留着一盏暖灯"),
    "tea": ("《茶还热着》", "夜里的茶馆，临窗圆桌，白瓷茶壶，玻璃蒙着水汽"),
    "coop": ("《我们共同存档的这一年》", "俯瞰手绘合作冒险地图，四季地形和小小营地"),
    "city": ("《这座城，靠回声点灯》", "黄昏的河边小城，拱桥，石板路，暖色灯光"),
}
SONG_STYLES = {
    "tavern": (
        "Indie folk ballad, warm acoustic guitar, upright bass, soft brushed snare, "
        "accordion accent, 78 BPM, cozy winter tavern ambiance. "
        "Chinese lyrics with gentle storytelling vocals. "
        "Structure: [Intro][Verse][Chorus][Bridge][Outro]. "
        "Theme: {theme_hint}. Grounded in {active_days} active days and peak hour {peak_hour:02d}:00. "
        "Keep lyrics reflective, nostalgic, and communal; no usernames, IDs, or direct quotes."
    ),
    "tea": (
        "Lo-fi acoustic jazz-pop, mellow Rhodes electric piano, nylon-string guitar, "
        "soft cello, warm late-night tea house ambiance, 82 BPM. "
        "Chinese lyrics with intimate calm vocals. "
        "Structure: [Intro][Verse][Chorus][Bridge][Outro]. "
        "Theme: {theme_hint}. Grounded in {active_days} active days and peak hour {peak_hour:02d}:00. "
        "Keep lyrics serene, warm, and unhurried; no usernames, IDs, or direct quotes."
    ),
    "coop": (
        "Nostalgic chiptune-folk adventure anthem, wooden flute, pizzicato strings, "
        "warm 8-bit arpeggios, tambourine pulse, 108 BPM, uplifting campfire spirit. "
        "Chinese lyrics with cheerful ensemble vocals. "
        "Structure: [Intro][Verse][Chorus][Bridge][Outro]. "
        "Theme: {theme_hint}. Grounded in {active_days} active days and peak hour {peak_hour:02d}:00. "
        "Keep lyrics playful, hopeful, and cooperative; no usernames, IDs, or direct quotes."
    ),
    "city": (
        "Dreamy city-pop indie, electric piano, warm bassline, muted brass, "
        "gentle reverb guitar, 94 BPM, twilight riverside glow. "
        "Chinese lyrics with airy wistful vocals. "
        "Structure: [Intro][Verse][Chorus][Bridge][Outro]. "
        "Theme: {theme_hint}. Grounded in {active_days} active days and peak hour {peak_hour:02d}:00. "
        "Keep lyrics luminous, tender, and echoing; no usernames, IDs, or direct quotes."
    ),
}
SHARED = "一只折纸船"


def build_song_prompt(facts, calendar, theme):
    hours, _ = peak(facts["hours"])
    return SONG_STYLES[theme].format(
        theme_hint=SETTINGS[theme][0],
        active_days=len(facts["daily"]),
        peak_hour=hours[0],
        timezone=calendar.label,
    )


def _utf16_len(value):
    return len(value.encode("utf-16-le")) // 2


def _make_question(kind, question, correct, distractors, explanation, shift=0):
    correct = correct.strip()
    if not correct or _utf16_len(correct) > 100:
        return None
    seen = {correct.casefold()}
    picked = []
    for candidate in distractors:
        option = str(candidate).strip()
        if not option or _utf16_len(option) > 100:
            continue
        folded = option.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        picked.append(option)
        if len(picked) == 3:
            break
    if not picked:
        return None
    options = [correct, *picked]
    pos = shift % len(options)
    options = options[pos:] + options[:pos]
    if _utf16_len(question) > 300 or _utf16_len(explanation) > 200:
        return None
    return {
        "kind": kind,
        "question": question,
        "options": options,
        "correct_index": options.index(correct),
        "explanation": explanation,
        "subject_user_id": None,
    }


def starter_quiz_questions(facts, calendar, theme, names):
    """Build deterministic, verified Chinese starter trivia grounded in aggregate facts."""
    del names  # Keep starter group quizzes anonymous and free of unreviewed labels.
    questions = []
    big_group = facts["accounts"] >= 5
    dates_in_period = list(calendar.dates)
    date_set = set(dates_in_period)
    total_days = len(dates_in_period)
    active_days = len(facts["daily"])

    def add(item):
        if item is not None:
            questions.append(item)

    if facts["daily"]:
        top_dates, peak_count = peak(facts["daily"])
        if len(top_dates) == 1 and total_days >= 2:
            top_iso = top_dates[0]
            top_date = date.fromisoformat(top_iso)
            distractor_days = []
            for delta in (7, -7, 30, -30, 14, -14, 1, -1, 60, -60):
                cand = top_date + timedelta(days=delta)
                if (
                    cand in date_set
                    and cand.isoformat() != top_iso
                    and facts["daily"].get(cand.isoformat(), 0) < peak_count
                ):
                    distractor_days.append(day_label(cand.isoformat()))
            for cand in (
                dates_in_period[0],
                dates_in_period[-1],
                dates_in_period[total_days // 2],
                *dates_in_period,
            ):
                if cand.isoformat() != top_iso:
                    distractor_days.append(day_label(cand.isoformat()))
                if len(distractor_days) >= 12:
                    break
            prompt = (
                f"2026 年按{calendar.label}统计，本群最热闹的一天是哪一天？"
                if big_group
                else "这一年里，我们聊得最热烈的一天落在什么时候？"
            )
            add(
                _make_question(
                    "stats",
                    prompt,
                    day_label(top_iso),
                    distractor_days,
                    f"按{calendar.label}统计，{day_label(top_iso)}共有 {peak_count:,} 条文字和配文。",
                    shift=top_date.day,
                )
            )

    if facts["hours"]:
        top_hours, busiest = peak(facts["hours"])
        if len(top_hours) == 1:
            top_hour = top_hours[0]
            distractor_hours = [
                time_label((top_hour + offset) % 24)
                for offset in (6, 12, 18, 3, 9, 15, 1)
            ]
            prompt = (
                f"2026 年按{calendar.label}统计，本群在哪个时段最热闹？"
                if big_group
                else "把 2026 年的每一天叠在一起，这间小屋在哪个时段灯最亮？"
            )
            add(
                _make_question(
                    "stats",
                    prompt,
                    time_label(top_hour),
                    distractor_hours,
                    f"{time_label(top_hour)}累计 {busiest:,} 条消息，是全年最活跃的时段。",
                    shift=top_hour,
                )
            )

    words = facts.get("keywords") or {}
    if len(words) >= 2:
        high = max(v["days"] for v in words.values())
        winners = [k for k, v in words.items() if v["days"] == high]
        if high > 0 and len(winners) == 1:
            winner = winners[0]
            others = [
                k
                for k, _ in sorted(
                    ((k, v["days"]) for k, v in words.items() if k != winner),
                    key=lambda pair: (-pair[1], pair[0]),
                )
            ]
            add(
                _make_question(
                    "lore",
                    "在本期统计的话题词里，哪一个出现的活跃天数最多？",
                    winner,
                    others,
                    f"按每天每词只计一次统计，「{winner}」在 {high} 天里出现过。",
                    shift=high,
                )
            )

    if big_group:
        seat_count = len(facts["cohort"]["seats"])
        max_accounts = facts["accounts"]
        seat_distractors = [
            f"{seat_count + delta} 个"
            for delta in (1, 2, -1, 3, -2, 4, 5, -3)
            if 0 <= seat_count + delta <= max_accounts and delta != 0
        ]
        add(
            _make_question(
                "stats",
                f"在这 {total_days} 个统计日里，有多少个账号做到了天天全勤发言？",
                f"{seat_count} 个",
                seat_distractors,
                f"按{calendar.label}完整日历日计算，共有 {seat_count} 个账号每个覆盖日都发过言。",
                shift=seat_count + 1,
            )
        )
    else:
        replies = facts.get("replies", 0)
        if replies > 0:
            step = max(1, round(replies * 0.25))
            reply_distractors = [
                f"{replies + delta} 条"
                for delta in (-step, step, 2 * step, -2 * step, 3 * step, 4 * step, 5 * step)
                if replies + delta >= 0 and delta != 0
            ]
            add(
                _make_question(
                    "lore",
                    "这一年里，我们之间一共留下了多少条跨账号的直接回复？",
                    f"{replies} 条",
                    reply_distractors,
                    f"两端都在本年鉴范围内的跨账号直接回复共有 {replies:,} 条。",
                    shift=replies,
                )
            )
        delays = facts.get("delays") or []
        delay = delays[0]["calendar_days"] if delays else 0
        if delay >= 1:
            max_delay = max(delay, max(total_days - 1, 1))
            step = max(1, delay // 4)
            delay_distractors = [
                f"{delay + delta} 个日历日"
                for delta in (-step, step, 2 * step, -2 * step, 3 * step, 1, -1, 2, -2, 3, 4)
                if 0 <= delay + delta <= max_delay and delta != 0
            ]
            add(
                _make_question(
                    "lore",
                    "本群最慢的一只「折纸船」（跨账号直接回复），隔了多久才被接住？",
                    f"{delay} 个日历日",
                    delay_distractors,
                    f"最长的一次跨账号等待跨越了 {delay} 个日历日。",
                    shift=delay,
                )
            )
        pairs = facts.get("pairs") or []
        if facts["accounts"] >= 3 and pairs:
            possible_pairs = facts["accounts"] * (facts["accounts"] - 1) // 2
            pair_count = len(pairs)
            pair_distractors = [
                f"{n} 条"
                for n in range(0, possible_pairs + 1)
                if n != pair_count
            ]
            add(
                _make_question(
                    "lore",
                    "这张小地图上，一共连出了多少条跨账号的回复路线？",
                    f"{pair_count} 条",
                    pair_distractors,
                    f"在 {facts['accounts']} 个账号之间，共有 {pair_count} 对账号至少有过一次直接回复。",
                    shift=pair_count + 2,
                )
            )

    if total_days >= 1:
        raw_deltas = (
            -max(1, total_days // 10),
            -max(2, total_days // 5),
            -max(3, total_days // 3),
            max(1, total_days // 10),
            max(2, total_days // 5),
            -1,
            1,
            -2,
            2,
            -3,
            3,
            -5,
            5,
        )
        day_distractors = [
            f"{active_days + delta} 天"
            for delta in raw_deltas
            if 0 <= active_days + delta <= total_days and delta != 0
        ]
        prompt = (
            f"在 {total_days} 个统计日里，本群有多少天至少有一条合格发言？"
            if big_group
            else "2026 年的统计周期里，我们一共有多少天在这里留下了文字？"
        )
        add(
            _make_question(
                "stats",
                prompt,
                f"{active_days} 天",
                day_distractors,
                f"在覆盖的 {total_days} 天中，共有 {active_days} 天留下了符合规则的文字和配文。",
                shift=active_days + len(theme),
            )
        )

    return questions[:6]


def section(title, body, expanded=False):
    return {"title": title, "body": body, "open": expanded}


def peak(counts):
    high = max(counts.values())
    return sorted(k for k, v in counts.items() if v == high), high


def tied_labels(values, label, unit):
    listed = "、".join(map(label, values[:4]))
    if len(values) > 4:
        listed += f"等 {len(values)} 个{unit}并列"
    return listed


def day_label(day):
    return f"{int(day[5:7])}月{int(day[8:])}日"


def time_label(hour):
    return f"{hour:02d}:00–{hour:02d}:59"


def ledger_text(ledger):
    if not ledger["invocations"]:
        return "这段时间没有可用的调用记录，费用未知。"
    known = ledger["known_requests"]
    text = f"记录到 {ledger['invocations']:,} 次调用，{ledger['requests']:,} 次提供商请求。"
    if known:
        text += f"其中 {known:,} 次有用量，合计 {ledger['tokens']:,} 个 token。"
    else:
        text += "用量未知。"
    return text


def group(facts, calendar, theme, names):
    title, scene = SETTINGS[theme]
    dates, peak_count = peak(facts["daily"])
    hours, busiest = peak(facts["hours"])
    hours_text = tied_labels(hours, time_label, "时段")
    date_text = tied_labels(dates, day_label, "日期")
    seats = facts["cohort"]
    seat_count = len(seats["seats"])
    delays = facts["delays"]
    delay = delays[0]["calendar_days"] if delays else 0
    motifs = []
    sections = []
    if delay >= 1:
        intro = (
            f"窗边那只纸船，别急着把它收起来。有人把一句话放了进去，"
            f"隔了 {delay} 个日历日，才有人在另一头接住。"
        )
        motifs.append(
            {
                "object": SHARED,
                "meaning": f"船上载着一条跨过 {delay} 个日历日的直接回复。",
            }
        )
    else:
        intro = "有人在桌边折了只纸船。你们每接上一句话，它就往前漂一点。"
        motifs.append(
            {
                "object": SHARED,
                "meaning": f"这一年的 {facts['replies']:,} 条跨账号直接回复。",
            }
        )
    if theme == "tea":
        if hours == [23]:
            title = "《十一点，茶还热着》"
            intro = "十一点了。街上的店家开始收椅子，这间茶馆才刚忙起来。\n" + intro
        motifs.append(
            {
                "object": f"指向{hours[0]}点的挂钟",
                "meaning": f"最忙的时段是 {hours_text}。",
            }
        )
    elif theme == "coop":
        intro = "地图上有条河，沿着河走，能捡到一件大家一起留下的道具。\n" + intro
        motifs.append(
            {
                "object": "发光的存档石",
                "meaning": f"地图上有 {len(facts['daily'])} 天留下了足迹。",
            }
        )
    else:
        motifs.append(
            {"object": "挂在窗边的日历", "meaning": f"{date_text}，留言最多。"}
        )
    if theme == "tavern" and 2 <= seat_count <= 12:
        motifs.append(
            {
                "object": f"吧台前恰好{seat_count}把磨亮的木椅",
                "meaning": f"每个覆盖日都发过言的 {seat_count} 个账号，各有一把。",
            }
        )
    if theme == "tea" and seat_count == 3:
        motifs.append(
            {"object": "圆桌旁恰好三只不同的茶杯", "meaning": "三位天天来报到的常客。"}
        )
    if facts["keywords"]:
        words = facts["keywords"]
        high = max(v["days"] for v in words.values())
        if high:
            winners = "、".join(k for k, v in words.items() if v["days"] == high)
            sections.append(
                section(
                    "🏆 年度常客",
                    f"把每个词每天只算一次，{winners} 在 {high} 天里出现过。"
                    "这座奖杯，颁给桌上反复被提起的话题。",
                    True,
                )
            )
    if delays and delay >= 1 and facts["accounts"] > 4:
        ids = {d["child"] for d in delays}
        winners = {m.user for m in facts["messages"] if m.id in ids}
        named = (
            "、".join(names[user] for user in sorted(winners))
            if winners <= names.keys()
            else "纸船的收件人"
        )
        sections.append(
            section(
                "🏆 年度挖坟大师",
                f"奖杯交给{named}。最久的一次等待，跨过了 {delay} 个日历日。"
                f"按实际等待时间算，并列的回复有 {len(ids)} 条。",
                not sections,
            )
        )
    if not sections:
        sections.append(
            section(
                "🏆 最热闹的一天",
                f"{date_text}，每个获奖日都留下了 {peak_count:,} 条文字。"
                "奖杯放在大家都够得着的地方。",
                True,
            )
        )
    if facts["pairs"]:
        top = len(facts["pairs"][0]["refs"])
        tied = [p for p in facts["pairs"] if len(p["refs"]) == top]
        line = f"来回最多的一对，合计接了 {top:,} 句话。"
        if len(tied) > 1:
            line = f"有 {len(tied)} 对并列第一，每对都接了 {top:,} 句话。"
        if facts["accounts"] <= 4:
            line = f"这张小地图上，有 {len(facts['pairs'])} 条连过两端的路。"
        most = max(facts["responders"].values())
        sections.append(
            section(
                "桥上来往的人",
                f"{line}\n同一条消息下，最多有 {most} 个不同账号直接回复。"
                f"这段时间共 {facts['replies']:,} 条跨账号直接回复。",
            )
        )
    sections.append(
        section(
            "钟走到几点，屋里最热闹",
            f"{hours_text}，每个时段累计 {busiest:,} 条。"
            f"\n{date_text}，每天 {peak_count:,} 条。把安静的日子也算上，日中位数是 {facts['median']:g} 条。",
        )
    )
    if facts["ledger"]["invocations"]:
        sections.append(
            section(
                "给机器的账本",
                "从 3 月 31 日起的审计记录。\n" + ledger_text(facts["ledger"]),
            )
        )
    if facts["keywords"]:
        sections.append(
            section(
                "话题的足迹",
                "\n".join(
                    f"{k} · {v['days']} 天" for k, v in facts["keywords"].items()
                ),
            )
        )
    sections.append(
        section(
            "这本年鉴怎么数",
            f"按{calendar.label}的完整日历日统计。"
            f"{facts['accounts']} 个账号，{len(facts['daily'])} 个有发言的日子，"
            f"{facts['total']:,} 条文字和配文。排除指令、AI 请求、合成记录和已知机器人及转发账号。"
            f"回复的两端都要在这本年鉴里。有 {facts['missing']:,} 条找不到合格的上文。",
        )
    )
    closing = "明年见。门先留一条缝，等下一句话进来。"
    if theme == "tea" and seat_count == 3:
        closing = f"圆桌上摆了三只茶杯。这三位常客天天都来，彼此接了 {len(seats['replies']):,} 句话。"
        if seats["cycles"]:
            closing += (
                f"\n有 {len(seats['cycles'])} 天，光看当天的回复，就能画出一个圈。"
                "甲接了乙的话，乙接了丙的话，丙又接了甲的话。"
            )
        closing += "\n我把茶壶放在正中间。明年谁先来，谁就给旁边的人续一杯。"
    elif theme == "tavern" and 2 <= seat_count <= 12:
        closing = (
            f"吧台前有 {seat_count} 把椅子。这 {seat_count} 个账号在这 {len(calendar.dates)} 天里天天都来。"
            f"\n两两配对，每个月只要接过一句话，就点亮一盏灯。"
            f"{seats['possible']} 盏灯，亮了 {seats['lamps']} 盏。"
            "\n明年再来，老板大概已经把椅子摆好了。"
        )
    elif theme == "coop":
        closing = "已自动保存进度。明年的地图还空着，等你们一起去走。"
    sections.append(
        section(
            "片尾彩蛋",
            f"把日历翻到最后一页。{day_label(max(facts['daily']))}，"
            f"这一天的最后一条留言，落在 {facts['messages'][-1].when:%H:%M}。",
        )
    )
    return content(
        title,
        intro,
        sections,
        closing,
        scene,
        motifs,
        song_prompt=build_song_prompt(facts, calendar, theme),
    )


def personal(facts, calendar, private, theme):
    messages = facts["messages"]
    first, last = messages[0], messages[-1]
    days = len(facts["daily"])
    months = facts["months"]
    full = len(messages) >= 100 and days >= 10 and len(months) >= 3
    dates, high = peak(facts["daily"])
    hours, count = peak(facts["hours"])
    date_text = tied_labels(dates, day_label, "日期")
    hours_text = tied_labels(hours, time_label, "时段")
    title = (
        "《这一年，你向世界提出的问题》"
        if private
        else f"《你在{first.when.month}月推开了这扇门》"
    )
    scene = (
        "窗边的小小天文台，左侧是走过的月份，中间是翻开笔记的旅人，右侧是晨曦中的星图"
        if private
        else SETTINGS[theme][1] + "，左侧是旧时光，中央一人正跨过门槛，右侧通向晨光"
    )
    intro = f"把日历翻到{day_label(first.day.isoformat())}。在这份记录里，" + (
        "你那天写下了第一行字。" if private else "那天，你第一次在这里开口。"
    )
    if first.day != last.day:
        intro += f"后来，{day_label(last.day.isoformat())}，你又翻到了这一页。"
    motifs = [
        {
            "object": "一本摊开的日历",
            "meaning": f"你在 {days} 个不同的日子留下了文字。",
        },
        {
            "object": f"指向{hours[0]}点的小钟",
            "meaning": f"你写得最多的时段是 {hours_text}。",
        },
        {
            "object": "一支铅笔" if private else SHARED,
            "meaning": f"这一册里有 {len(messages):,} 条属于你的文字。",
        },
    ]
    sections = []
    if full:
        start, end = min(months), max(months)
        sections.append(
            section(
                f"{start}月的你，遇见{end}月的你",
                f"想象你在车站碰见了{start}月的自己。\n"
                f"「我这趟来，写了 {months[start]} 条。你呢？」\n"
                f"「{end}月这一程，我写了 {months[end]} 条。来，一起往回翻。」",
            )
        )
        early = [m for m in messages if m.when.month == start]
        late = [m for m in messages if m.when.month == end]
        a = sum("?" in m.text or "？" in m.text for m in early)
        b = sum("?" in m.text or "？" in m.text for m in late)
        sections.append(
            section(
                "那些悄悄发生的变化",
                f"看看你笔下的问号。{start}月有 {a} 条带问号的文字，"
                f"到了{end}月，有 {b} 条。两个月之间，你还写过 {len(messages) - len(early) - len(late)} 条。",
            )
        )
    if not private and facts["replies"]:
        sections.append(
            section(
                "你接住的话",
                f"这一年，你接过别人 {facts['replies']:,} 次话。"
                "每一次，都给原来的话题添了一行字。",
            )
        )
    sections.append(
        section(
            "如果用数字描述你",
            f"{date_text}，每个这样的日子你都写了 {high} 条。"
            f"\n{hours_text}，每个时段累计 {count} 条。",
        )
    )
    if private:
        coverage = facts["coverage"]
        lines = [
            f"第 {q} 季 · 找回 {v['audit'] + v['fallback']} 条，跳过 {v['skipped']} 条"
            for q, v in coverage.items()
        ]
        sections.append(
            section(
                "这封信的来处",
                "只取你在这段私聊里能确认归属的文字。记录可能有缺口。\n"
                + "\n".join(lines),
            )
        )
    closing = (
        "明年，给今天的自己留一个问题吧。等你想起它的时候，再来翻这封信。"
        if private
        else "明年再见。总有一句话，值得你再推一次门。"
    )
    return content(
        title,
        intro,
        sections,
        closing,
        scene,
        motifs,
        group_public=None if private else False,
    )


def content(
    title, intro, sections, closing, scene, motifs, song_prompt=None, group_public=None
):
    scene_core = (
        f"横幅插画，{scene}。画中清晰可辨的物件有"
        + "、".join(m["object"] for m in motifs)
        + "。"
    )
    prompt = scene_core + "温暖细腻，避免文字、商标和可识别的人脸。"
    result = {
        "title": title,
        "intro": intro,
        "sections": sections,
        "closing": closing,
        "image_prompt": prompt,
        "scene_core": scene_core,
        "motifs": motifs,
        "art_sha256": None,
    }
    if song_prompt is not None:
        result["song_prompt"] = song_prompt
    if group_public is not None:
        result["group_public"] = bool(group_public)
    return result


def story(facts, calendar, kind, theme, names, edges=()):
    require(theme in SETTINGS, "unknown theme")
    if kind == "group":
        result = group(facts, calendar, theme, names)
        if facts["accounts"] >= 5 and theme != "coop":
            standings(result, facts, calendar, edges, names)
    else:
        result = personal(facts, calendar, kind == "user_private", theme)
    result["cutoff"] = (
        f"2026 年 1 月 1 日至 {day_label(calendar.through.isoformat())} · {calendar.label}"
    )
    return result
