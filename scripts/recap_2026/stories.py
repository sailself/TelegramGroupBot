"""Chinese copy grounded in scoped facts. Raw sentences stay in the review files."""

from archive import require
from rankings import standings

SETTINGS = {
    "tavern": ("《散场之前，再坐一会儿》", "木质酒馆，窗外飘雪，吧台留着一盏暖灯"),
    "tea": ("《茶还热着》", "夜里的茶馆，临窗圆桌，白瓷茶壶，玻璃蒙着水汽"),
    "coop": ("《我们共同存档的这一年》", "俯瞰手绘合作冒险地图，四季地形和小小营地"),
    "city": ("《这座城，靠回声点灯》", "黄昏的河边小城，拱桥，石板路，暖色灯光"),
}
SHARED = "一只折纸船"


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
    return content(title, intro, sections, closing, scene, motifs)


def content(title, intro, sections, closing, scene, motifs):
    prompt = f"横幅插画，{scene}。画中清晰可辨的物件有" + "、".join(
        m["object"] for m in motifs
    )
    prompt += "。温暖细腻，避免文字、商标和可识别的人脸。"
    return {
        "title": title,
        "intro": intro,
        "sections": sections,
        "closing": closing,
        "image_prompt": prompt,
        "motifs": motifs,
        "art_sha256": None,
    }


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
