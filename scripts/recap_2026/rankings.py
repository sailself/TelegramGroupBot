"""Compact yearbook tables derived only from eligible group records."""

from collections import Counter, defaultdict


def ranked(counts, limit=5):
    """Competition ranks. The table has at most limit rows, even on ties."""
    rank = 0
    last = None
    for i, (key, value) in enumerate(
        sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:limit], 1
    ):
        if value != last:
            rank = i
        last = value
        yield str(rank), key, value


def standings(result, facts, calendar, edges, names):
    messages = facts["messages"]
    total = len(messages)
    volume = Counter(m.user for m in messages)
    days = defaultdict(set)
    daily = defaultdict(set)
    night = Counter()
    for m in messages:
        days[m.user].add(m.day)
        daily[m.day.isoformat()].add(m.user)
        if 1 <= m.when.hour < 5:
            night[m.user] += 1

    # Never substitute database usernames or Telegram IDs for missing aliases.
    labels = {u: names.get(u, f"座位 {i:02}") for i, u in enumerate(volume, 1)}
    received = Counter()
    senders = defaultdict(set)
    directions = Counter()
    pair_days = defaultdict(set)
    for child, parent in edges:
        a, b = child.user, parent.user
        received[b] += 1
        senders[b].add(a)
        directions[a, b] += 1
        pair_days[min(a, b), max(a, b)].add(child.day)

    usage = facts.get("usage", {})
    tokens = {user: s["tokens"] for user, s in usage.items() if s.get("tokens", 0) > 0}
    active = len(facts["daily"])
    calendar_days = len(calendar.dates)
    high = max(facts["daily"].values())
    result["intro"] = (
        f"🎆 2026 群聊大赏 · {len(volume)} 位群友，{total:,} 条文字和配文，"
        f"{active}/{calendar_days} 天有人开口。\n"
        f"每天的中位数是 {facts['median']:g} 条，最高一天 {high:,} 条。"
        f"群友之间直接回复了 {len(edges):,} 次。"
    )
    sections = []

    def board(title, body, header, rows, expanded=False):
        if rows:
            sections.append(
                {
                    "title": title,
                    "body": body,
                    "table": [header, *rows],
                    "open": expanded,
                }
            )

    def winners(counts):
        top = max(counts.values())
        return [labels[u] for u in counts if counts[u] == top]

    def roster(who):
        return "、".join(who[:5]) + (f"等 {len(who)} 位" if len(who) > 5 else "")

    awards = []
    for title, scores, unit in [
        ("👑 年度话痨王", volume, "条发言"),
        ("🧲 人气磁铁", received, "次被回复"),
        ("🌏 凌晨档接力王", night, "条（01:00–04:59）"),
        ("🔥 赛博烧香王", tokens, "token（3 月 31 日起）"),
    ]:
        if scores:
            awards.append(
                f"{title} · {roster(winners(scores))} · {max(scores.values()):,} {unit}"
            )
    seats = facts["cohort"]["seats"]
    if seats:
        awards.append(
            f"🗓 全勤铁人 · {roster([labels[u] for u in seats])} · {calendar_days} 天"
        )
    if facts["delays"]:
        longest = facts["delays"][0]["calendar_days"]
        if longest:
            children = {d["child"] for d in facts["delays"]}
            authors = list(
                dict.fromkeys(labels[m.user] for m in messages if m.id in children)
            )
            awards.append(
                f"🛶 年度慢递 · {roster(authors)} · 跨了 {longest} 个日历日的回复"
            )
    sections.append({"title": "🏆 年度颁奖礼", "body": "\n".join(awards), "open": True})

    board(
        "💬 发言榜 · Top 10",
        f"前三位合计贡献了 {sum(n for _, n in volume.most_common(3)) / total:.1%} 的文字。",
        ["名次", "群友", "条数", "活跃天数"],
        [[r, labels[u], f"{n:,}", str(len(days[u]))] for r, u, n in ranked(volume, 10)],
    )
    board(
        "🧲 谁最能引来接话",
        "按收到的跨账号直接回复排序。人数按回复者去重。",
        ["名次", "群友", "收到回复", "回复者"],
        [
            [r, labels[u], f"{n:,}", str(len(senders[u]))]
            for r, u, n in ranked(received)
        ],
    )
    mutual = {
        (a, b): directions[a, b] + directions[b, a]
        for a, b in pair_days
        if directions[a, b] and directions[b, a]
    }
    board(
        "🤝 灵魂搭子 · 互回榜",
        f"{len(mutual):,} 对群友双向接过话。按直接回复总数排名，末列依次为左边回复右边、右边回复左边的次数。",
        ["名次", "搭子", "合计", "双向拆分"],
        [
            [
                r,
                f"{labels[a]} × {labels[b]}",
                f"{n:,}",
                f"{directions[a, b]} / {directions[b, a]}",
            ]
            for r, (a, b), n in ranked(mutual)
        ],
    )
    board(
        "🌏 跨时区接力榜",
        f"按{calendar.label}统计，01:00–04:59 共 {sum(night.values()):,} 条。"
        "大家看的是同一只钟，各自过的却可能是不同的时辰。",
        ["名次", "群友", "本时段发言", "占本人发言"],
        [[r, labels[u], f"{n:,}", f"{n / volume[u]:.1%}"] for r, u, n in ranked(night)],
    )
    board(
        "🌋 最热闹的五天",
        f"按{calendar.label}的自然日统计，同一天内每个账号只算一人。",
        ["名次", "日期", "条数", "人数"],
        [
            [r, d[5:], f"{n:,}", str(len(daily[d]))]
            for r, d, n in ranked(facts["daily"])
        ],
    )
    board(
        "🕰 最热闹的五个时段",
        "把每天的同一个小时叠在一起。",
        ["名次", "时段", "条数", "占比"],
        [
            [r, f"{hour:02}:00–{hour:02}:59", f"{n:,}", f"{n / total:.1%}"]
            for r, hour, n in ranked(facts["hours"])
        ],
    )
    board(
        "🔥 AI 用量榜 · 3 月 31 日起",
        "按已记录的 token 排名。一次调用可能产生多次请求，缺少用量的请求不计入 token。",
        ["名次", "群友", "调用", "Token"],
        [
            [r, labels[u], f"{usage[u]['invocations']:,}", f"{n:,}"]
            for r, u, n in ranked(tokens)
        ],
    )
    by_id = {m.id: m.user for m in messages}
    signatures = []
    for word, stats in facts["keywords"].items():
        speakers = Counter(by_id[mid] for mid in stats["refs"])
        if len(speakers) < 2 or stats["days"] < 5:
            continue
        winner, count = speakers.most_common(1)[0]
        all_hits = len(stats["refs"])
        if (
            count >= 8
            and count > speakers.most_common(2)[1][1]
            and count / all_hits >= 0.25
        ):
            signatures.append((count / all_hits, word, winner, count))
    board(
        "🗣 谁把这句话说成了招牌",
        "从本期选词里找出至少出现 5 天、由多位群友用过的词。榜上每人至少说过 8 次，并独占该词四分之一以上的消息。",
        ["群友", "招牌词", "本人条数", "占全群该词"],
        [
            [labels[u], word, str(n), f"{share:.1%}"]
            for share, word, u, n in sorted(signatures, reverse=True)[:8]
        ],
    )
    terms = {word: s["days"] for word, s in facts["keywords"].items() if s["days"]}
    board(
        "📅 话题出勤榜",
        "只比较本期选出的词。按出现天数排名，同一条消息里的重复字样只算一次。",
        ["名次", "词语", "天数", "条数"],
        [
            [r, word, str(n), f"{len(facts['keywords'][word]['refs']):,}"]
            for r, word, n in ranked(terms, 10)
        ],
    )
    sections.extend(
        s
        for s in result["sections"]
        if s["title"] in {"给机器的账本", "这本年鉴怎么数"}
    )
    result["sections"] = sections
