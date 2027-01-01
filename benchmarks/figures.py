"""Draw every picture in the README, in light and dark: ``python benchmarks/figures.py``.

Timelines are parsed back from the text a model receives, so a picture cannot show
more than the model sees.
"""

import re

import measurements
import numpy as np
import pandas as pd
from measurements import count_tokens, render, vehicle_day
from svg import DARK, LIGHT, OUT, Plot, Svg, legend

from timezoom import Lens
from timezoom.views.timeline import Timeline

DAY = "2026-03-02 "


def read_timeline(text, column, end):
    """Parse one column of a timeline: (row edges, mean, min, max)."""
    head, *rows = text[text.index("\nstart|") + 1 :].splitlines()
    k = head.split("|").index(column)
    day, times, cells = rows[0][:10], [], []
    for row in rows:
        parts = row.split("|")
        times.append(pd.Timestamp(parts[0] if " " in parts[0] else f"{day} {parts[0]}"))
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", parts[k])]
        cells.append(nums if len(nums) == 3 else [nums[0]] * 3)
    mean, low, high = np.array(cells).T
    return [*times, pd.Timestamp(end)], mean, low, high


def hours(*clock):
    return [DAY + c for c in clock]


# ------------------------------------------------------------------------ hero


HERO_CSS = """
.s1,.s2,.t1,.t2{opacity:0}
@media (prefers-reduced-motion:no-preference){
.s1,.s2,.s3,.t1,.t2,.t3,.e2,.e3,.b1,.b2{animation:16s infinite both}
.s1{animation-name:s1;transform-origin:%spx %spx}
.s2{animation-name:s2;transform-origin:%spx %spx}.s3{animation-name:s3}
.t1{animation-name:t1}.t2{animation-name:t2}.t3,.e3{animation-name:e3}.e2{animation-name:e2}
.b1{animation-name:b1}.b2{animation-name:b2}}
@keyframes s1{0%%{opacity:0}2%%,28%%{opacity:1;transform:scale(1)}
32%%,100%%{opacity:0;transform:scale(2.2,1)}}
@keyframes s2{0%%,30%%{opacity:0;transform:scale(.8,1)}34%%,60%%{opacity:1;transform:scale(1)}
64%%,100%%{opacity:0;transform:scale(2.2,1)}}
@keyframes s3{0%%,62%%{opacity:0}66%%,98%%{opacity:1}100%%{opacity:0}}
@keyframes t1{0%%,31%%{opacity:1}32%%,100%%{opacity:0}}
@keyframes t2{0%%,31%%{opacity:0}32%%,63%%{opacity:1}64%%,100%%{opacity:0}}
@keyframes e2{0%%,31%%{opacity:0}34%%,98%%{opacity:1}100%%{opacity:0}}
@keyframes e3{0%%,63%%{opacity:0}66%%,98%%{opacity:1}100%%{opacity:0}}
@keyframes b1{0%%,10%%{opacity:0}13%%,100%%{opacity:1}}
@keyframes b2{0%%,42%%{opacity:0}45%%,100%%{opacity:1}}
"""


def hero(c):
    df = vehicle_day.make()
    volt = df["pack_voltage"]
    lens = Lens(df, units=vehicle_day.UNITS)
    first = lens.overview()
    second = lens.zoom("12:30", "13:00", ["pack_voltage"])
    third = lens.zoom("12:43:10", "12:43:35", ["pack_voltage"])
    assert "min 303.7 @12:43:21" in first and "@12:43:20\n304.1\n" in third
    dip = "  ".join(x for x in second.splitlines() if x.startswith("12:43:2"))
    used = np.cumsum([count_tokens(t) for t in (first, second, third)])
    csv = measurements.whole_day_tokens()["CSV"]

    x, y, w, h = 560, 128, 590, 300
    ranges = [hours("08:00", "15:59:59"), hours("12:30", "13:00"), hours("12:43:10", "12:43:35")]
    box = [x, y, w, h]
    probe = [Plot(None, *box, *r, 290, 405) for r in ranges]
    middle = [probe[0].px(DAY + "12:45"), y + h / 2, probe[1].px(DAY + "12:43:22"), y + h / 2]
    s = Svg(
        c, 1200, 560,
        "Three zoom steps find a 4-second voltage drop in an 8-hour recording.",
        HERO_CSS % tuple(round(v) for v in middle),
    )  # fmt: skip
    s.rect(1, 1, 1198, 558, "bg", "line", 16)

    # Left: the calls.
    s.text(36, 52, "Was the battery stable today?", 21, weight=600)
    s.text(36, 78, "8 hours, 6 signals, one sample per second", 14, "soft")
    calls = [
        ("", "ts_overview()", "pack_voltage: min 303.7 @12:43:21", used[0]),
        ("e2", 'ts_zoom("12:30", "13:00", ["pack_voltage"])', dip, used[1] - used[0]),
        (
            "e3",
            'ts_zoom("12:43:10", "12:43:35", ["pack_voltage"])',
            "@12:43:20  304.1  303.7  303.8  304.6",
            used[2] - used[1],
        ),
    ]
    for i, (cls, call, answer, cost) in enumerate(calls):
        top = 108 + i * 112
        s.add(f'<g class="{cls}">' if cls else "<g>")
        s.rect(36, top, 440, 96, "panel", "line", 10)
        s.text(54, top + 32, call, 13.5, weight=600, mono=True)
        s.text(54, top + 58, answer, 13.5, "soft", mono=True)
        s.text(54, top + 81, f"{cost:,} tokens", 13, "soft")
        s.add("</g>")

    # Right: the same three answers, drawn.
    titles = ["The whole day", "30 minutes", "25 seconds, every raw sample"]
    ticks = [
        hours("08:00", "10:00", "12:00", "14:00"),
        hours("12:30", "12:40", "12:50", "13:00"),
        hours("12:43:10", "12:43:20", "12:43:30"),
    ]
    for i in range(3):
        s.add(f'<g class="t{i + 1}">')
        s.text(x, 52, titles[i], 21, weight=600)
        s.text(x, 78, "Battery pack voltage", 14, "soft")
        s.add("</g>")
    s.add(f'<clipPath id="k"><rect x="{x - 60}" y="{y - 12}" width="{w + 90}" height="{h + 45}"/></clipPath>')
    s.add('<g clip-path="url(#k)">')
    for i, text in enumerate([first, second, third]):
        s.add(f'<g class="s{i + 1}">')
        p = Plot(s, *box, *ranges[i], 290, 405)
        p.axes([300, 350, 400], ticks[i], "%H:%M:%S" if i == 2 else "%H:%M", " V")
        part = volt[ranges[i][0] : ranges[i][1]]
        if i < 2:
            p.raw(part)
            edges, mean, low, high = read_timeline(text, "pack_voltage", ranges[i][1])
            p.band(edges, low, high)
            p.steps(edges, mean)
            a, b = ranges[i + 1]
            s.add(f'<g class="b{i + 1}">')
            s.brackets(p.px(a) - 3, y + 8, max(p.px(b) - p.px(a), 14) + 6, h - 16)
            s.add("</g>")
        else:
            dots = [(p.px(t), p.py(v)) for t, v in part.items()]
            s.path("M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in dots), "blue", width=2.5)
            for (a, b), v in zip(dots, part):
                s.add(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{c["hot" if v < 320 else "blue"]}"/>')
            s.text(p.px(DAY + "12:43:24") + 10, p.py(304) + 5, "4 seconds near 304 V", 15, weight=600)
        s.add("</g>")
    s.add("</g>")

    # Bottom: the bill, drawn to scale.
    for i, n in enumerate(used):
        s.text(36, 496, f"{n:,} tokens so far", 17, weight=600, cls=f"t{i + 1}")
    s.text(1164, 496, f"{csv:,} tokens as CSV", 17, "soft", anchor="end")
    s.rect(36, 512, 1128, 12, "track", r=6)
    s.rect(36, 512, max(1128 * used[-1] / csv, 2.3), 12, "blue", r=1)
    s.save("hero")


# -------------------------------------------------------------------- diagrams


def flow(c):
    s = Svg(
        c,
        1200,
        400,
        "Raw data stays in your process. The model calls five tools and receives short text answers.",
    )
    df = vehicle_day.make()
    s.rect(1, 40, 770, 350, None, "line", 16)
    s.text(24, 26, "Your process", 15, "soft", 600)
    s.text(1000, 26, "Any LLM", 15, "soft", 600)
    for i, name in enumerate(["speed", "motor_temp", "pack_voltage", "current"]):
        top = 72 + i * 76
        s.rect(24, top, 210, 62, "panel", "line", 8)
        p = Plot(s, 36, top + 26, 186, 28, df.index[0], df.index[-1], df[name].min(), df[name].max())
        s.text(36, top + 18, name, 12.5, "soft", mono=True)
        p.raw(df[name])
    s.arrow(246, 215, 288, 215)
    s.rect(300, 72, 180, 290, "panel", "blue", 12, width=2)
    s.text(390, 150, "Lens", 26, weight=700, anchor="middle")
    for i, t in enumerate(["keeps every sample", "aligns all signals", "counts tokens", "reports gaps"]):
        s.text(390, 188 + i * 26, t, 14.5, "soft", anchor="middle")
    s.arrow(492, 215, 534, 215)
    tools = [
        ("ts_overview", "What happened?"),
        ("ts_zoom", "Show me closer"),
        ("ts_find", "When, and how long?"),
        ("ts_at", "What else, right then?"),
        ("ts_compare", "Is this normal?"),
    ]
    for i, (name, job) in enumerate(tools):
        top = 72 + i * 60
        s.rect(546, top, 205, 50, "panel", "line", 8)
        s.text(562, top + 21, name, 15, weight=600, mono=True)
        s.text(562, top + 40, job, 13, "soft")
    s.arrow(988, 175, 784, 175, "hot", 2.5)
    s.text(886, 160, "tool call", 15, anchor="middle", weight=600)
    s.arrow(784, 255, 988, 255, "blue", 2.5)
    s.text(886, 280, "short text answer", 15, anchor="middle", weight=600)
    s.text(886, 301, "always within the budget", 13, "soft", anchor="middle")
    s.rect(1000, 72, 199, 290, "panel", "line", 12)
    for i, t in enumerate(["Claude", "GPT", "Mistral", "Gemini", "MCP clients"]):
        s.text(1099, 122 + i * 48, t, 18, weight=600, anchor="middle")
    s.save("flow")


def anatomy(c):
    signals = ["speed", "motor_temp", "ignition"]
    lines = Lens(vehicle_day.make(), units=vehicle_day.UNITS).overview(signals).splitlines()
    gap = next(x for x in lines if x.startswith("All signals"))
    stat = next(x for x in lines if x.startswith("- motor_temp"))
    stat = stat[: stat.index("; mean")] + "; ..."
    head = next(x for x in lines if x.startswith("start|"))
    at = next(i for i, x in enumerate(lines) if x.startswith("10:3"))
    rows = [head, *lines[at - 2 : at + 5]]
    s = Svg(c, 1200, 500, "An overview, annotated: gaps, exact statistics, and a timeline with uneven rows.")
    s.rect(1, 1, 758, 498, "panel", "line", 14)
    table = 212
    ys = [table + i * 36 for i in range(len(rows))]
    s.rect(14, ys[3] - 24, 732, 36 * 3, "hot", r=8, opacity=0.13)
    s.text(28, 50, gap, 14.5, mono=True)
    s.text(28, 122, stat, 14.5, mono=True)
    for i, (line, y) in enumerate(zip(rows, ys)):
        s.text(28, y, line, 14.5, "ink" if i else "soft", mono=True)
    s.text(732, ys[4], "the motor overheats", 14.5, "soft", 600, "end")
    notes = [
        (50, "Missing data is stated", "The model knows what it cannot know."),
        (122, "Exact statistics", "From every sample, with the time of each extreme."),
        (ys[0], "One clock for all signals", "Read across a row to see what else moved."),
        (ys[4], "More rows where it matters", "Minutes during an event, an hour when it is calm."),
        (ys[6], "mean[min..max]", "A short peak cannot vanish inside an average."),
    ]
    for y, title, body in notes:
        s.line(764, y - 5, 806, y - 5, "hot", 2)
        s.add(f'<circle cx="759" cy="{y - 5}" r="5" fill="{c["hot"]}"/>')
        s.text(818, y, title, 16.5, weight=600, mono=title.startswith("mean"))
        s.text(818, y + 22, body, 14, "soft")
    s.save("anatomy")


def with_rows(timeline, rows):
    """The coarsest version of a timeline that has at least this many rows."""
    for count in range(len(timeline.cuts) + 1):
        cuts = timeline.cuts[:count]
        if len(timeline.grid.boundaries(cuts)) > rows:
            return Timeline(timeline.signals, timeline.grid, cuts)
    return timeline


def cuts(c):
    temp = vehicle_day.make()[["motor_temp"]]
    _, full = measurements.compare_timelines(temp, budget=1000)
    s = Svg(
        c,
        1200,
        560,
        "The same signal described with 1, 4, 10 and 24 rows. The steps follow it more closely each time.",
    )
    for i, rows in enumerate([1, 4, 10, 24]):
        timeline = with_rows(full, rows)
        edges, mean, _, _ = read_timeline(render(timeline), "motor_temp", temp.index[-1])
        x, y = 56 + (i % 2) * 600, 64 + (i // 2) * 280
        p = Plot(s, x, y, 530, 165, temp.index[0], temp.index[-1], 15, 115)
        s.text(x, y - 24, f"{len(mean)} row" + "s" * (len(mean) > 1), 18, weight=600)
        p.axes([25, 65, 105], hours("08:00", "10:00", "12:00", "14:00"), unit="°")
        p.raw(temp["motor_temp"])
        p.steps(edges, mean, 3)
    legend(s, 860, 40, [("raw", "Raw samples"), ("steps", "What the model sees")])
    s.save("cuts")


# ---------------------------------------------------------------------- charts


def buckets(c):
    df = dict(measurements.scenarios(1))["server load with bursts"]
    fixed, adaptive = measurements.compare_timelines(df, budget=300)
    s = Svg(
        c,
        1200,
        330,
        "Five load bursts, described twice with 300 tokens. Fixed buckets smear them, timezoom does not.",
    )
    for i, (name, timeline) in enumerate([("Fixed buckets", fixed), ("timezoom", adaptive)]):
        x = 46 + i * 602
        p = Plot(s, x, 84, 540, 200, df.index[0], df.index[-1], 0, 125)
        edges, mean, _, _ = read_timeline(render(timeline), "load", df.index[-1])
        s.text(x, 28, name, 18, weight=600)
        s.text(
            x,
            52,
            f"{measurements.timeline_tokens(timeline)} tokens, error {measurements.loss(timeline):.2f}",
            14.5,
            "soft",
        )
        p.axes([0, 50, 100], [df.index[0].normalize() + pd.Timedelta(hours=h) for h in range(0, 6)])
        p.raw(df["load"])
        p.steps(edges, mean, 3)
    legend(s, 860, 28, [("raw", "Raw samples"), ("steps", "What the model sees")])
    s.save("buckets")


def bars(c, name, label, groups):
    """Horizontal bars; the last row of each group is timezoom."""
    width = (1200 - 40 * (len(groups) - 1)) / len(groups)
    rows = max(len(v) for _, v in groups)
    s = Svg(c, 1200, 48 + rows * 46, label)
    for g, (title, values) in enumerate(groups):
        x0 = g * (width + 40)
        s.text(x0, 22, title, 16, weight=600)
        left = x0 + 170
        room = width - 170 - 100
        for i, (key_, n) in enumerate(values.items()):
            y, ours = 48 + i * 46, i == len(values) - 1
            s.text(left - 14, y + 17, key_, 15, anchor="end", weight=600 if ours else 400)
            length = max(room * n / max(values.values()), 2.5)
            r = min(4, length / 2)
            d = f"M{left} {y}h{length - r:.1f}q{r} 0 {r} {r}v{24 - 2 * r}q0 {r} -{r} {r}h-{length - r:.1f}z"
            s.path(d, None, "blue" if ours else "raw")
            s.text(left + length + 10, y + 17, f"{n:,}", 15, weight=600 if ours else 400)
    s.save(name)


def loss_chart(c, table):
    s = Svg(c, 1200, 290, "Information lost at equal token cost. timezoom is lower on all four data sets.")
    x0, w = 240, 900
    for v in (0, 0.2, 0.4, 0.6):
        x = x0 + w * v / 0.6
        s.line(x, 46, x, 246)
        s.text(x, 270, f"{v:g}", 14, "soft", anchor="middle")
    for i, (name, (a, b)) in enumerate(table.items()):
        y = 72 + i * 50
        s.text(x0 - 24, y + 5, name[0].upper() + name[1:], 16, anchor="end")
        xa, xb = (x0 + w * v / 0.6 for v in (a, b))
        s.line(xb, y, xa, y, "track", 6)
        for x, color, v, side in [(xa, "raw", a, 1), (xb, "blue", b, -1)]:
            s.add(
                f'<circle cx="{x:.1f}" cy="{y}" r="8" fill="{c[color]}" stroke="{c["bg"]}" stroke-width="2"/>'
            )
            weight = 600 if side < 0 else 400
            s.text(x + 16 * side, y + 5, f"{v:.2f}", 15, anchor="start" if side > 0 else "end", weight=weight)
    s.text(x0, 24, "Error (NRMSE), lower is better", 14.5, "soft")
    legend(s, 930, 24, [("bluedot", "timezoom"), ("dot", "Fixed buckets")], 14)
    s.save("loss")


def main():
    OUT.mkdir(exist_ok=True)
    one = measurements.raw_sample_tokens(["pack_voltage"])
    six = measurements.raw_sample_tokens(list(vehicle_day.make().columns))
    names = {
        "JSON records": "JSON",
        "TOON-style table": "TOON-style",
        "Clock on every row": "Clock on each row",
    }
    one, six = ({names.get(k, "timezoom"): v for k, v in t.items()} for t in (one, six))
    table = measurements.information_loss()
    for c in (LIGHT, DARK):
        hero(c)
        flow(c)
        anatomy(c)
        cuts(c)
        buckets(c)
        bars(
            c,
            "raw",
            "Tokens for 300 exact samples per signal",
            [("1 signal, tokens", one), ("6 signals, tokens", six)],
        )
        loss_chart(c, table)


if __name__ == "__main__":
    main()
