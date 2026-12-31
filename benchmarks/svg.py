"""A small SVG toolkit with one visual language.

Gray is raw data, blue is what the model sees, orange is where to look.
"""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parents[1] / "docs" / "images"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,monospace"
LIGHT = {
    "bg": "#ffffff", "panel": "#f6f8fa", "line": "#d8dee4", "ink": "#1f2328", "soft": "#59636e",
    "raw": "#b3bac2", "blue": "#257de0", "hot": "#d9570f", "track": "#e4e8ec",
}  # fmt: skip
DARK = {
    "bg": "#0d1117", "panel": "#151b23", "line": "#30363d", "ink": "#f0f6fc", "soft": "#9198a1",
    "raw": "#59616b", "blue": "#4c9bf5", "hot": "#f0803c", "track": "#262c36",
}  # fmt: skip


class Svg:
    def __init__(self, theme, width, height, label, css=""):
        self.c, self.w, self.h = theme, width, height
        self.head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{escape(label, quote=True)}" font-family="{SANS}">'
            f"<style>.m{{font-family:{MONO};white-space:pre}}{css}</style>"
        )
        self.body = []

    def add(self, text):
        self.body.append(text)

    def text(self, x, y, s, size=16, color="ink", weight=400, anchor="start", mono=False, cls=""):
        names = " ".join(filter(None, ["m" if mono else "", cls]))
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.c[color]}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{f" class={chr(34)}{names}{chr(34)}" if names else ""}>{escape(s)}</text>'
        )

    def rect(self, x, y, w, h, fill="panel", stroke=None, r=10, opacity=1.0, width=1.0):
        line = f' stroke="{self.c[stroke]}" stroke-width="{width}"' if stroke else ""
        fill = self.c[fill] if fill else "none"
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" '
            f'fill-opacity="{opacity}"{line}/>'
        )

    def path(self, d, stroke=None, fill=None, width=2.0, opacity=1.0):
        paint = f'stroke="{self.c[stroke]}" stroke-width="{width}" stroke-linejoin="round" ' if stroke else ""
        color = self.c[fill] if fill else "none"
        self.add(f'<path d="{d}" fill="{color}" {paint}stroke-linecap="round" opacity="{opacity}"/>')

    def line(self, x1, y1, x2, y2, color="line", width=1.0):
        self.path(f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}", color, width=width)

    def arrow(self, x1, y1, x2, y2, color="soft", width=2.0):
        """A straight arrow with a small open head."""
        a = np.arctan2(y2 - y1, x2 - x1)
        tips = [(x2 - 9 * np.cos(a + s), y2 - 9 * np.sin(a + s)) for s in (0.5, -0.5)]
        self.line(x1, y1, x2, y2, color, width)
        self.path(
            f"M{tips[0][0]:.1f} {tips[0][1]:.1f}L{x2} {y2}L{tips[1][0]:.1f} {tips[1][1]:.1f}",
            color,
            None,
            width,
        )

    def brackets(self, x, y, w, h, size=12, width=2.5):
        """The viewfinder that marks the next zoom."""
        s = min(size, w / 2.6, h / 2.6)
        d = [
            f"M{x:.1f} {y + s:.1f}V{y:.1f}H{x + s:.1f}", f"M{x + w - s:.1f} {y:.1f}H{x + w:.1f}V{y + s:.1f}",
            f"M{x + w:.1f} {y + h - s:.1f}V{y + h:.1f}H{x + w - s:.1f}",
            f"M{x + s:.1f} {y + h:.1f}H{x:.1f}V{y + h - s:.1f}",
        ]  # fmt: skip
        self.path("".join(d), "hot", width=width)

    def save(self, name):
        mode = "light" if self.c is LIGHT else "dark"
        (OUT / f"{name}-{mode}.svg").write_text(self.head + "\n".join(self.body) + "</svg>\n")


class Plot:
    """Maps time and value onto a box."""

    def __init__(self, svg, x, y, w, h, start, end, low, high):
        self.s, self.x, self.y, self.w, self.h = svg, x, y, w, h
        self.t0, self.t1, self.low, self.high = pd.Timestamp(start), pd.Timestamp(end), low, high

    def px(self, t):
        return self.x + self.w * float(np.clip((pd.Timestamp(t) - self.t0) / (self.t1 - self.t0), 0, 1))

    def py(self, v):
        return self.y + self.h * (1 - (v - self.low) / (self.high - self.low))

    def axes(self, yticks, xticks, fmt="%H:%M", unit="", size=13):
        for v in yticks:
            self.s.line(self.x, self.py(v), self.x + self.w, self.py(v))
            self.s.text(self.x - 10, self.py(v) + 4.5, f"{v:g}{unit}", size, "soft", anchor="end")
        for t in xticks:
            self.s.text(
                self.px(t), self.y + self.h + 22, f"{pd.Timestamp(t):{fmt}}", size, "soft", anchor="middle"
            )

    def raw(self, series):
        """Minimum to maximum per pixel: what a line plot of every sample looks like."""
        bins = min(len(series), int(self.w))
        groups = series.groupby(np.linspace(0, bins, len(series), endpoint=False).astype(int))
        xs = [self.px(t) for t in groups.apply(lambda g: g.index[0])]
        top, bottom = [self.py(v) for v in groups.max()], [self.py(v) for v in groups.min()]
        edge = [f"{x:.1f} {y:.1f}" for x, y in zip(xs, top)]
        edge += [f"{x:.1f} {y:.1f}" for x, y in zip(xs[::-1], bottom[::-1])]
        self.s.path("M" + "L".join(edge) + "Z", "raw", "raw", 1.2)

    def band(self, edges, low, high):
        d = "".join(
            f"M{self.px(a):.1f} {self.py(h):.1f}H{self.px(b):.1f}V{self.py(lo):.1f}H{self.px(a):.1f}Z"
            for a, b, lo, h in zip(edges, edges[1:], low, high)
        )
        self.s.path(d, None, "blue", opacity=0.2)

    def steps(self, edges, mean, width=2.5):
        d = f"M{self.px(edges[0]):.1f} {self.py(mean[0]):.1f}"
        for b, after in zip(edges[1:], [*mean[1:], mean[-1]]):
            d += f"H{self.px(b):.1f}V{self.py(after):.1f}"
        self.s.path(d, "blue", width=width)


def legend(s, x, y, items, size=13):
    """Colored marks with neutral text."""
    for kind, label in items:
        if kind == "steps":
            s.line(x, y - 4.5, x + 18, y - 4.5, "blue", 2.5)
        elif kind == "dot":
            s.add(f'<circle cx="{x + 9}" cy="{y - 4.5}" r="5" fill="{s.c["raw"]}"/>')
        elif kind == "bluedot":
            s.add(f'<circle cx="{x + 9}" cy="{y - 4.5}" r="5" fill="{s.c["blue"]}"/>')
        else:
            s.rect(
                x,
                y - 11,
                18,
                12,
                "raw" if kind == "raw" else "blue",
                r=2,
                opacity=1 if kind == "raw" else 0.25,
            )
        s.text(x + 26, y, label, size, "soft")
        x += 26 + len(label) * size * 0.53 + 26
