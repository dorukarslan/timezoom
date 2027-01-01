"""Synthetic recordings and questions about them, each with one answer that can be checked.

The true answers are computed from the samples with pandas, never with timezoom.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Domain:
    """What the four signals of a recording are called, and their usual level."""

    name: str
    bursty: tuple[str, str, float]  # name, unit, level; has a few events of very different length
    smooth: tuple[str, str, float]  # name, unit, level; changes slowly
    spiky: tuple[str, str, float]  # name, unit, level; may have one spike of 3 seconds
    state: tuple[str, tuple[str, ...]]


DOMAINS = (
    Domain(
        "vehicle",
        bursty=("motor_temp", "°C", 60),
        smooth=("speed", "km/h", 70),
        spiky=("current", "A", 110),
        state=("gear", ("D", "N", "R")),
    ),
    Domain(
        "server",
        bursty=("latency", "ms", 40),
        smooth=("cpu", "%", 50),
        spiky=("queue", "jobs", 200),
        state=("status", ("ok", "degraded")),
    ),
    Domain(
        "pump station",
        bursty=("pressure", "kPa", 255),
        smooth=("tank_level", "%", 60),
        spiky=("power", "W", 900),
        state=("valve", ("closed", "open")),
    ),
)
DURATIONS = {"10 minutes": 600, "8 hours": 8 * 3600}  # samples, one per second


@dataclass(frozen=True)
class Recording:
    name: str
    length: str
    data: pd.DataFrame
    units: dict[str, str]


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    recording: Recording
    text: str
    answer_format: str
    truth: str
    is_correct: Callable[[str], bool]


def make_recordings(seed: int = 0) -> Iterator[Recording]:
    for length, seconds in DURATIONS.items():
        for number, domain in enumerate(DOMAINS):
            rng = np.random.default_rng([seed, seconds, number])
            units = {name: unit for name, unit, _ in (domain.bursty, domain.smooth, domain.spiky)}
            yield Recording(domain.name, length, _make_data(domain, seconds, number, rng), units)


def _make_data(domain: Domain, seconds: int, number: int, rng: np.random.Generator) -> pd.DataFrame:
    bursty, smooth, spiky = domain.bursty, domain.smooth, domain.spiky
    time = np.arange(seconds)
    burst = bursty[2] * (1 + rng.normal(0, 0.01, seconds))
    for start, end in _place_events(seconds, int(rng.integers(3, 7)), rng):
        burst[start:end] += bursty[2] * rng.uniform(0.5, 0.8)
    burst[np.argmax(burst)] += bursty[2] * 0.05  # one clear maximum
    wave = np.sin(time / seconds * rng.uniform(6, 20) + rng.uniform(0, 6))
    spikes = spiky[2] * (1 + 0.1 * np.sin(time / seconds * 9) + rng.normal(0, 0.01, seconds))
    if number % 2 == 0:
        start = int(rng.integers(seconds // 10, seconds * 9 // 10))
        spikes[start : start + 3] = spiky[2] * 1.5
    name, labels = domain.state
    changes = np.sort(rng.choice(np.arange(1, seconds // 20), 7, replace=False)) * 20
    states = np.array(labels)[np.searchsorted(changes, time, "right") % len(labels)]
    return pd.DataFrame(
        {
            bursty[0]: burst.round(1),
            smooth[0]: (smooth[2] * (1 + 0.4 * wave + rng.normal(0, 0.002, seconds))).round(1),
            spiky[0]: spikes.round(1),
            name: states,
        },
        index=pd.date_range("2026-03-02 08:00", periods=seconds, freq="s", name="time"),
    )


def _place_events(seconds: int, count: int, rng: np.random.Generator) -> Iterator[tuple[int, int]]:
    """Events from 3 seconds to a third of their slot, which never touch each other."""
    slot = seconds // count
    for number in range(count):
        duration = int(np.exp(rng.uniform(np.log(3), np.log(slot // 3))))
        start = number * slot + int(rng.integers(5, slot - duration - 5))
        yield start, start + duration


# ---------------------------------------------------------------- questions


def make_questions(recording: Recording, seed: int = 0) -> list[Question]:
    data = recording.data
    bursty, smooth, spiky, state = data.columns
    rng = np.random.default_rng([seed, len(data), len(bursty)])
    values = data[bursty]
    threshold = round(float(values.median()) * 1.25)
    lengths = _runs(values > threshold)
    peak = values.idxmax()
    moment = data.index[int(rng.integers(len(data)))]
    first = int(rng.integers(0, len(data) * 9 // 10))
    window = data.index[first], data.index[first + len(data) // 20]
    limit = round(float(data[spiky].median()) * 1.35)
    smooth_range = float(data[smooth].max() - data[smooth].min())

    mean = float(values[window[0] : window[1]].mean())
    value = float(data[smooth][moment])
    peak_state = str(data[state][peak])
    happened = "yes" if data[spiky].max() > limit else "no"
    above = f"{bursty} above {threshold} {recording.units[bursty]}"
    period = f"{window[0]:%H:%M:%S} to {window[1]:%H:%M:%S}"
    labels = ", ".join(sorted(data[state].unique()))

    asked = [  # kind, question, format of the answer, true answer, check
        (
            "maximum",
            f"What is the highest value of {bursty}?",
            "a number",
            values.max(),
            _near(values.max(), 0.05),
        ),
        (
            "time of maximum",
            f"When does {bursty} reach its highest value?",
            "a time as HH:MM:SS",
            f"{peak:%H:%M:%S}",
            _near_time(peak, max(1, len(data) // 1000)),
        ),
        (
            "mean of a window",
            f"What is the mean of {bursty} from {period}?",
            "a number",
            round(mean, 2),
            _near(mean, abs(mean) * 0.02),
        ),
        (
            "number of events",
            f"How many separate times is {above}?",
            "a whole number",
            len(lengths),
            _near(len(lengths), 0),
        ),
        (
            "longest event",
            f"How long is the longest uninterrupted period with {above}?",
            "a number of seconds",
            max(lengths),
            _near(max(lengths), max(2, max(lengths) * 0.05)),
        ),
        (
            "value at a time",
            f"What is the value of {smooth} at {moment:%H:%M:%S}?",
            "a number",
            value,
            _near(value, smooth_range * 0.02),
        ),
        (
            "state at the maximum",
            f"What is the value of {state} when {bursty} is at its highest?",
            f"one of: {labels}",
            peak_state,
            _same(peak_state),
        ),
        (
            "did it happen",
            f"Is {spiky} ever above {limit} {recording.units[spiky]}?",
            "yes or no",
            happened,
            _same(happened),
        ),
    ]
    return [
        Question(
            f"{recording.length}/{recording.name}/{kind}", kind, recording, text, form, str(truth), is_correct
        )
        for kind, text, form, truth, is_correct in asked
    ]


def _runs(matches: pd.Series) -> list[int]:
    """The length of every uninterrupted run of matching samples, in samples of one second."""
    groups = (matches != matches.shift()).cumsum()
    return [len(run) for _, run in matches.groupby(groups) if run.iloc[0]]


# ------------------------------------------------------------------ grading


def read_answer(reply: str) -> str | None:
    """The text after the last ``ANSWER:``, without Markdown."""
    found = re.findall(r"ANSWER\s*:\s*(.+)", reply.replace("*", "").replace("`", ""), re.IGNORECASE)
    return found[-1].strip() if found else None


def _near(truth: float, tolerance: float) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        number = re.search(r"-?\d[\d,]*\.?\d*", answer)
        return number is not None and bool(abs(float(number[0].replace(",", "")) - truth) <= tolerance + 1e-9)

    return check


def _near_time(truth: pd.Timestamp, tolerance: int) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        clock = re.search(r"(\d{1,2}):(\d\d)(?::(\d\d))?", answer)
        if clock is None:
            return False
        hours, minutes, seconds = (int(part or 0) for part in clock.groups())
        expected = truth.hour * 3600 + truth.minute * 60 + truth.second
        return abs(hours * 3600 + minutes * 60 + seconds - expected) <= tolerance

    return check


def _same(truth: str) -> Callable[[str], bool]:
    return lambda answer: answer.strip(" .'\"").lower() == truth.lower()
