# Loading data

## Two input formats

**A pandas DataFrame** with a `DatetimeIndex` and one column per signal:

```python
import pandas as pd

from timezoom import Lens

index = pd.date_range("2026-01-01 08:00", periods=4, freq="min")
lens = Lens(pd.DataFrame({"temperature": [20.5, 20.7, 21.0, 21.4]}, index=index))
```

A single pandas `Series` works too. Its name becomes the name of the signal.

**A mapping of `name: (times, values)`**, without pandas. Use it when signals have different sampling rates:

```python
lens = Lens(
    {
        "rpm": ([0, 1, 2, 3], [900, 1500, 2100, 1800]),
        "gear": ([0, 2], ["P", "D"]),
    }
)
```

Instead of `(times, values)`, each entry can be a pandas `Series`.

All data must fit in memory. Query your database first, then build a `Lens` from the result. If only the conversation
tells what to query, use a [`LazyLens`](loading-on-demand.md).

## Times

| Input | Interpretation |
|---|---|
| `datetime`, pandas or `datetime64` values | Used as they are |
| Strings | ISO-8601 |
| Numbers | Epoch **seconds**. Milliseconds are rejected with an error |

Times that carry a time zone are converted. Times without one are read as wall-clock time in `tz`, which is also
the zone used in answers:

```python
lens = Lens({"x": (["2026-07-01T08:00", "2026-07-01T08:01"], [1, 2])}, tz="Europe/Berlin")
print(lens.overview().splitlines()[0])
```

```text
2026-07-01 08:00:00 to 2026-07-01 08:01:00 (Europe/Berlin, 1m) | 2 samples
```

When clocks go back, one hour happens twice, and a time without a zone can mean two moments. Such times are rejected
with an error, as are times that the clocks skip in spring. Pass times in UTC or with a zone to avoid this. For an
unbroken recording in local time, pandas can tell the two hours apart from their order:

```python
local = pd.to_datetime(["2026-10-25 02:00", "2026-10-25 02:30", "2026-10-25 02:00", "2026-10-25 02:30"])
aware = local.tz_localize("Europe/Berlin", ambiguous="infer")
print(Lens(pd.DataFrame({"x": [1, 2, 3, 4]}, index=aware), tz="Europe/Berlin").zoom("start", "end"))
```

```text
2026-10-25 02:00:00+02:00 to 2026-10-25 02:30:00+01:00 (Europe/Berlin, 1h30m) | 4 samples, all shown exactly
@ = time of the next row; rows after it are 1800s apart
x
@2026-10-25 02:00+02:00
1
2
3
4
```

Samples may be in any order. Several samples with the same timestamp are all kept. A missing timestamp is an
error, because there is no safe place to put the sample.

## Values

| Input | Becomes |
|---|---|
| Numbers | A measurement |
| Booleans | A state signal with the states `off` and `on` |
| Strings | A state signal, one state per distinct string |
| `None`, `NaN`, `pandas.NA`, infinity, and the texts `""`, `"nan"` and `"null"` | Ignored and counted |

State signals show shares of time samples instead of means:

```python
minutes = pd.date_range("2026-01-01 08:00", periods=6, freq="min")
lens = Lens({"door": (minutes, [False, False, True, None, True, False])})
print(lens.overview().splitlines()[1])
```

```text
- door: n=5 every ~1m; states off 60%, on 40%; 2 changes; 1 missing values ignored
```

Numbers stored as text, common in CSV and JSON data, are rejected when there are more than 20 different ones. Convert
them to numbers first. With fewer different values they are kept as states, because they may be codes, so convert short
recordings yourself too.

A numeric code such as `0`, `1`, `2` for a mode is treated as a measurement. Convert it to strings if a mean makes
no sense for it.

### Rounding

Sensors often store 0.1 as `0.10000000149011612`, which costs tokens and means nothing. `precision` rounds all values to
that many decimals when they are loaded; `precision={"temperature": 1}` rounds single signals. Searches then use the
rounded values, so a condition never contradicts what the answer shows.

```python
import numpy as np

raw = np.array([0.1, 0.2, 0.3], dtype="float32")
print(Lens({"x": ([0, 1, 2], raw)}, precision=3).overview().splitlines()[1])
```

```text
- x: n=3 every ~1s; min 0.1 @00:00:00; max 0.3 @00:00:02; mean 0.2; first 0.1; last 0.3
```

## Signals recorded only when they change

Home automation, PLCs and many IoT devices store a value only when it changes. Name such signals in `hold`, or use
`hold=True` for all of them:

```python
changes = {"door": ([0, 3600, 3660], ["closed", "open", "closed"])}
lens = Lens(changes, hold=["door"], period=("1970-01-01T00:00", "1970-01-01T02:00"))
print(lens.find("door", "==", "open"))
print(lens.at("start+30m"))
```

```text
door == open | 1970-01-01 00:00:00 to 1970-01-01 02:00:00 (UTC, 2h)
1 interval(s), total 1m, 3 samples checked
start|end|duration
1970-01-01 01:00|01:01|1m
At 1970-01-01 00:30:00 (UTC)
Each value is the last sample at or before this moment; @ gives its time if it is earlier
signal|value
door|closed @00:00
```

Each value then lasts until the next one. Means, percentiles and shares are weighted by time, and silence is not a gap. A
missing value such as `None` ends the last one: from then on the value is unknown.

**Use this only if the source really works that way.** A held signal cannot show that a sensor died, because silence means
"unchanged".

## Steps instead of times

A DataFrame that pandas numbers 0, 1, 2, ... has steps instead of times, for example a training run. For other whole
numbers pass `axis="step"`. If a column seems to hold times, `Lens` asks for a `DatetimeIndex` instead of counting rows:

```python
steps = range(0, 5000, 100)
run = Lens({"loss": (steps, [1 / (1 + step / 500) for step in steps])}, axis="step", precision=3)
print(run.find("loss", "<", 0.1))
```

```text
loss < 0.1 | step 0 to 4900 (4900 steps)
1 interval(s), total 300 steps, 50 samples checked
start|end|duration|low
4600|4900|300 steps|0.093
```

Positions are written as `1200`, `start+500` or `end-1000`, and `min_duration` counts steps.

## Gaps

A silence of more than 10 times a signal's usual sampling distance is reported as a data gap. This includes a signal
that starts late or stops early: `no data after 08:59:59 (1h)`. `find` never claims
that a condition held during a gap.

A `Lens` only knows its data. If you queried a fixed period, pass it as `period=(start, end)`: then silence between the
edges of the period and the data is reported too, and `start` and `end` mean the edges of the period.

## Events: aggregate them first

Orders, payments, clicks and log lines are events, not measurements. TimeZoom would describe the average order
and report every quiet night as a gap, but not *how many* orders came in. Turn events into counts and sums first:

```python
orders = pd.DataFrame(
    {"total": [12.5, 30.0, 18.0, 22.5, 41.0]},
    index=pd.to_datetime(
        ["2026-01-01 12:10", "2026-01-01 19:45", "2026-01-02 18:30", "2026-01-04 19:05", "2026-01-04 20:15"]
    ),
)
daily = orders["total"].resample("D").agg(["count", "sum"])
daily.columns = ["orders", "revenue"]

print(Lens(daily, units={"revenue": "EUR"}).zoom("start", "end"))
```

```text
2026-01-01 00:00:00 to 2026-01-04 00:00:00 (UTC, 3d) | 8 samples, all shown exactly
@ = time of the next row; rows after it are 86400s apart
orders|revenue[EUR]
@2026-01-01 00:00
2|42.5
1|18
0|0
2|63.5
```

Days without orders correctly appear as `0`.

## What reaches the model

Raw data stays in your process; only the answers are sent. Those answers do contain real values, and signal names
and state labels appear as you provide them. Line breaks and `|` in them are replaced, so they cannot break the
layout, but the words remain. If they come from users, treat them like any other untrusted text in a prompt.
