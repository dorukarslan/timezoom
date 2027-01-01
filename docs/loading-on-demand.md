# Loading on demand

A `Lens` needs its data up front. In a chatbot, only the conversation tells which vehicle, server or day a question is
about. `LazyLens` has the same tools, and calls your function with what the model asked for:

```python
from datetime import datetime, timezone

import pandas as pd

from timezoom import LazyLens, LensError

index = pd.date_range("2026-03-01", periods=3 * 24 * 60, freq="min", tz="UTC")
database = {"bus7": pd.DataFrame({"speed": range(len(index)), "door": False}, index=index)}


def load(signals, start, end, vehicle_id):
    if vehicle_id not in database:  # also the place to check permissions
        raise LensError(f"unknown vehicle '{vehicle_id}'")
    return database[vehicle_id].loc[start:end, signals]


lens = LazyLens(
    load,
    params={"vehicle_id": "Vehicle id such as bus7"},
    signals=["speed", "door"],
    now=lambda: datetime(2026, 3, 4, tzinfo=timezone.utc),  # only to keep this example reproducible
)
print(lens.find("speed", ">", 4300, "2026-03-03", "now", vehicle_id="bus7"))
```

```text
speed > 4300 | 2026-03-03 00:00:00 to 2026-03-04 00:00:00 (UTC, 1d)
1 interval(s), total 18m, 1440 samples checked
start|end|duration|peak
2026-03-03 23:41|23:59|18m|4319
```

`lens.tools(...)`, `lens.call(...)` and `langchain_tools(lens)` work as with a `Lens`, see
[Integrations](integrations.md). The tools are `ts_zoom`, `ts_find`, `ts_at` and `ts_compare`; each requires a period.

## Your function

`load(signals, start, end, **params)` returns anything that `Lens` accepts, see [Loading data](loading-data.md).

- `signals` is a list of names. It is `None` for all signals if you did not pass `signals=` to `LazyLens`.
- `start` and `end` are datetimes with a time zone. Both are included.
- For signals in `hold`, also return the last sample before `start`. Otherwise their value is unknown until the next
  change.
- It is called once per tool call, and twice for two separate windows of `compare`. Nothing is cached.
- It must be a normal function, not a coroutine.

Pass `signals=` if you can. The model then sees the names, and a misspelled name in `hold`, `units` or `precision` is an
error. Without it, such a mistake cannot be noticed.

## What the model may choose

Everything in `params` is filled in by the model, as text. Treat it like user input: **check in `load` whether this user
may see that vehicle.** What the model must not choose does not belong in `params`. Fix it in your own code:

```python
def load_for(user):
    def load_allowed(signals, start, end, vehicle_id):
        if vehicle_id not in user["vehicles"]:
            raise LensError(f"unknown vehicle '{vehicle_id}'")
        return load(signals, start, end, vehicle_id)

    return load_allowed


lens = LazyLens(
    load_for({"vehicles": ["bus7"]}), params={"vehicle_id": "Vehicle id"}, signals=["speed", "door"]
)
print(lens.call("ts_zoom", {"vehicle_id": "bus8", "start": "2026-03-01", "end": "2026-03-01"}))
```

```text
Error: unknown vehicle 'bus8'
```

## Times

The data is not known yet, so only ISO-8601, a date for the whole day, `now` and expressions such as `now-6h` can be used.
Here `now` is the real time. The future is cut off.

## Missing data and errors

Silence is measured against the period that was asked for: if the last sample is from 14:00 and the model asked until
16:00, the answer says `no data after 14:00`.

| What happens | What the model reads |
|---|---|
| Nothing was recorded | `No data was recorded: ...` |
| More than `max_samples` (1,000,000) samples | An error that asks for a shorter period. Limit your query to one more than that |
| `load` raises `LensError` | Your message |
| `load` raises anything else | Only that loading failed. The details go to the logger `timezoom` |
