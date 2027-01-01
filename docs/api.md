# API reference

```python
from timezoom import LazyLens, Lens, LensError, estimate_tokens
```

Everything else in the package is internal and may change, except `timezoom.langchain.langchain_tools`.

## `Lens(data, *, units=None, tz="UTC", budget=1500, count_tokens=estimate_tokens, ...)`

| Parameter | Meaning |
|---|---|
| `data` | A DataFrame or Series with a `DatetimeIndex`, or `{name: (times, values)}`. See [Loading data](loading-data.md) |
| `units` | `{signal name: unit}`, shown next to values |
| `tz` | Time zone name or `tzinfo` for times without a zone and for all answers |
| `budget` | Maximum tokens per answer, at least 200 |
| `count_tokens` | Function from text to number of tokens |
| `precision` | Round values to this many decimals; a number or `{signal name: decimals}` |
| `hold` | Names of signals that are [recorded only when they change](loading-data.md#signals-recorded-only-when-they-change), or `True` for all |
| `axis` | `"time"` or `"step"`. By default, pandas data numbered 0, 1, 2, ... has steps |
| `period` | `(start, end)` the data was queried for, so that silence at its edges is reported |
| `min_row_gain` | Leave out timeline rows that explain less than this share of the variation. See [How it works](how-it-works.md#stopping-early) |

## `LazyLens(load, *, params=None, signals=None, max_samples=1_000_000, now=..., ...)`

Loads its data when it is asked, see [Loading on demand](loading-on-demand.md). It also takes `units`, `tz`, `budget`,
`count_tokens`, `precision`, `hold` and `min_row_gain`.

| Parameter | Meaning |
|---|---|
| `load` | Function `(signals, start, end, **params)` that returns data for a `Lens` |
| `params` | `{name: description}` of further arguments that the model fills in |
| `signals` | The available names. Listed in the tools; other names are rejected |
| `max_samples` | More samples than this are an error |
| `now` | Function that returns the current time, for tests and replays |

Its methods are `zoom(start, end, signals=None)`, `find(signal, op, value, start, end, *, min_duration=0)`,
`at(time, start, end, signals=None)` and `compare(...)`, each with the `params` as keyword arguments, as well as `tools`
and `call`.

## Methods that return an answer

All of them return a string and accept `budget=` to override the limit for one call. `signals` is a list of names;
leave it out for all signals.

### `overview(signals=None)`

Statistics and a timeline of the whole recording. Never lists raw samples.

### `zoom(start, end, signals=None)`

The same for a window, or every raw sample if they fit. A window that reaches beyond the data is
shortened, and the answer says so.

### `find(signal, op, value, *, min_duration=0, start=None, end=None)`

Every interval in which the condition holds.

| Parameter | Meaning |
|---|---|
| `op` | `>`, `>=`, `<`, `<=`, `==` or `!=`; `=` works too. State signals support only `==` and `!=` |
| `value` | A number, or the name of a state |
| `min_duration` | Leave out shorter intervals, in **seconds** (or steps), 0 or more |
| `start`, `end` | Search only this window |

### `at(time, signals=None)`

The value of every signal at one moment. `time` is a time expression, or `"max speed"` or `"min speed"` for the moment
at which that signal reached its highest or lowest value. Values are never interpolated: each is the last sample at or
before the moment, and `no data` if the signal was silent.

### `compare(start, end, baseline_start, baseline_end, signals=None)`

How far each signal moved from a baseline window, largest shift first.

## Methods for tool calling

### `tools(provider="openai")`

Tool definitions for `"anthropic"`, `"openai"`, `"openai-responses"`, `"mistral"` or `"gemini"`.

### `call(name, arguments=None)`

Runs a tool call. `arguments` is a dictionary or a JSON string. Mistakes a model can correct come back as text that
starts with `Error:`.

| Tool | Method |
|---|---|
| `ts_overview` | `overview` |
| `ts_zoom` | `zoom` |
| `ts_find` | `find` |
| `ts_at` | `at` |
| `ts_compare` | `compare` |

A model cannot change the budget.

### `timezoom.langchain.langchain_tools(lens)`

The same five tools as LangChain tools. Needs the `langchain` extra.

## Time expressions

| Example | Meaning |
|---|---|
| `datetime(2026, 3, 2, 12, 30)` | A `datetime` object |
| `"2026-03-02T12:30:00"` | ISO-8601, with or without a zone |
| `"2026-03-02"` | The whole day: its beginning as a start, its last moment as an end |
| `"start"`, `"end"` | First and last sample of the recording |
| `"now"` | The same as `"end"`: the recording may be old, so the real time is not used |
| `"start+30m"`, `"end-1h30m"`, `"now-5min"` | Relative to them, in seconds, minutes, hours, days or weeks |
| `"12:30"`, `"12:30:05.250"` | Clock time, if it can only mean one moment in the recording. Otherwise the error lists the options |

Both ends of a window are included.

Names of signals and states may differ in upper and lower case, as long as only one name fits.

## Errors

| Error | When |
|---|---|
| `ValueError`, `TypeError` | The data or the options given to `Lens` are not usable |
| `LensError` | A request cannot be answered: unknown signal, unclear time, budget too small |

`LensError` is a `ValueError`. Its message is written so that a model can correct the call:

```python
lens = Lens({"speed": ([0, 1], [10, 12])})
try:
    lens.zoom("yesterday", "end")
except LensError as error:
    print(error)
```

```text
cannot parse time 'yesterday'. Use ISO-8601, 'start+30m' or 'end-2h'
```

## `estimate_tokens(text)`

The default token counter: a deliberately high estimate that needs no tokenizer.
