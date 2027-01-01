<!-- mcp-name: io.github.dorukarslan/timezoom -->

<h1 align="center">TimeZoom</h1>

<p align="center">
  <b>Zoomable, token-efficient time series for LLMs</b><br>
  Your model gets the whole picture first, then zooms in until it sees raw samples.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-257de0">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-257de0">
  <img alt="Only needs numpy" src="https://img.shields.io/badge/dependencies-numpy-257de0">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-d9570f">
  <a href="https://colab.research.google.com/github/dorukarslan/timezoom/blob/main/examples/demo.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-the-model-sees">What the model sees</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#use-it-in-your-app">In your app</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#when-not-to-use-it">When not to use it</a> ·
  <a href="docs/README.md">Documentation</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.svg">
  <img width="100%" alt="Animated walk-through. An overview of 8 hours reports a voltage minimum of 303.7 V at 12:43:21. Zooming to 30 minutes and then to 25 seconds shows four raw samples near 304 V. The three answers cost 3,038 tokens; the recording as CSV costs 976,517." src="docs/images/hero-light.svg">
</picture>

<p align="center"><i>Four seconds of trouble in an eight-hour recording, found in three calls. The calls are scripted;
the answers and token counts are real output for the <a href="examples/vehicle_day.py">synthetic example recording</a>.</i></p>

## Why TimeZoom

Telemetry, metrics, sensor logs, prices: agents meet time series everywhere, and the usual ways to hand them
over all hurt.

| If you send... | ...this happens |
|---|---|
| **CSV or JSON** | One day can exceed the context window, and you pay for it again on every turn |
| **Fixed buckets** | A quiet hour costs as much as an eventful one, and short events blur into the mean |
| **Only statistics** | The model knows *that* something happened, but not what else moved at that moment |
| **The last N rows** | The model answers confidently about data it never saw |

`timezoom` treats a recording like a map. The model starts zoomed out, sees where something happens, and spends
tokens only there.

**Does it help?** On 48 questions about synthetic recordings, `gpt-4o-mini` answered 46 correctly with TimeZoom and 23 with
CSV. The newer Claude Haiku 5.5 answered 48 and 38. TimeZoom needed a seventh and a third of the tokens. [How this was measured, and its limits](#do-models-answer-better)

<img width="100%" alt="A conversation about an 8-hour recording. Asked when the pack voltage was lowest, the model calls ts_overview and answers 303.7 V at 12:43:21. It then looks up the other signals at that moment with ts_at, and finds with ts_find that the voltage stayed below 320 V for 3 seconds." src="docs/images/demo.gif">

<p align="center"><i>A real conversation with <code>gpt-4o-mini</code> about the example recording. The long first tool result is shortened in the picture, and waiting times are not real.</i></p>

## Quick start

[Try it in your browser](https://colab.research.google.com/github/dorukarslan/timezoom/blob/main/examples/demo.ipynb), without an API key and also with your own CSV. Or install it:

```bash
pip install timezoom                # the library, needs only numpy
pip install "timezoom[langchain]"   # plus LangChain tools
pip install "timezoom[mcp]"         # plus the command line and the MCP server
```

```python
from timezoom import Lens

# df: a pandas DataFrame with a DatetimeIndex and one column per signal
lens = Lens(df, units={"speed": "km/h", "motor_temp": "°C", "pack_voltage": "V"})

print(lens.overview())  # the whole recording
print(lens.zoom("12:30", "13:00", ["pack_voltage"]))  # a closer look
print(lens.find("motor_temp", ">", 90))  # every matching interval
print(lens.compare("10:30", "10:37", "09:00", "09:20"))  # is this window unusual?
```

Every method returns plain text that fits the token budget (1,500 by default).

## What the model sees

Plain text, dense enough to be cheap and explicit enough to be read correctly. This is part of a real overview:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/anatomy-dark.svg">
  <img width="100%" alt="Annotated overview text. It states a 15-minute data gap, gives exact statistics with times, and shows a timeline whose rows become shorter while the motor overheats." src="docs/images/anatomy-light.svg">
</picture>

The other tools answer the questions that usually come next.

**`zoom()`: show me closer.** Small windows return every raw sample exactly.

```text
2026-03-02 12:43:10 to 2026-03-02 12:43:35 (UTC, 25s) | 26 samples, all shown exactly
@ = time of the next row; rows after it are 1s apart
pack_voltage[V]
...
@12:43:20
304.1
303.7
303.8
304.6
374.2
```

**`find()`: when, how often, how long?** Checked against every sample, so the model never scans tables.

```text
motor_temp > 90°C | 2026-03-02 08:00:00 to 2026-03-02 15:59:59 (UTC, 7h59m)
1 interval(s), total 4m38s, 27900 samples checked
start|end|duration|peak
2026-03-02 10:31:14|10:35:52|4m38s|109.4
Not recorded, so not checked: 1 data gap(s): 14:06:39-14:21:40 (15m1s)
```

**`at()`: what else was happening?** `"min pack_voltage"` finds the moment itself, so the model cannot pick a wrong one.

```text
At 2026-03-02 12:43:21 (UTC), min of pack_voltage: 303.7V
Each value is the last sample at or before this moment; @ gives its time if it is earlier
signal|value
speed [km/h]|49.5
current [A]|81.5
```

**`compare()`: is this normal?** Signals are ranked by how far they moved from a baseline.

```text
signal|baseline|window|shift
motor_temp [°C]|57.3 [56.4..58]|95.2 [73.6..109.2]|+62.0 sd
soc [%]|83.08 [81.7..84.4]|70.94 [70.3..71.6]|-14.2 sd
pack_voltage [V]|386.55 [385.1..387.8]|378.26 [377.4..379.2]|-9.8 sd
```

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/flow-dark.svg">
  <img width="100%" alt="Architecture. Signals are loaded into a Lens inside your process. It offers five tools: ts_overview, ts_zoom, ts_find, ts_at and ts_compare. Any LLM sends a tool call and receives a short text answer within the budget." src="docs/images/flow-light.svg">
</picture>

The full recording never leaves your process. The model only receives the answers to its calls.

### Rows go where the signal changes

`timezoom` starts with a single row for the whole window. It then keeps making the cut that explains the most
remaining variance, until the token budget is used up:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cuts-dark.svg">
  <img width="100%" alt="Motor temperature over 8 hours, described with 1, 4, 10 and 24 rows. With 24 rows the steps follow the signal closely, including a short temperature peak." src="docs/images/cuts-light.svg">
</picture>

A cut either separates two levels or isolates a short burst. Signals are normalized, so volts and percentages
count equally, and cuts are shared, so every row lines up across all signals.

That is the difference to resampling. Same data, same 300 tokens:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/buckets-dark.svg">
  <img width="100%" alt="Server load with short bursts, described twice in 295 tokens. Fixed buckets smear the bursts, error 0.82. timezoom follows them closely, error 0.10." src="docs/images/buckets-light.svg">
</picture>

### Nothing is written twice

Names, units and dates appear once. Raw samples drop the repeated clock as well: evenly spaced data states its
step once and restates the time every 10 rows, uneven data uses offsets such as `+1.2`, and after a gap the time
is written again.

300 exact samples per signal, in o200k_base tokens:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/raw-dark.svg">
  <img width="100%" alt="Tokens for 300 exact samples per signal. One signal: JSON 7,801, TOON-style 5,665, clock on each row 2,960, timezoom 1,436. Six signals: 19,501, 10,560, 8,156 and 6,633." src="docs/images/raw-light.svg">
</picture>

JSON and the TOON-style table carry full timestamps. With more signals the values dominate, so the gap narrows.

### Holes are reported

A summary that hides its own holes invites wrong conclusions. `timezoom` reports gaps, counts ignored missing
values, and says when signals or rows were left out to fit the budget.

## Use it in your app

TimeZoom never calls a model. It turns your data into text, and your app decides where that text goes. That
is why it works with any model and any framework, and why switching models changes nothing here.

### Put the text in a prompt

One line, no tool calls. Works anywhere you can send a string:

```python
prompt = f"Summarize this run for the athlete:\n{Lens(run).overview()}"
```

### Return it from your own functions

Your chatbot already has a function that loads data? Return the compact text instead of the raw rows:

```python
@tool  # LangChain's decorator here; any framework works the same way
def heart_rate(day: str) -> str:
    """The user's heart rate on one day."""
    return Lens(load_heart_rate(day), budget=800).overview()
```

### Let the model zoom, with LangChain

`langchain_tools` gives an agent the overview, zoom, find and compare tools for one `Lens`:

```python
from langchain.agents import create_agent
from timezoom.langchain import langchain_tools

agent = create_agent(model, tools=langchain_tools(lens))
```

`model` can be any LangChain chat model that supports tool calling.
[`examples/langchain_chatbot.py`](examples/langchain_chatbot.py) switches models in the middle of a conversation.

In an app with many users, build one `Lens` per user or request. A model can only reach the data in the `Lens`
it was given.

### Let the model zoom, with a provider's SDK

`lens.tools(provider)` returns ready-made tool definitions. `lens.call(name, arguments)` runs a call.

| Provider | `lens.tools(...)` |
|---|---|
| Claude | `"anthropic"` |
| OpenAI Chat Completions and compatible servers | `"openai"` |
| OpenAI Responses | `"openai-responses"` |
| Mistral | `"mistral"` |
| Gemini function declarations | `"gemini"` |

With Claude:

```python
import anthropic

client = anthropic.Anthropic()
messages = [{"role": "user", "content": "Did anything overheat today?"}]

while True:
    reply = client.messages.create(
        model="claude-opus-5-6", max_tokens=4096, tools=lens.tools("anthropic"), messages=messages
    )
    if reply.stop_reason != "tool_use":
        break
    messages.append({"role": "assistant", "content": reply.content})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": b.id, "content": lens.call(b.name, b.input)}
                for b in reply.content
                if b.type == "tool_use"
            ],
        }
    )
```

[`examples/agent.py`](examples/agent.py) has complete loops for the Anthropic and OpenAI SDKs, with a limit on
the number of turns.

When a model gets an argument wrong, it receives an explanation it can act on, not a stack trace:

```text
Error: unknown signal(s) temp. Available: speed, soc, motor_temp, pack_voltage, current, ignition
```

### Without code, over MCP

Point any MCP client at a CSV or Parquet file. For Claude Code:

```bash
claude mcp add my-data -- timezoom /path/to/data.csv --mcp
```

### From the command line

```bash
timezoom data.csv                          # print the overview
timezoom data.csv --zoom 12:30 13:00       # print a window
```

## Recipes

**Rows from a database**, one row per reading:

```python
rows = pd.read_sql("SELECT time, signal, value FROM telemetry WHERE ...", connection)
lens = Lens({name: (g["time"], g["value"]) for name, g in rows.groupby("signal")})
```

**Signals with different sampling rates.** Text and booleans become states:

```python
lens = Lens({"rpm": (rpm_times, rpm_values), "gear": (gear_times, ["P", "D", "D", "R"])})
```

**A periodic check**, the last hour against the same hour yesterday:

```python
report = lens.compare("end-1h", "end", "end-25h", "end-24h")
```

**An exact budget** for one model's tokenizer:

```python
encoding = tiktoken.get_encoding("o200k_base")
lens = Lens(df, budget=2000, count_tokens=lambda text: len(encoding.encode(text)))
```

## Benchmarks

### Do models answer better?

48 questions about synthetic recordings, each asked with every format and two small models:

| | CSV | Summary table | TimeZoom |
|---|---|---|---|
| **`gpt-4o-mini`: correct answers** | 23 of 48 (34-62%) | 23 of 48 (34-62%) | **46 of 48 (86-99%)** |
| 10-minute recordings | 14 of 24 | 12 of 24 | **22 of 24** |
| 8-hour recordings | 9 of 24 | 11 of 24 | **24 of 24** |
| Tokens per question | 18,272 | 5,144 | **2,664** |
| **Claude Haiku 5.5: correct answers** | 38 of 48 (66-88%) | 44 of 48 (80-97%) | **48 of 48 (93-100%)** |
| 10-minute recordings | **24 of 24** | 21 of 24 | **24 of 24** |
| 8-hour recordings | 14 of 24 | 23 of 24 | **24 of 24** |
| Tokens per question | 19,243 | 6,035 | 5,948 |

The newer model gets much more out of a good summary table: TimeZoom is only four answers ahead there, at the same number of
tokens, which can be chance. And if the whole recording fits into the prompt, CSV is just as accurate, but costs three times
the tokens.

- **Questions:** maximum, its time, the mean of a window, the number and the longest of events, the value at a time, a state
  at the maximum, and whether something ever happened. All have one answer, which pandas computes from the samples.
  Small deviations count as correct, such as 2% for a mean.
- **CSV:** complete for 10 minutes. 8 hours do not fit into 20,000 tokens, so the model gets evenly spaced rows and is told
  so. **Summary table:** statistics of the recording and of equally long parts, in up to 5,000 tokens.
- **Limits:** two small models, one run each, synthetic data. Percentages are 95% intervals. Tokens include every tool call.
  Models that run their own code on the data are not compared.
- A first run with `gpt-4o-mini` and other recordings (39 of 48) showed that the model made up dates. Version 0.1.5 fixes
  that, and the table shows runs with new recordings. [All answers](benchmarks/results) of all runs are in this repository.

### How much of the signal survives in a 1,000-token timeline?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/loss-dark.svg">
  <img width="100%" alt="Error at equal token cost, lower is better. Vehicle day: timezoom 0.18, fixed buckets 0.41. Server load: 0.13 and 0.57. Random walk: 0.10 and 0.16. Steady sine: 0.16 and 0.20." src="docs/images/loss-light.svg">
</picture>

The advantage is large when activity comes in bursts and small when a signal changes steadily.

- **What is measured:** the distance between the timeline's means and the raw samples, relative to each signal's
  standard deviation. Both use the same renderer and budget, averaged over 5 seeds. All data is synthetic.

```bash
pip install -e ".[dev]"
python benchmarks/run.py        # the numbers
python benchmarks/figures.py    # the pictures
python benchmarks/accuracy.py --report    # the saved answers; --help explains how to ask a model
```

## What you can rely on

- **Exact numbers.** Statistics, extremes, `find` and `compare` use every valid raw sample, never the reduced view.
- **No hidden spikes.** Extremes are listed per signal, and a timeline cell shows its range when it exceeds 5%
  of the signal's span in that view.
- **No bridged gaps.** `find` never claims a condition held while no data arrived.
- **A real budget.** Answers stay within `budget` as measured by `count_tokens`. The built-in estimate leans
  high for numeric tables.
- **No guessed times.** An ambiguous time such as `08:00` in a three-day recording is an error, not a guess.

## API

The essentials. The [documentation](docs/README.md) covers data formats, the answer format, integrations and errors.

| Method | Purpose |
|---|---|
| `Lens(data, units, tz, budget, count_tokens)` | Load a DataFrame, a Series or `{name: (times, values)}` |
| `LazyLens(load, params, signals)` | The same tools, but your function [loads the data on demand](docs/loading-on-demand.md) |
| `overview(signals)` | Statistics and timeline of the whole recording |
| `zoom(start, end, signals)` | The same for a window; raw samples once they fit |
| `find(signal, op, value, min_duration, start, end)` | Every interval where a condition holds |
| `at(time, signals)` | The value of every signal at one moment, also `"max speed"` |
| `compare(start, end, baseline_start, baseline_end, signals)` | Shifts against a baseline, largest first |
| `tools(provider)` | Tool definitions for a provider |
| `call(name, arguments)` | Run a tool call; errors come back as text |

`overview` to `compare` also accept `budget=` for a single call.

**Times** can be `datetime` objects, ISO-8601, a date for the whole day, `start+30m`, `end-1h30m`, or `HH:MM`
when it is unambiguous. `now` means the end of the data.
Timestamps without a time zone are read as wall-clock time in `tz` (default UTC). Numeric timestamps are epoch
seconds.

**Special data:** `hold` for signals [recorded only when they change](docs/loading-data.md#signals-recorded-only-when-they-change),
`axis="step"` for [training runs](docs/loading-data.md#steps-instead-of-times), `precision` against
[float noise](docs/loading-data.md#rounding).

## When not to use it

| If... | ...use this instead |
|---|---|
| You have a few dozen rows | Put them in the prompt. Tools only add calls |
| You always ask the same question | Compute the answer with pandas or SQL, without a model |
| You need arbitrary analysis, and may run code | Let the model write code in a sandbox. TimeZoom is for predictable cost without code execution |
| You want forecasts or automatic diagnoses | A forecasting library. TimeZoom only shows the data; the model does the reasoning |
| Your data are events such as orders or clicks | Resample them to counts and sums [first](docs/loading-data.md#events-aggregate-them-first), or query them with SQL |

Also good to know:

- The data of one answer must fit in memory. [`LazyLens`](docs/loading-on-demand.md) queries it when the model asks.
- `compare` reports shifts in baseline standard deviations. That ranks signals; it is not a significance test.

## Roadmap

- [x] Accuracy benchmark with two small models
- [ ] Accuracy benchmark with larger models and real recordings
- [ ] Direct sources for TimescaleDB, InfluxDB and Prometheus
- [ ] Search for moments that resemble a given window
- [ ] Check the numbers in a model's answer against the raw data

## Contributing

Issues and pull requests are welcome, especially recordings where the overview misses something important.

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

| Path | Contents |
|---|---|
| `lens.py` | Public API: resolves a request, then hands it to the modules below |
| `loading.py`, `series.py` | User data in, sorted and validated signals out |
| `segmentation.py` | Where to cut the timeline |
| `conditions.py` | Finding the intervals where a condition holds |
| `views/` | One module per kind of answer: raw, statistics, timeline, intervals, comparison |
| `budget.py` | Token limit, and the search for the most detail that fits |
| `timestamps.py`, `time_parsing.py`, `formatting.py` | Time conversion, time expressions, numbers and clocks |
| `tools.py` | Tool definitions per provider, and execution of calls |
| `axis.py` | Times or steps: reading and writing positions |
| `peers.py` | The odd one out among similar signals |
| `lazy.py` | Loading on demand |
| `langchain.py` | LangChain tools |
| `cli.py`, `mcp_server.py` | Command line and MCP server |

All paths are relative to `src/timezoom/`. To support another provider, add one function to `tools.py`.

**Releasing** (maintainers): update `__version__` in `src/timezoom/__init__.py`, both versions in `server.json` and
`CHANGELOG.md`, merge, then publish a GitHub release with the tag `vX.Y.Z`. The release workflow tests, builds and uploads
it to PyPI and lists it in the [MCP registry](https://registry.modelcontextprotocol.io).

## License

[MIT](LICENSE)
