# Changelog

## 0.1.6 (2027-01-01)

Added

- `server.json`, which lists the MCP server in the [MCP registry](https://registry.modelcontextprotocol.io)

Fixed

- Without pandas or the MCP package, the command line says how to install them
- The demo notebook showed an error when the upload was cancelled

## 0.1.5 (2027-01-01)

Fixed

- The tools of a `Lens` say which period the data covers. A small model that was asked about a time of day made up a date,
  and gave up when the tool answered that it was outside the data
- The errors for times outside the data ask the model to call the tool again

Added

- A benchmark of how well models answer questions with TimeZoom, CSV and a summary table: `benchmarks/accuracy.py`
- A notebook to try TimeZoom in the browser: `examples/demo.ipynb`

## 0.1.4 (2027-01-01)

Added

- `at` and the tool `ts_at`: the value of every signal at one moment. `"max speed"` and `"min speed"` find the moment of
  an extreme
- `LazyLens`: the same tools, but a function of yours loads the data when the model asks for it
- `Lens(hold=...)` for signals that are recorded only when they change
- `Lens(axis="step")` for numbered steps instead of times. Pandas data numbered 0, 1, 2, ... is recognised
- `Lens(precision=...)` rounds values, `Lens(period=...)` reports silence at the edges of a queried period
- `Lens(min_row_gain=...)` ends a timeline when further rows explain little. Off by default
- Overviews name signals that are unlike many similar ones, such as one host of 200
- Time expressions: `end-5min`, `end-1h30m`, `now-5m`. `now` is the end of the data
- A date without a time covers the whole day
- `=` works like `==`, and names of signals and states may differ in upper and lower case if only one fits
- `Lens` accepts a pandas `Series`, also as a value of a mapping

Changed

- A date as the end of a window means the end of that day. Before, it meant midnight at its beginning
- Answers no longer say `no data after the end` when the data ends within two sampling distances of the request, as a
  complete day does

## 0.1.3 (2026-12-31)

Fixed

- `find` says plainly when nothing was found, and gives the range of the recorded values. The words "condition unknown"
  in 0.1.2 led a small model to answer "yes"
- `find` lists when data is missing, on a line of its own, instead of only the total duration

## 0.1.2 (2026-12-31)

Fixed

- `find`, `compare` and raw `zoom` answers say when a signal has no data for part of the window. Before, only the
  statistics did
- A signal with a single sample reports the silence around it
- A time offset with hundreds of digits is an error text instead of an exception
- The texts `""`, `"nan"` and `"null"` are missing values instead of states

Changed

- The timeline note says that a row's time is not the time of its extreme
- The tool descriptions tell the model where to find extremes and data gaps

## 0.1.1 (2026-12-31)

Fixed

- `Lens.call` returns an error text for arguments of the wrong type instead of raising
- Thresholds that are not finite and negative durations are errors instead of "0 intervals"
- A signal that starts late or stops early is reported, also when a window begins or ends inside a gap
- Answers say when the requested window reached beyond the recording
- `zoom` counts missing values inside its window
- Times that happen twice or never when clocks change are errors, both in requests and in data without a time zone
- Answers show the UTC offset in the hour that happens twice
- Numbers stored as text are rejected instead of becoming hundreds of states
- Line breaks and `|` in names, units and labels can no longer break the layout
- The first row of a timeline no longer starts before the window

## 0.1.0 (2026-12-31)

First version.

- `Lens` with `overview`, `zoom`, `find` and `compare`, each within a token budget
- Tool definitions for Claude, OpenAI, Mistral and Gemini
- LangChain tools, an MCP server and a command line
