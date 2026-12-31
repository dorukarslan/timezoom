# Changelog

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
