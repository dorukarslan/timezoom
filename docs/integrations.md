# Integrations

TimeZoom never calls a model and stores no keys. It turns data into text, and your app decides where the text
goes. Switching models or providers therefore changes nothing here.

| You want... | Use |
|---|---|
| a summary, a report, one answer | [text in a prompt](#text-in-a-prompt) |
| a chatbot function that returns compact data | [your own functions](#your-own-functions) |
| a chatbot that investigates by itself | [LangChain](#langchain) or [a provider's SDK](#provider-sdks) |
| no code at all | [MCP](#mcp) or the [command line](#command-line) |

## Text in a prompt

```python
from timezoom import Lens

heart_rate = {"heart_rate": ([0, 60, 120, 180], [72, 75, 131, 74])}
prompt = f"Is anything unusual here?\n\n{Lens(heart_rate).overview()}"
```

## Your own functions

If your chatbot already has functions that load data, return the compact text instead of raw rows. This works in
every framework, because the result is a string:

```python
def heart_rate_on(day: str) -> str:
    """The user's heart rate on one day."""
    samples = heart_rate  # your database query for this day
    return Lens(samples, units={"heart_rate": "bpm"}, budget=800).overview()
```

Choose a smaller `budget` for functions that are called often: their answers stay in the conversation and are paid
for again on every turn.

## LangChain

```python no-run
from langchain.agents import create_agent

from timezoom.langchain import langchain_tools

agent = create_agent(model, tools=langchain_tools(lens))
result = agent.invoke({"messages": [{"role": "user", "content": "Did anything overheat?"}]})
```

`model` is any LangChain chat model that supports tool calling. The conversation can continue with another model:
[`examples/langchain_chatbot.py`](../examples/langchain_chatbot.py) does that.

The tools can be combined with your own, and each is a normal LangChain tool:

```python
from timezoom.langchain import langchain_tools

tools = langchain_tools(Lens(heart_rate))
print([tool.name for tool in tools])
```

```text
['ts_overview', 'ts_zoom', 'ts_find', 'ts_at', 'ts_compare']
```

If you run the tool loop yourself, `model.bind_tools(lens.tools("openai"))` works as well. Do not pass these
dictionaries to `create_agent`: it accepts them, but cannot run them.

## Provider SDKs

`lens.tools(provider)` returns the tool definitions, and `lens.call(name, arguments)` runs a call:

| Provider | `lens.tools(...)` |
|---|---|
| Claude | `"anthropic"` |
| OpenAI Chat Completions and compatible servers | `"openai"` |
| OpenAI Responses | `"openai-responses"` |
| Mistral | `"mistral"` |
| Gemini function declarations | `"gemini"` |

`arguments` can be a dictionary or the JSON string that some SDKs provide. A wrong argument returns an explanation
for the model instead of raising:

```python
lens = Lens(heart_rate)
print(lens.call("ts_find", '{"signal": "pulse", "op": ">", "value": 100}'))
```

```text
Error: unknown signal(s) pulse. Available: heart_rate
```

[`examples/agent.py`](../examples/agent.py) has complete loops for the Anthropic and OpenAI SDKs.

## MCP

```bash
claude mcp add my-data -- timezoom /path/to/data.csv --mcp
```

For other clients, configure the command `timezoom` with the arguments `/path/to/data.csv` and `--mcp`. The server
uses standard input and output, and reads the file once at the start.

## Command line

```bash
timezoom data.csv                       # print the overview
timezoom data.csv --zoom 12:30 13:00    # print a window
timezoom data.csv --time timestamp --tz Europe/Berlin --budget 3000
```

CSV files need a header. The first column is the time unless `--time` names another one. Parquet files work too,
if `pyarrow` is installed.

## Apps with many users

- **One `Lens` per user or request.** A model can only reach the data in the `Lens` it was given, so load only what
  this user may see.
- **Reuse it within a conversation.** A `Lens` is never changed after it is created, so it can be cached and shared
  between threads.
- **New data needs a new `Lens`.** It does not follow the source it was built from.
- **Limit the turns** of an agent, as the examples do. The budget limits each answer, not the number of calls.
