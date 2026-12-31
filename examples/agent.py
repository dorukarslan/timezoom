"""Ask questions about the synthetic vehicle day.

    python examples/agent.py anthropic "Did anything overheat today?"
    python examples/agent.py openai "Was the pack voltage stable?"

Needs the provider's SDK and API key. OPENAI_BASE_URL also reaches Mistral,
vLLM, Ollama and other compatible servers. Set MODEL to choose the model.
"""

import os
import sys

import vehicle_day

from timezoom import Lens

SYSTEM = "Answer from the time-series tools only. Cite values with units and times."
MAX_TURNS = 12


def ask_anthropic(lens, question, client=None):
    import anthropic

    client = client or anthropic.Anthropic()
    messages = [{"role": "user", "content": question}]
    for _ in range(MAX_TURNS):
        reply = client.messages.create(
            model=os.environ.get("MODEL", "claude-opus-5-6"),
            max_tokens=4096,
            system=SYSTEM,
            tools=lens.tools("anthropic"),
            messages=messages,
        )
        if reply.stop_reason != "tool_use":
            return "".join(b.text for b in reply.content if b.type == "text")
        messages.append({"role": "assistant", "content": reply.content})
        results = [
            {"type": "tool_result", "tool_use_id": b.id, "content": lens.call(b.name, b.input)}
            for b in reply.content
            if b.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})
    return "Stopped: too many tool calls."


def ask_openai(lens, question, client=None):
    import openai

    client = client or openai.OpenAI()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for _ in range(MAX_TURNS):
        reply = client.chat.completions.create(
            model=os.environ["MODEL"], tools=lens.tools("openai"), messages=messages
        )
        message = reply.choices[0].message
        if not message.tool_calls:
            return message.content
        messages.append(message)
        for call in message.tool_calls:
            text = lens.call(call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
    return "Stopped: too many tool calls."


if __name__ == "__main__":
    provider, question = sys.argv[1], sys.argv[2]
    lens = Lens(vehicle_day.make(), units=vehicle_day.UNITS)
    print({"anthropic": ask_anthropic, "openai": ask_openai}[provider](lens, question))
