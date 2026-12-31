"""A chatbot about the synthetic vehicle day that can switch models mid-conversation.

    python examples/langchain_chatbot.py openai:MODEL anthropic:MODEL

Each question goes to the next model in the list. Needs ``langchain``, the
integration package of each provider (such as ``langchain-openai``) and its API key.
"""

import sys
from itertools import cycle

import vehicle_day
from langchain.agents import create_agent

from timezoom import Lens
from timezoom.langchain import langchain_tools

SYSTEM = "Answer from the time-series tools only. Cite values with units and times."


def ask(lens, model, messages):
    """Return the conversation including the answer. ``model`` is a name or a chat model."""
    agent = create_agent(model, tools=langchain_tools(lens), system_prompt=SYSTEM)
    return agent.invoke({"messages": messages})["messages"]


if __name__ == "__main__":
    lens = Lens(vehicle_day.make(), units=vehicle_day.UNITS)
    messages = []
    for model in cycle(sys.argv[1:]):
        question = input(f"[{model}] > ")
        messages = ask(lens, model, [*messages, {"role": "user", "content": question}])
        print(messages[-1].text)
