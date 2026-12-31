"""LangChain agents must be able to run the tools, whichever model they use."""

import langchain_chatbot
import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from timezoom.langchain import langchain_tools
from timezoom.tools import TOOLS


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted(name, arguments, answer):
    call = {"name": name, "args": arguments, "id": "1"}
    return ScriptedModel(messages=iter([AIMessage("", tool_calls=[call]), AIMessage(answer)]))


def test_definitions_are_passed_on_unchanged(day):
    tools = langchain_tools(day)
    assert [(tool.name, tool.description) for tool in tools] == [(t.name, t.description) for t in TOOLS]
    assert [tool.args_schema for tool in tools] == [t.schema for t in TOOLS]


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("ts_overview", {}),
        ("ts_find", {"signal": "motor_temp", "op": ">", "value": "90"}),
        ("ts_overview", {"signals": ["nope"]}),
        ("ts_zoom", {"start": "10:00"}),
    ],
)
def test_tools_answer_like_the_lens(day, name, arguments):
    tool = next(tool for tool in langchain_tools(day) if tool.name == name)
    assert tool.invoke(arguments) == day.call(name, arguments)


def test_conversation_continues_after_switching_models(day):
    first = scripted("ts_find", {"signal": "motor_temp", "op": ">", "value": 90}, "Yes, at 10:31.")
    messages = langchain_chatbot.ask(day, first, [{"role": "user", "content": "Did anything overheat?"}])
    second = scripted("ts_zoom", {"start": "10:31", "end": "10:32"}, "It rose quickly.")
    messages = langchain_chatbot.ask(day, second, [*messages, {"role": "user", "content": "Show me."}])

    results = [message.text for message in messages if message.type == "tool"]
    assert results == [day.find("motor_temp", ">", 90), day.zoom("10:31", "10:32")]
    assert messages[-1].text == "It rose quickly."
