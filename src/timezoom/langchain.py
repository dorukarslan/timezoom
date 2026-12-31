"""LangChain tools for a ``Lens``. Needs the ``langchain`` extra."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from .lens import Lens
from .tools import TOOLS, ToolSpec


def langchain_tools(lens: Lens) -> list[BaseTool]:
    """Tools for any LangChain agent, whichever chat model it uses."""
    return [_to_langchain(tool, lens) for tool in TOOLS]


def _to_langchain(tool: ToolSpec, lens: Lens) -> BaseTool:
    def run(**arguments: Any) -> str:
        return lens.call(tool.name, arguments)

    return StructuredTool.from_function(
        func=run, name=tool.name, description=tool.description, args_schema=tool.schema
    )
