"""An MCP server for one recording. Needs the ``mcp`` extra."""

from __future__ import annotations

import asyncio
from typing import Any

import mcp_types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from . import tools
from .errors import LensError
from .lens import Lens


def build_server(lens: Lens, version: str) -> Server:
    async def list_tools(context: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool.model_validate(
                    {"name": tool.name, "description": tool.description, "inputSchema": tool.schema}
                )
                for tool in tools.TOOLS
            ]
        )

    async def call_tool(context: Any, params: Any) -> types.CallToolResult:
        try:
            text, is_error = await asyncio.to_thread(tools.run, lens, params.name, params.arguments), False
        except LensError as error:
            text, is_error = f"Error: {error}", True
        return types.CallToolResult.model_validate(
            {"content": [{"type": "text", "text": text}], "isError": is_error}
        )

    return Server("timezoom", version=version, on_list_tools=list_tools, on_call_tool=call_tool)


async def serve(lens: Lens, version: str) -> None:
    """Serve over standard input and output until the client disconnects."""
    server = build_server(lens, version)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
