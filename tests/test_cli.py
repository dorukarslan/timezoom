"""The command line, including the MCP server it starts."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from timezoom import __version__
from timezoom.cli import main


def test_mcp_round_trip_over_stdio(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("time,x\n" + "\n".join(f"2026-01-01T00:00:{i:02d},{i}" for i in range(60)))
    code = "from timezoom.cli import main; main()"
    env = {"PYTHONPATH": "src"}
    params = StdioServerParameters(command=sys.executable, args=["-c", code, str(csv), "--mcp"], env=env)

    async def run():
        async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
            await session.initialize()
            tools = await session.list_tools()
            good = await session.call_tool("ts_find", {"signal": "x", "op": ">", "value": "49"})
            bad = await session.call_tool("ts_overview", {"signals": ["nope"]})
            return [t.name for t in tools.tools], good.content[0].text, bad.content[0].text

    names, good, bad = asyncio.run(asyncio.wait_for(run(), 30))
    assert "ts_zoom" in names
    assert "1 interval(s), total 9s" in good
    assert bad.startswith("Error: unknown signal")


def test_prints_a_window(tmp_path, monkeypatch, capsys):
    csv = tmp_path / "d.csv"
    csv.write_text("time,x\n1767225600,1\n1767225660,5\n")
    monkeypatch.setattr(sys, "argv", ["timezoom", str(csv), "--zoom", "start", "end"])
    main()
    assert "@2026-01-01 00:00\n1\n5" in capsys.readouterr().out


def test_missing_file_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["timezoom", "no-such-file.csv"])
    with pytest.raises(SystemExit):
        main()
    assert "no-such-file.csv" in capsys.readouterr().err


def test_missing_packages_are_explained(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pandas", None)
    monkeypatch.setattr(sys, "argv", ["timezoom", "d.csv"])
    with pytest.raises(SystemExit):
        main()
    assert 'pip install "timezoom[mcp]"' in capsys.readouterr().err


def test_registry_entry_matches_the_package():
    root = Path(__file__).parents[1]
    entry = json.loads((root / "server.json").read_text(encoding="utf-8"))
    assert entry["version"] == entry["packages"][0]["version"] == __version__
    assert len(entry["description"]) <= 100
    # The registry looks for this line in the README on PyPI.
    assert f"<!-- mcp-name: {entry['name']} -->" in (root / "README.md").read_text(encoding="utf-8")
