"""The documentation must keep working: examples run, outputs are real, links resolve."""

import contextlib
import doctest
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
GUIDES = sorted((ROOT / "docs").glob("*.md"))
BLOCK = re.compile(r"^```([^\n]*)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
LINK = re.compile(r'(?:src|srcset|href)="([^"]+)"|\]\(([^)]+)\)')


@pytest.mark.parametrize("page", GUIDES, ids=lambda page: page.name)
def test_examples_run_and_print_what_is_shown(page):
    namespace, printed = {}, ""
    for language, content in BLOCK.findall(page.read_text(encoding="utf-8")):
        if language == "python no-run":
            compile(content, page.name, "exec")
        elif language == "python":
            with contextlib.redirect_stdout(io.StringIO()) as output:
                exec(compile(content, page.name, "exec"), namespace)
            printed = output.getvalue()
        elif language == "text":
            matches = doctest.OutputChecker().check_output(content, printed, doctest.ELLIPSIS)
            assert matches, f"shown:\n{content}\nprinted:\n{printed}"


@pytest.mark.parametrize("page", [ROOT / "README.md", *GUIDES], ids=lambda page: page.parent.name + page.name)
def test_links_resolve(page):
    for link in (a or b for a, b in LINK.findall(page.read_text(encoding="utf-8"))):
        if link.startswith("http"):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path) if path else page
        assert target.exists(), link
        if anchor:
            assert anchor in _anchors(target), link


def _anchors(page):
    headings = re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
