"""The documentation pages as text (almasim.pages) and the MCP tools that serve them."""

from __future__ import annotations

import pytest

from almasim import mcp_server, pages
from almasim.mcp_server import ToolError

pytestmark = pytest.mark.unit


def test_the_pages_of_a_checkout_are_the_docs_the_readme_and_the_changelog():
    paths = pages.page_paths()
    assert list(paths)[:3] == ["overview", "README", "CHANGELOG"], "the map and the history first"
    assert {"imaging", "noise_models", "downloads", "cli", "mcp", "console"} <= set(paths)
    assert all(path.suffix == ".md" and path.is_file() for path in paths.values())
    listed = {entry["page"]: entry for entry in pages.list_pages()}
    assert listed["imaging"]["title"] and listed["imaging"]["sections"]
    assert listed["cli"]["characters"] > 20000


def test_a_section_is_its_heading_and_what_is_under_it(tmp_path, monkeypatch):
    (tmp_path / "guide.md").write_text(
        "# Guide\n\nintro\n\n## One\n\na\n\n### Deeper\n\nb\n\n```bash\n# not a heading\n```\n\n"
        "## `Two`\n\nc\n"
    )
    monkeypatch.setattr(pages, "PACKAGED", tmp_path)

    assert list(pages.page_paths()) == ["guide"], "a wheel's copy is used when there is one"
    assert pages.read_page("guide.md").startswith("# Guide")
    one = pages.read_page("guide", "one")
    assert one.startswith("## One") and "### Deeper" in one and "# not a heading" in one
    assert "Two" not in one
    assert pages.read_page("guide", "## Two") == "## `Two`\n\nc\n"
    assert pages.read_page("guide", "Deeper").startswith("### Deeper\n\nb")
    with pytest.raises(pages.PageError, match="its sections are: Guide; One; Deeper; Two"):
        pages.read_page("guide", "Three")
    with pytest.raises(pages.PageError, match="the pages are guide"):
        pages.read_page("nothing")


def test_the_tools_list_the_pages_and_give_a_long_one_by_section(tmp_path, monkeypatch):
    listed = {entry["page"] for entry in mcp_server.list_docs()}
    assert {"overview", "CHANGELOG", "imaging"} <= listed
    assert mcp_server.read_doc("overview").startswith("# ")
    outline = mcp_server.read_doc("cli")
    assert "too long to return whole" in outline and "almasim image" in outline
    section = mcp_server.read_doc("cli", "almasim doctor")
    assert section.startswith("## `almasim doctor`") and len(section) < 20000
    with pytest.raises(ToolError, match="no page"):
        mcp_server.read_doc("nothing")

    monkeypatch.setattr(pages, "PACKAGED", tmp_path / "none")
    monkeypatch.setattr(pages, "pages_root", lambda: None)
    with pytest.raises(ToolError, match="no documentation pages"):
        mcp_server.list_docs()
