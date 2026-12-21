"""The documentation pages, as text a program can list and read.

The pages are the Markdown files of ``docs/`` with the repository's
``README.md`` and ``CHANGELOG.md``. A source checkout reads them where they
are; an installed wheel carries a copy in ``almasim/doc_pages`` (``hatch_build.py``).
The MCP server serves them (``list_docs``, ``read_doc``), so an assistant can
read what ALMASim does without a checkout.
"""

from __future__ import annotations

import re
from pathlib import Path

PACKAGED = Path(__file__).parent / "doc_pages"
# What comes first in a listing: the map of everything, then the history.
FIRST = ("overview", "README", "CHANGELOG")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


class PageError(ValueError):
    """A page or a section that does not exist."""


def pages_root() -> Path | None:
    """Where the pages are: the wheel's copy, else a source checkout's root."""
    if PACKAGED.is_dir():
        return PACKAGED
    checkout = Path(__file__).resolve().parents[2]
    return checkout if (checkout / "docs" / "README.md").is_file() else None


def page_paths() -> dict[str, Path]:
    """Each page's name (its file name without ``.md``) and file."""
    root = pages_root()
    if root is None:
        return {}
    files = (
        sorted(root.glob("*.md"))
        if root == PACKAGED
        else [
            root / "README.md",
            root / "CHANGELOG.md",
            *sorted(path for path in (root / "docs").glob("*.md") if path.name != "README.md"),
        ]
    )
    found = {path.stem: path for path in files if path.is_file()}
    order = [name for name in FIRST if name in found]
    return {name: found[name] for name in [*order, *sorted(set(found) - set(order))]}


def headings(text: str) -> list[tuple[int, str, int]]:
    """A page's headings: level, title and line index, outside code blocks."""
    found, fenced = [], False
    for index, line in enumerate(text.splitlines()):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        match = None if fenced else _HEADING.match(line)
        if match:
            found.append((len(match.group(1)), match.group(2).strip("`"), index))
    return found


def list_pages() -> list[dict[str, object]]:
    """Every page: its name, title, size and its sections (level 2 headings)."""
    listed = []
    for name, path in page_paths().items():
        text = path.read_text(encoding="utf-8")
        found = headings(text)
        listed.append(
            {
                "page": name,
                "title": next((title for level, title, _ in found if level == 1), name),
                "characters": len(text),
                "sections": [title for level, title, _ in found if level == 2],
            }
        )
    return listed


def read_page(page: str, section: str | None = None) -> str:
    """A page's text, or one section of it: the heading ``section`` (any
    level, case ignored) with everything under it up to the next heading of
    its level or above."""
    paths = page_paths()
    name = page.removesuffix(".md")
    if name not in paths:
        raise PageError(f"no page {page!r}: the pages are {', '.join(paths) or 'not installed'}")
    text = paths[name].read_text(encoding="utf-8")
    if not section:
        return text
    lines = text.splitlines()
    found = headings(text)
    wanted = section.strip().strip("#").strip().strip("`").casefold()
    for position, (level, title, start) in enumerate(found):
        if title.casefold() == wanted:
            end = next(
                (index for lvl, _, index in found[position + 1 :] if lvl <= level), len(lines)
            )
            return "\n".join(lines[start:end]).rstrip() + "\n"
    titles = "; ".join(title for _, title, _ in found)
    raise PageError(f"{name} has no section {section!r}; its sections are: {titles}")
