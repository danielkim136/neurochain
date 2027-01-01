"""The documentation must not point at files or headings that do not exist."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from neurochain.paths import repo_root

ROOT = repo_root()
PAGES = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")])
LINK = re.compile(r"\]\((?!https?://|mailto:)([^)\s]+)\)")
FENCE = re.compile(r"^```.*?^```", re.M | re.S)


def _anchors(page: Path) -> set[str]:
    """Return the heading anchors GitHub generates for a page."""
    found = set()
    for heading in re.findall(
        r"^#{1,6} (.+)$", FENCE.sub("", page.read_text(encoding="utf-8")), re.M
    ):
        text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
        found.add(text.replace(" ", "-"))
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(page: Path) -> None:
    broken = []
    for target in LINK.findall(FENCE.sub("", page.read_text(encoding="utf-8"))):
        name, _, anchor = target.partition("#")
        path = (page.parent / name).resolve() if name else page
        if not path.exists() or (anchor and anchor not in _anchors(path)):
            broken.append(target)
    assert not broken


def test_named_docs_exist() -> None:
    named = set()
    for page in [*PAGES, *(ROOT / ".github").rglob("*.yml"), ROOT / "Makefile"]:
        named |= set(re.findall(r"\bdocs/[\w.]+\.md", page.read_text(encoding="utf-8")))
    missing = {name for name in named if not (ROOT / name).exists()}
    assert missing <= {"docs/Ux_design.md", "docs/U8_design.md"}
