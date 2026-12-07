"""The docstrings only use the Sphinx markup that ``docs/mkdocstrings/griffe_extensions.py`` turns into Markdown.

Anything else would be rendered as raw text in the API reference, and ``zensical build --strict`` would not notice.
"""

import re
from pathlib import Path

import pytest

import fastabx

# Keep in sync with ROLE and DIRECTIVE in docs/mkdocstrings/griffe_extensions.py.
SUPPORTED_ROLES = {"class", "func", "meth", "doc", "ref"}
SUPPORTED_DIRECTIVES = {"note", "warning"}

ROLE = re.compile(r":(?:(?P<domain>\w+):)?(?P<kind>\w+):`")
DIRECTIVE = re.compile(r"^\s*\.\. (?P<kind>[\w-]+)::", re.MULTILINE)
SOURCES = sorted(Path(fastabx.__file__).parent.rglob("*.py"))


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_sphinx_markup_is_supported(path: Path) -> None:
    """Every role and directive in ``path`` is converted by the griffe extension."""
    text = path.read_text(encoding="utf-8")
    roles = {m[0] for m in ROLE.finditer(text) if m["domain"] not in {None, "py"} or m["kind"] not in SUPPORTED_ROLES}
    directives = {m[0].strip() for m in DIRECTIVE.finditer(text) if m["kind"] not in SUPPORTED_DIRECTIVES}
    assert not roles | directives, f"Unsupported Sphinx markup in {path.name}: {sorted(roles | directives)}"
