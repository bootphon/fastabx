"""Griffe extension used when building the API reference.

The docstrings of fastabx are written for Sphinx: field lists (``:param x:``), inline roles (``:py:class:`.Task```)
and directives (``.. note::``). mkdocstrings parses the field lists natively (``docstring_style = "sphinx"``),
and the extension below turns the rest into Markdown when the docs are built, so the source code is unchanged.
"""

import re
from typing import override

import griffe

# Title of the targets of ``:doc:`` and ``:ref:``, as Sphinx would display them. The anchors are heading ids.
PAGE_TITLES = {
    "items": "Item files",
    "item-downloads": "Download an item file",
    "statistical-tests": "Testing",
}
ROLE = re.compile(r":(?:py:)?(?P<kind>class|func|meth|doc|ref):`(?P<target>[^`]+)`")
DIRECTIVE = re.compile(r"^(?P<indent>\s*)\.\. (?P<kind>note|warning)::\s*$", re.MULTILINE)


class SphinxToMarkdown(griffe.Extension):
    """Rewrite the Sphinx roles and directives of the fastabx docstrings as Markdown."""

    @override
    def on_package(self, *, pkg: griffe.Module, **_kwargs: object) -> None:
        """Convert every docstring of fastabx, once the whole package is loaded."""
        if pkg.name != "fastabx":
            return
        public = set(pkg.exports or [])

        def role(match: re.Match[str]) -> str:
            kind, target = match["kind"], match["target"].strip()
            if kind in {"doc", "ref"}:
                anchor = target.strip("/")
                return f"[{PAGE_TITLES.get(anchor, anchor)}][{anchor}]"
            name = target.lstrip(".").removeprefix("fastabx.")
            if name.split(".")[0] in public:
                return f"[`{name}`][fastabx.{name}]"
            return f"`{name}`"  # Private helper or bare method name: not rendered in the docs.

        for obj in _walk(pkg):
            if obj.docstring is not None:
                text = ROLE.sub(role, obj.docstring.value)
                obj.docstring.value = DIRECTIVE.sub(r"\g<indent>!!! \g<kind>", text)

        # Show the ``_UNSET`` sentinel default of ``max_x_across`` as ``None``.
        pkg["zerospeech.zerospeech_abx"].parameters["max_x_across"].default = "None"


def _walk(obj: griffe.Object) -> list[griffe.Object]:
    """All the objects defined in ``obj``, recursively, aliases excluded."""
    found = [obj]
    for member in obj.members.values():
        if not member.is_alias:
            found.extend(_walk(member))
    return found
