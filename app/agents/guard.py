"""Number guard (spec: app/agents.md, "Rules for every agent"; CLAUDE.md rule 5).

Any number in a checked text must appear in a tool output's display strings or in the fixed
catalogue wording (e.g. "600-point scale"). Numbers are compared as written tokens ("20,000",
"19.41"), so a rounded, reformatted or invented figure is rejected. Unicode digits in other scripts
are rejected outright (they can only come from a model).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable

from app.agents.templates import CATALOGUE

NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def numbers_in(text: str) -> list:
    return NUM_RE.findall(text or "")


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def allowed_numbers(tool_displays: Iterable[Any]) -> set:
    """Numeric tokens in the tools' display strings plus the fixed catalogue text."""
    allowed = set()
    for d in tool_displays:
        for s in _strings(d):
            allowed.update(numbers_in(s))
    for tpl, _ in CATALOGUE.values():
        allowed.update(numbers_in(re.sub(r"\{[^}]*\}", " ", tpl)))  # fixed wording only, not slot names
    return allowed


def foreign_digits(text: str) -> list:
    """Characters that are numeric but not ASCII 0-9 (e.g. Arabic-Indic digits, superscripts, fractions)."""
    return [c for c in (text or "") if not ("0" <= c <= "9") and
            (unicodedata.category(c) == "Nd" or unicodedata.numeric(c, None) is not None)]


def check(text: str, allowed: set) -> dict:
    """ok=False if the text holds a number not in `allowed` or any non-ASCII numeric character."""
    bad = [n for n in numbers_in(text) if n not in allowed]
    odd = foreign_digits(text)
    return {"ok": not bad and not odd, "n_unsupported": len(bad) + len(odd)}
