"""Product 05 numeric-grounding memo verifier (Decision context; the board's ``grounding.py``).

Implements the G-401 section 4 contract, ``ground_memo(memo, facts, legal)``, in the lineage of
ADR-004's verifier with the three weaknesses earlier tasks found fixed:

1. Every numeric token must equal a fact cited with ``{f:id}`` **in the same sentence**, compared at
   the precision written: ``0.057`` grounds ``0.0566``; ``87.3%`` grounds ``0.8734``.
2. Or the token is part of an entry of the reviewed constants table (regulation numbers, dates, the
   4 ha threshold). Entries match only on whole-token boundaries, so ``4 ha`` never vouches for the
   ``4`` inside ``14 ha``: the stray number is checked like any other and fails. Fail-safe, not open.
3. A cited id that is not in ``facts`` fails.

Any failure blocks the receipt's release (``spine.surface.p05_receipt``). Spelled-out numbers are
not parsed; Product 05's memos are templated, and the template writes digits.
Stdlib only; deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

NUM = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w])")
CITE = re.compile(r"\{(f:[A-Za-z0-9_.-]+)\}")
# Split after . ! ? and whitespace, but not after the abbreviations the memo template uses.
SENT = re.compile(r"(?<=[.!?])(?<!\bArt\.)(?<!\bReg\.)(?<!\bNo\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bal\.)\s+")

# The reviewed constants table: each entry with the tag it carries in the G-401 spec.
LEGAL_CONSTANTS: dict[str, str] = {
    "2023/1115": "[V] Regulation (EU) 2023/1115",
    "2025/2650": "[V] Regulation (EU) 2025/2650, OJ L 23 Dec 2025",
    "995/2010": "[V] Timber Regulation, repealed 30 December 2026",
    "31 December 2020": "[U] cut-off date, Art. 2(13); unamended, value not re-read on the basic act",
    "2020-12-31": "[U] cut-off date, ISO form",
    "2020": "[U] cut-off year (Art. 2(13))",
    "30 December 2026": "[V] Art. 38(2) as replaced by 2025/2650",
    "30 June 2027": "[V] Art. 38(3) as replaced by 2025/2650",
    "Art. 2(28)": "[V] geolocation definition, 4 ha polygon rule",
    "Art. 4a(5)": "[V] postal address for micro or small primary operators",
    "Art. 38(2)": "[V] application date, operators and traders",
    "Art. 38(3)": "[V] application date, micro and small enterprises",
    "4 ha": "[V] Art. 2(28) polygon threshold",
    "6 decimal": "[V] IS truncation to six decimals",
    "GFC2020": "[V] JRC Global Forest Cover 2020 product name",
    "2021-2025": "[D] Hansen loss years counted after the cut-off",
    "Sentinel-2": "[V] Copernicus mission name",
}


@dataclass(frozen=True)
class GroundingResult:
    passed: bool
    failures: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {"passed": self.passed, "failures": list(self.failures)}


def _dec(tok: str) -> tuple[Decimal, int, bool]:
    pct = tok.endswith("%")
    s = tok.rstrip("%").replace(",", "")
    dp = len(s.split(".")[1]) if "." in s else 0
    return Decimal(s), dp, pct


def _matches(fact: float, tok: str) -> bool:
    try:
        val, dp, pct = _dec(tok)
        f = Decimal(repr(float(fact)))
    except (InvalidOperation, ValueError):
        return False
    if pct:
        f = f * 100
    q = Decimal(1).scaleb(-dp)
    return f.quantize(q, rounding=ROUND_HALF_UP) == val.quantize(q, rounding=ROUND_HALF_UP)


def _strip_constants(body: str, legal: Iterable[str]) -> str:
    for lc in sorted(set(legal), key=len, reverse=True):
        body = re.sub(rf"(?<![\w./,-]){re.escape(lc)}(?![\w/])", " ", body)
    return body


def split_sentences(memo: str) -> list[str]:
    return [s for s in SENT.split(memo.strip()) if s.strip()]


def ground_memo(memo: str, facts: Mapping[str, float], legal: Iterable[str]) -> GroundingResult:
    """Check every number in ``memo``. An empty memo fails: there is nothing to release."""
    legal = tuple(legal)
    fails: list[str] = []
    sentences = split_sentences(memo)
    if not sentences:
        return GroundingResult(False, ("empty memo",))
    for n, sent in enumerate(sentences, start=1):
        cited = CITE.findall(sent)
        for c in cited:
            if c not in facts:
                fails.append(f"sentence {n}: unknown fact {c}")
        body = _strip_constants(CITE.sub(" ", sent), legal)
        for tok in NUM.findall(body):
            if not any(c in facts and _matches(facts[c], tok) for c in cited):
                fails.append(f"sentence {n}: ungrounded number {tok!r}")
    return GroundingResult(not fails, tuple(fails))
