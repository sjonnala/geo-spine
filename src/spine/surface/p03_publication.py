"""Product 03 publication table (Surface context): ADR-005 P2 k-anonymity at H3 res-8.

A res-8 cell is published only if it holds at least ``k_min`` structures; a suppressed cell shows no
count and no rate. Secondary-risk flag: a res-7 parent with exactly one suppressed child, whose count
could be recovered by subtraction if parent totals were ever published (none are).

Director call 3: with ``publication='res8_with_res7_fallback'`` the suppressed children of a res-7
parent are pooled into one remainder row, published only when at least 2 children are pooled and the
pool holds at least ``k_min`` structures, so no single suppressed cell can be recovered from it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from spine.compute.h3_bits import h3_parent
from spine.decision.p03_config import Publication


@dataclass(frozen=True)
class PublishedCell:
    cell: str
    res: int
    n: int
    destroyed: int

    @property
    def destroyed_share(self) -> float:
        return self.destroyed / self.n


@dataclass(frozen=True)
class PublicationTable:
    cells: tuple[PublishedCell, ...]
    suppressed: tuple[str, ...]
    secondary_risk_parents: tuple[str, ...]
    structures_total: int

    @property
    def structures_published(self) -> int:
        return sum(c.n for c in self.cells)

    @property
    def res8_published(self) -> int:
        return sum(1 for c in self.cells if c.res == 8)

    @property
    def res7_remainders(self) -> int:
        return sum(1 for c in self.cells if c.res == 7)


def k_anon_aggregate(
    cells_r8: Sequence[str], y: Sequence[int], *, k_min: int = 10, policy: Publication = "res8_only"
) -> PublicationTable:
    if k_min < 10:
        raise ValueError("ADR-005 P2: k_min must be at least 10")
    n: dict[str, int] = defaultdict(int)
    d: dict[str, int] = defaultdict(int)
    for c, yy in zip(cells_r8, y, strict=True):
        n[c] += 1
        d[c] += int(yy)
    cells: list[PublishedCell] = []
    suppressed: list[str] = []
    for c in sorted(n):
        if n[c] >= k_min:
            cells.append(PublishedCell(c, 8, n[c], d[c]))
        else:
            suppressed.append(c)
    children: dict[str, list[str]] = defaultdict(list)
    for c in suppressed:
        children[h3_parent(c, 7)].append(c)
    risky = tuple(sorted(p for p, kids in children.items() if len(kids) == 1))
    if policy == "res8_with_res7_fallback":
        for parent in sorted(children):
            kids = children[parent]
            pooled = sum(n[c] for c in kids)
            if len(kids) >= 2 and pooled >= k_min:
                cells.append(PublishedCell(parent, 7, pooled, sum(d[c] for c in kids)))
    return PublicationTable(tuple(cells), tuple(suppressed), risky, len(cells_r8))
