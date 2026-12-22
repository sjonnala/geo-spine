"""Allocate ACS children aged 0-5 from tracts to H3 cells (Director decision 5, 2026-12-22).

B09001 (population under 18 in households) gives children 0-5 only at tract level. Each tract's
total is split across its block groups by their share of B01001 under-5 (E003 + E027), then each
block group's children are spread evenly over the H3 cells whose centres fall inside it (a block
group too small to hold a cell centre goes to the cell of its internal point). Integers come from
largest-remainder rounding at the end, so the cell counts sum exactly to the tract totals.

Fallbacks, each counted in ``AllocationStats``: a tract whose block groups all report zero under-5
splits evenly across its block groups; a tract with no block group at all goes to its own cells.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass
class AllocationStats:
    tracts: int = 0
    block_groups: int = 0
    tracts_even_split: list[str] = field(default_factory=list)
    tracts_without_block_groups: list[str] = field(default_factory=list)
    areas_on_internal_point: int = 0
    total_children: int = 0


def split_tracts_to_block_groups(
    tract_children: Mapping[str, int],
    bg_under5: Mapping[str, int],
    stats: AllocationStats | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Return (block-group GEOID -> fractional children, tracts with no block group).

    Tract GEOIDs are 11 digits; a block group GEOID is its tract GEOID plus one digit."""
    st = stats if stats is not None else AllocationStats()
    by_tract: dict[str, list[str]] = {}
    for bg in bg_under5:
        by_tract.setdefault(bg[:11], []).append(bg)
    out: dict[str, float] = {}
    orphans: list[str] = []
    for tract in sorted(tract_children):
        total = tract_children[tract]
        st.tracts += 1
        bgs = sorted(by_tract.get(tract, []))
        if not bgs:
            orphans.append(tract)
            st.tracts_without_block_groups.append(tract)
            continue
        denom = sum(bg_under5[b] for b in bgs)
        if denom == 0:
            st.tracts_even_split.append(tract)
        for b in bgs:
            out[b] = total * (bg_under5[b] / denom if denom else 1 / len(bgs))
    st.block_groups = len(out)
    return out, orphans


def spread_to_cells(
    area_children: Mapping[str, float],
    area_cells: Mapping[str, Sequence[str]],
    area_point_cell: Mapping[str, str],
    stats: AllocationStats | None = None,
) -> dict[str, float]:
    """Spread each area's (fractional) children evenly over its cells."""
    st = stats if stats is not None else AllocationStats()
    cells: dict[str, float] = {}
    for area in sorted(area_children):
        members = sorted(set(area_cells.get(area, ())))
        if not members:
            members = [area_point_cell[area]]
            st.areas_on_internal_point += 1
        share = area_children[area] / len(members)
        for c in members:
            cells[c] = cells.get(c, 0.0) + share
    return cells


def round_preserving_total(values: Mapping[str, float]) -> dict[str, int]:
    """Largest-remainder rounding; ties break on key so the result is deterministic."""
    target = round(sum(values.values()))
    floors = {k: math.floor(v) for k, v in values.items()}
    short = target - sum(floors.values())
    order = sorted(values, key=lambda k: (-(values[k] - floors[k]), k))
    for k in order[:short]:
        floors[k] += 1
    return floors
