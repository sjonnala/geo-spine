"""H3 cell-id helpers that work on precomputed id strings by bit arithmetic (G-204 kit, section 3).

Product 03 rolls structures up from res 8 to their res-7 spatial blocks and checks k-anonymity at
publication. These helpers need no h3 library; ``tests/test_p03_embedding_delta.py`` cross-checks
``h3_parent`` against ``h3.cell_to_parent`` wherever the h3 package is installed (it is in CI).
``make_h3_cell`` builds structurally valid ids for synthetic fixtures only.
"""

from __future__ import annotations

from collections.abc import Sequence

_RES_SHIFT = 52
_BASE_SHIFT = 45
_MODE_CELL = 1 << 59
_UNUSED_DIGIT = 0x7


def h3_resolution(cell: str) -> int:
    return (int(cell, 16) >> _RES_SHIFT) & 0xF


def h3_parent(cell: str, res: int) -> str:
    """Parent at ``res``: set the resolution field and fill the digits finer than ``res`` with 7."""
    h = int(cell, 16)
    if res > (h >> _RES_SHIFT) & 0xF:
        raise ValueError("parent resolution must be <= cell resolution")
    h = (h & ~(0xF << _RES_SHIFT)) | (res << _RES_SHIFT)
    for d in range(res + 1, 16):
        h |= _UNUSED_DIGIT << ((15 - d) * 3)
    return format(h, "x")


def make_h3_cell(base_cell: int, digits: Sequence[int]) -> str:
    """A structurally valid H3 cell id (mode 1) from a base cell and one digit per resolution."""
    if not 0 <= base_cell <= 121 or any(not 0 <= d <= 6 for d in digits) or len(digits) > 15:
        raise ValueError("base cell 0..121 and digits 0..6, at most 15 of them")
    h = _MODE_CELL | (len(digits) << _RES_SHIFT) | (base_cell << _BASE_SHIFT)
    for d in range(1, 16):
        val = digits[d - 1] if d <= len(digits) else _UNUSED_DIGIT
        h |= val << ((15 - d) * 3)
    return format(h, "x")
