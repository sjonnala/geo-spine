"""Product 03 run configuration and the Director calls still open after G-204 (Decision context).

Each open call is a labelled config field with the G-204 kit's recommendation as its default, so
the Director can flip it without touching code. ``DIRECTOR_CALLS`` is printed in the memo and the PR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from spine.compute.embedding_delta import PinPolicy
from spine.compute.survival_eval import IMPORTANCE_REPS, REPS, SEED
from spine.identity.dins import StructureScope

METHOD_VER = "0.1.0"

Recalibration = Literal["diagnostic", "preregistered"]
Publication = Literal["res8_only", "res8_with_res7_fallback"]


@dataclass(frozen=True)
class P03Config:
    # Director call 1: AEF range reads pinned by GCS generation + md5, or whole tiles by sha256.
    aef_pin_policy: PinPolicy = "generation_md5"
    # Director call 2: the intercept offset is fitted on out-of-fire labels, so by default the Track A
    # pass rule is reported as a labelled diagnostic. "preregistered" uses ``preregistered_offset``.
    recalibration: Recalibration = "diagnostic"
    preregistered_offset: float | None = None
    # Director call 3: res-8 k >= 10 only, or also publish res-7 remainders of suppressed cells.
    publication: Publication = "res8_only"
    # Director call 4 is enforced, not configurable: cosine delta is a Track B (detection) feature
    # only and never enters Track A. ``spine.identity.dins.forbidden_features`` rejects it.
    # Director call 5: residential STRUCTURECATEGORY rows, or all structures as the primary run.
    structure_scope: StructureScope = "residential"

    l2_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
    track_b_l2: float = 1.0
    reps: int = REPS
    importance_reps: int = IMPORTANCE_REPS
    seed: int = SEED
    k_min: int = 10
    publication_res: int = 8
    block_res: int = 7
    min_informative_strata: int = 20
    max_inaccessible_share: float = 0.05

    def __post_init__(self) -> None:
        if self.recalibration == "preregistered" and self.preregistered_offset is None:
            raise ValueError("recalibration='preregistered' needs preregistered_offset")
        if self.recalibration == "diagnostic" and self.preregistered_offset is not None:
            raise ValueError("preregistered_offset is only used with recalibration='preregistered'")
        if self.k_min < 10:
            raise ValueError("ADR-005 P2: k_min must be at least 10")

    def as_dict(self) -> dict[str, object]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class DirectorCall:
    number: int
    title: str
    field: str
    default: str
    alternative: str


DIRECTOR_CALLS: tuple[DirectorCall, ...] = (
    DirectorCall(1, "AlphaEarth pinning", "aef_pin_policy", "generation_md5", "sha256_download"),
    DirectorCall(
        2, "Brier recalibration on out-of-fire labels", "recalibration", "diagnostic", "preregistered"
    ),
    DirectorCall(
        3, "Dixie publication privacy fallback", "publication", "res8_only", "res8_with_res7_fallback"
    ),
    DirectorCall(4, "Cosine delta scope", "(enforced)", "track_b_only", "none: Track A use is a leak"),
    DirectorCall(5, "Structure scope", "structure_scope", "residential", "all"),
)
