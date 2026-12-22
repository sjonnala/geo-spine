"""Product 05 evidence triage (Decision context; the board's ``triage.py``).

A pure, deterministic evaluator from one plot's pre-flight result and layer summary to a triage
status with explicit reasons and a facts table for the grounded memo. Statuses are evidence levels
for a human reviewer, never a verdict (board ruling 1):

- ``not_assessable``: no geometry (Art. 4a(5) postal address only), a pre-flight rejection, or a
  layer with no valid pixel. Nothing remote can be said.
- ``red``: forest at the 2020 cut-off (JRC GFC2020) and Hansen loss in 2021..2025 at or above the
  red area, with the AlphaEarth delta agreeing (``red_requires_delta_agreement``, fixed on by
  Director decision 2: a missing delta beside Hansen loss is a disagreement, so amber).
- ``amber``: anything a person should look at: some post-cut-off loss below the red area, a
  surface change seen only by AlphaEarth (detection only, it never makes red alone), or layers that
  disagree (Hansen loss where JRC saw no forest; Hansen loss with no AlphaEarth change).
- ``green``: no post-cut-off loss and no surface change above threshold.

Layer roles follow Director decision 2 (``P05Config.baseline_roles``): JRC GFC2020 answers "forest
at the cut-off", Hansen answers "loss after it", AlphaEarth only corroborates. Thresholds come from
``P05Config`` and stay PLACEHOLDERS (UNCONFIRMED_SYNTHETIC) until hand-labelled plots calibrate them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from spine.compute.p05_layers import LayerSummary
from spine.compute.p05_preflight import PlotPreflight
from spine.decision.p05_config import P05Config

TriageStatus = Literal["green", "amber", "red", "not_assessable"]
STATUSES: tuple[TriageStatus, ...] = ("green", "amber", "red", "not_assessable")

# Reason codes: stable identifiers, each with a fixed plain-English description.
REASONS: dict[str, str] = {
    "no_geometry_address_only": "postal address only (Art. 4a(5)); no geometry, no remote check possible",
    "preflight_rejected": "the plot failed pre-flight; fix the geometry and resubmit",
    "layer_missing": "a layer had no valid pixel inside the plot",
    "forest_and_loss_layers_agree": "JRC forest at 2020, Hansen loss 2021-2025 at or above the red area "
    "and an AlphaEarth surface change all point the same way",
    "loss_without_surface_change": "Hansen shows loss at or above the red area but AlphaEarth shows no "
    "surface change above threshold; layers disagree",
    "loss_below_red_area": "Hansen shows some loss in 2021-2025 below the red area",
    "loss_where_no_forest_2020": "Hansen shows loss in 2021-2025 where JRC saw no forest in 2020; "
    "layers disagree",
    "surface_change_only": "AlphaEarth shows a surface change above threshold with no Hansen loss "
    "(detection only: harvest, fire or cloud can also cause it)",
    "no_loss_no_change": "no Hansen loss in 2021-2025 and no AlphaEarth surface change above threshold",
}


@dataclass(frozen=True)
class TriageResult:
    plot_id: str
    status: TriageStatus
    reasons: tuple[str, ...]
    facts: dict[str, float]
    config_hash: str

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "reason_text": [REASONS[r] for r in self.reasons],
            "facts": dict(sorted(self.facts.items())),
            "config_hash": self.config_hash,
        }


def _facts(plot: PlotPreflight, layers: LayerSummary | None, cfg: P05Config) -> dict[str, float]:
    f: dict[str, float] = {f"f:thr_{k}": v for k, v in cfg.thresholds().items()}
    f["f:aef_baseline_year"] = float(cfg.layers.aef_baseline_year)
    f["f:aef_compare_year"] = float(cfg.layers.aef_compare_year)
    if plot.computed_area_ha is not None:
        f["f:computed_area_ha"] = plot.computed_area_ha
    if plot.declared_area_ha is not None:
        f["f:declared_area_ha"] = plot.declared_area_ha
    if plot.point_disc_radius_m is not None:
        f["f:point_disc_radius_m"] = plot.point_disc_radius_m
    if layers is not None:
        for k in ("forest2020_frac", "hansen_loss_ha_2021_2025", "aef_cos_delta_p95"):
            v = getattr(layers, k)
            if v is not None:
                f[f"f:{k}"] = float(v)
        if layers.aef_valid_pixels:
            f["f:aef_valid_pixels"] = float(layers.aef_valid_pixels)
    return f


def triage_plot(plot: PlotPreflight, layers: LayerSummary | None, cfg: P05Config) -> TriageResult:
    facts = _facts(plot, layers, cfg)

    def result(status: TriageStatus, *reasons: str) -> TriageResult:
        return TriageResult(plot.plot_id, status, tuple(reasons), facts, cfg.config_hash)

    if plot.kind == "address_only" and plot.ok:
        return result("not_assessable", "no_geometry_address_only")
    if not plot.ok:
        return result("not_assessable", "preflight_rejected")
    if (
        layers is None
        or layers.forest2020_frac is None
        or layers.hansen_loss_ha_2021_2025 is None
        or layers.aef_cos_delta_p95 is None
    ):
        return result("not_assessable", "layer_missing")

    forest = layers.forest2020_frac >= cfg.forest2020_min_frac
    loss = layers.hansen_loss_ha_2021_2025
    loss_red = loss >= cfg.hansen_loss_red_ha
    loss_any = loss > cfg.hansen_loss_review_ha
    change = layers.aef_cos_delta_p95 >= cfg.aef_cos_delta_amber_p95

    if forest and loss_red:
        if change or not cfg.red_requires_delta_agreement:
            return result("red", "forest_and_loss_layers_agree")
        return result("amber", "loss_without_surface_change")
    reasons: list[str] = []
    if loss_any:
        reasons.append("loss_below_red_area" if forest else "loss_where_no_forest_2020")
    if change and not loss_any:
        reasons.append("surface_change_only")
    if reasons:
        return result("amber", *reasons)
    return result("green", "no_loss_no_change")
