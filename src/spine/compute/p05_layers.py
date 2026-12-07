"""Product 05 per-plot layer summaries (Compute context): the bridge to the G-204 delta kernel.

Three numbers per plot, each from pixels already clipped to the plot geometry (a polygon as given,
a point as its declared-area disc). Evaluation is at native pixel size; H3 only indexes and caches.

- ``forest2020_frac``: share of plot pixels that are forest in JRC GFC2020 (pinned V3, board ruling 3).
- ``hansen_loss_ha_2021_2025``: area of Hansen GFC v1.13 pixels whose ``lossyear`` is 21..25. Loss
  year 20 is 2020, before the 31 Dec 2020 cut-off, and is excluded.
- ``aef_cos_delta_p95``: 95th percentile over plot pixels of ``cosine_delta(AEF_2020, AEF_latest)``.

Kernel naming: the board calls the G-204 embedding-delta kernel "Kernel #3". In this repo #3 is
already ``wildfire_mitigation``, so the same code is ``spine.compute.embedding_delta`` ("Kernel #4"
in its docstring, PR #4). This module imports its ``dequantize`` and ``cosine_delta`` and has no
de-quantize or cosine arithmetic of its own: int8 is de-quantized before anything else, all 64
bands are used together, raw int8 is never averaged.

Deterministic, NumPy only, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from spine.compute.embedding_delta import DIMS, cosine_delta, dequantize

METHOD_VER = "1.0.0"
CUT_OFF_YEAR = 2020
HANSEN_LOSS_YEARS = (21, 22, 23, 24, 25)  # v1.13 lossyear codes for 2021..2025
AEF_PERCENTILE = 95.0
MIN_VALID_PIXELS = 1


@dataclass(frozen=True)
class LayerSummary:
    """One plot's evidence. ``None`` means the layer had no valid pixel inside the plot."""

    forest2020_frac: float | None
    hansen_loss_ha_2021_2025: float | None
    aef_cos_delta_p95: float | None
    aef_valid_pixels: int = 0

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "forest2020_frac": self.forest2020_frac,
            "hansen_loss_ha_2021_2025": self.hansen_loss_ha_2021_2025,
            "aef_cos_delta_p95": self.aef_cos_delta_p95,
            "aef_valid_pixels": self.aef_valid_pixels,
        }


def forest2020_frac(jrc_forest: npt.ArrayLike) -> float | None:
    """Share of valid pixels equal to 1 in the JRC GFC2020 forest mask (NaN = no data)."""
    a = np.asarray(jrc_forest, dtype=np.float64).ravel()
    a = a[~np.isnan(a)]
    if a.size == 0:
        return None
    if not np.isin(a, (0.0, 1.0)).all():
        raise ValueError("JRC GFC2020 forest mask must hold 0, 1 or NaN")
    return round(float(a.mean()), 6)


def hansen_loss_ha(lossyear: npt.ArrayLike, pixel_area_ha: float | npt.ArrayLike) -> float | None:
    """Hectares of Hansen pixels lost in 2021..2025. ``pixel_area_ha`` is a scalar or per-pixel
    (about 0.077 ha at the equator for the 1 arc-second grid; it shrinks with latitude)."""
    ly = np.asarray(lossyear).ravel()
    if ly.size == 0:
        return None
    if ly.dtype.kind not in "iu" or ly.min() < 0 or ly.max() > 25:
        raise ValueError("Hansen v1.13 lossyear must be integers 0..25")
    area = np.broadcast_to(np.asarray(pixel_area_ha, dtype=np.float64).ravel(), ly.shape)
    lost = np.isin(ly, HANSEN_LOSS_YEARS)
    return round(float(area[lost].sum()), 6)


def aef_cos_delta_p95(pre_raw: npt.ArrayLike, post_raw: npt.ArrayLike) -> tuple[float | None, int]:
    """95th percentile of per-pixel cosine delta between two AlphaEarth years, from raw int8
    (n, 64) arrays of the same pixels. A pixel with NoData (-128) in either year is dropped.
    Returns ``(p95, valid_pixel_count)``; ``p95`` is ``None`` below ``MIN_VALID_PIXELS``."""
    pre_i = np.asarray(pre_raw)
    post_i = np.asarray(post_raw)
    if pre_i.shape != post_i.shape or pre_i.ndim != 2 or pre_i.shape[1] != DIMS:
        raise ValueError("pre and post must both be (n, 64) raw int8 arrays of the same pixels")
    if pre_i.dtype != np.int8 or post_i.dtype != np.int8:
        raise ValueError("AlphaEarth inputs must be raw int8; de-quantize happens here, once")
    pre, post = dequantize(pre_i), dequantize(post_i)
    keep = ~(np.isnan(pre).any(axis=1) | np.isnan(post).any(axis=1))
    n = int(keep.sum())
    if n < MIN_VALID_PIXELS:
        return None, n
    d = cosine_delta(pre[keep], post[keep])
    return round(float(np.percentile(d, AEF_PERCENTILE, method="linear")), 6), n


def summarise_plot(
    jrc_forest: npt.ArrayLike,
    lossyear: npt.ArrayLike,
    pixel_area_ha: float | npt.ArrayLike,
    aef_pre_raw: npt.ArrayLike,
    aef_post_raw: npt.ArrayLike,
) -> LayerSummary:
    p95, n = aef_cos_delta_p95(aef_pre_raw, aef_post_raw)
    return LayerSummary(
        forest2020_frac=forest2020_frac(jrc_forest),
        hansen_loss_ha_2021_2025=hansen_loss_ha(lossyear, pixel_area_ha),
        aef_cos_delta_p95=p95,
        aef_valid_pixels=n,
    )
