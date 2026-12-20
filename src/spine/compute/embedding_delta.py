"""Kernel #4, Embedding Delta (Product 03, Compute context). The G-204 kit and the task board call it
"Kernel #3"; #3 is ``wildfire_mitigation`` in this repo (see the registry in ``spine.compute``).

AlphaEarth Foundations Satellite Embedding v1 (annual, 10 m, 64 int8 bands A00..A63, CC-BY-4.0,
"produced by Google and Google DeepMind"), handled as in the approved G-204 kit, section 2:

1. ``dequantize``: ``(raw / 127.5)^2 * sign(raw)``; -128 in any band masks the whole pixel [V, README].
2. ``pyramid``: never average raw int8; de-quantize, sum, renormalise [V, README].
3. ``cosine_delta``: 1 - cos(pre, post), row-wise. A post-fire signal, so it is a Track B (detection)
   feature only and is forbidden in Track A (ex-ante) by ``spine.identity.dins.forbidden_features``.
4. ``wgs84_to_utm`` + ``pixel_index``: a DINS point to a row and column in a top-down COG, no GDAL.
5. ``AEF_PINS``: the 12 objects Product 03 reads, pinned by GCS generation + md5 (Director call 1:
   ``PinPolicy``). ``check_pin`` fails a run when the live object no longer matches.

Deterministic, NumPy only, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from spine.catalog.models import Provenance
from spine.compute.models import EmbeddingDelta

METHOD_VER = "0.1.0"
DIMS = 64
NODATA = -128
QUANT_SCALE = 127.5
PIXEL_M = 10.0
TILE_PX = 8192
GCS_PREFIX = "gs://alphaearth_foundations/satellite_embedding/v1/annual"
ATTRIBUTION = (
    "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
)

F64 = npt.NDArray[np.float64]

# Director call 1 [D, open]: range reads pinned by generation + md5 (default, a few MB) or whole-tile
# downloads pinned by sha256 so ADR-001's rule holds as written (about 42 GB).
PinPolicy = Literal["generation_md5", "sha256_download"]


def dequantize(raw: npt.ArrayLike) -> F64:
    """int8 -> float. NoData (-128) in any band masks every band of that pixel with NaN."""
    r = np.asarray(raw)
    out: F64 = ((r.astype(np.float64) / QUANT_SCALE) ** 2) * np.sign(r)
    mask = (r == NODATA).any(axis=-1, keepdims=True) if r.ndim > 1 else r == NODATA
    return np.where(mask, np.nan, out)


def quantize(v: npt.ArrayLike) -> npt.NDArray[np.int8]:
    """Inverse of ``dequantize`` (fixtures and tests; the published COGs are already int8)."""
    a = np.asarray(v, dtype=np.float64)
    q = np.sign(a) * np.sqrt(np.abs(a)) * QUANT_SCALE
    out: npt.NDArray[np.int8] = np.clip(np.rint(q), -127, 127).astype(np.int8)
    return out


def pyramid(raw_pixels: npt.ArrayLike) -> F64:
    """Aggregate pixels into one unit vector: de-quantize, drop NoData, sum, renormalise."""
    d = dequantize(raw_pixels)
    d = d[~np.isnan(d).any(axis=1)]
    if len(d) == 0:
        raise ValueError("every pixel is NoData")
    s: F64 = d.sum(axis=0)
    return s / (float(np.linalg.norm(s)) + 1e-9)


def cosine_delta(a: npt.ArrayLike, b: npt.ArrayLike) -> F64:
    """1 - cosine similarity, row-wise, for (n, 64) de-quantized vectors. Range 0..2."""
    x = np.atleast_2d(np.asarray(a, dtype=np.float64))
    y = np.atleast_2d(np.asarray(b, dtype=np.float64))
    num = (x * y).sum(axis=1)
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    out: F64 = 1.0 - num / den
    return np.clip(out, 0.0, 2.0)


_A = 6378137.0
_F = 1 / 298.257223563
_K0 = 0.9996


def wgs84_to_utm(lon: npt.ArrayLike, lat: npt.ArrayLike, zone: int, north: bool = True) -> tuple[F64, F64]:
    """WGS84 -> UTM easting/northing by the Krueger series (mm-level inside a zone)."""
    lo = np.asarray(lon, dtype=np.float64)
    la = np.asarray(lat, dtype=np.float64)
    n = _F / (2 - _F)
    big_a = _A / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    alpha = (
        n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16,
        13 * n**2 / 48 - 3 * n**3 / 5,
        61 * n**3 / 240,
    )
    lon0 = math.radians(-183 + 6 * zone)
    phi = np.radians(la)
    lam = np.radians(lo) - lon0
    e = math.sqrt(_F * (2 - _F))
    t = np.sinh(np.arctanh(np.sin(phi)) - e * np.arctanh(e * np.sin(phi)))
    xi = np.arctan2(t, np.cos(lam))
    eta = np.arctanh(np.sin(lam) / np.sqrt(1 + t**2))
    x = eta.copy()
    y = xi.copy()
    for j, a in enumerate(alpha, start=1):
        x += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        y += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
    easting: F64 = 500000.0 + _K0 * big_a * x
    northing: F64 = _K0 * big_a * y + (0.0 if north else 10000000.0)
    return easting, northing


def pixel_index(
    easting: npt.ArrayLike, northing: npt.ArrayLike, utm_west: float, utm_north: float, res: float = PIXEL_M
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Row and column of the 10 m pixel in a top-down COG whose origin is (utm_west, utm_north).
    Source Cooperative files are bottom-up: read them through their .vrt (G-204 2.1)."""
    col = np.floor((np.asarray(easting, dtype=np.float64) - utm_west) / res).astype(np.int64)
    row = np.floor((utm_north - np.asarray(northing, dtype=np.float64)) / res).astype(np.int64)
    return row, col


@dataclass(frozen=True)
class AefPin:
    fire: Literal["camp", "dixie"]
    year: int
    phase: Literal["pre", "post"]
    file: str
    bytes: int
    md5_b64: str
    generation: int
    zone: str = "10N"

    @property
    def gcs_path(self) -> str:
        return f"{GCS_PREFIX}/{self.year}/{self.zone}/{self.file}"


# G-204 table 2.2, read from the live bucket on 2026-11-27 [V]. Windows follow G-101: 2017 vs 2019 for
# Camp, 2020 vs 2022 for Dixie. No 2018 embedding for Camp and no 2021 one for Dixie: those annual
# composites include post-ignition pixels.
AEF_PINS: tuple[AefPin, ...] = (
    AefPin("camp", 2017, "pre", "xkjgb7g0reqcdu90l-0000008192-0000008192.tiff", 3473644148,
           "+yMFr4c9aYRY7OCvvmQOHw==", 1763403428603557),
    AefPin("camp", 2017, "pre", "x3rgwp0fowo2bvkic-0000000000-0000008192.tiff", 3445852580,
           "m63L1huSmEqDhcG/0m4FhQ==", 1763403655507670),
    AefPin("camp", 2019, "post", "xqxb0iupqezkj7gbe-0000008192-0000008192.tiff", 3499321442,
           "hJs7APXhZHrFskA6KHD4cQ==", 1759322250704256),
    AefPin("camp", 2019, "post", "x5mbahjn9h0xamfaq-0000000000-0000008192.tiff", 3510361320,
           "E2ElDvvaamT3v76UTbIdPw==", 1759319614526896),
    AefPin("dixie", 2020, "pre", "xtcd1sa20t5m0yn2b-0000008192-0000008192.tiff", 3488365452,
           "/DCBF1xcvemjyjaNMkVXPw==", 1759305850291213),
    AefPin("dixie", 2020, "pre", "xxeea05skkwe4r83f-0000000000-0000008192.tiff", 3564185001,
           "7eRwDNBy5EILAEcTC2ynVw==", 1759311143731934),
    AefPin("dixie", 2020, "pre", "xvkqhaxxs2yoem8o2-0000008192-0000000000.tiff", 3675700326,
           "38gLbKr+pdCAURif8E2jxw==", 1759305914595124),
    AefPin("dixie", 2020, "pre", "xzprotepn9l9qusmq-0000000000-0000000000.tiff", 3361942217,
           "9mPte6PNdlt2OJZXlH03cA==", 1759314206247335),
    AefPin("dixie", 2022, "post", "xjau88u25t1w95g9d-0000008192-0000008192.tiff", 3481149655,
           "xDWU67OjhR1+4vmvEoiBkA==", 1759312945995452),
    AefPin("dixie", 2022, "post", "xj4u9yfjsocv860ls-0000000000-0000008192.tiff", 3548489081,
           "NAE4FK/lBB1pLAjpF8j9yw==", 1759319387491019),
    AefPin("dixie", 2022, "post", "xucysryzaiwtt0j70-0000008192-0000000000.tiff", 3662362249,
           "PfFiBQzbcmmEkHAq077twg==", 1759313672425354),
    AefPin("dixie", 2022, "post", "xwgtdmijci7b27jj2-0000000000-0000000000.tiff", 3365218233,
           "1e6TyfRAMF/g8MSah8iARw==", 1759317276237567),
)  # fmt: skip


class PinMismatch(RuntimeError):
    pass


def check_pin(
    pin: AefPin,
    *,
    policy: PinPolicy,
    live_generation: int | None = None,
    live_md5_b64: str | None = None,
    live_bytes: int | None = None,
    sha256_hex: str | None = None,
) -> None:
    """Fail the run when a pinned object moved. ``generation_md5`` compares GCS object metadata;
    ``sha256_download`` needs the sha256 of the whole downloaded tile (ADR-001 as written)."""
    if policy == "generation_md5":
        live = (live_generation, live_md5_b64, live_bytes)
        if live != (pin.generation, pin.md5_b64, pin.bytes):
            raise PinMismatch(f"{pin.gcs_path}: live object {live} != pinned")
    elif sha256_hex is None or len(sha256_hex) != 64:
        raise PinMismatch(f"{pin.gcs_path}: sha256_download policy needs the downloaded file's sha256")


def pins_for(fire: Literal["camp", "dixie"], phase: Literal["pre", "post"]) -> tuple[AefPin, ...]:
    return tuple(p for p in AEF_PINS if p.fire == fire and p.phase == phase)


def embedding_delta_rows(
    cells_r9: list[str], pre: F64, post: F64, year_a: int, year_b: int, prov: Provenance
) -> list[EmbeddingDelta]:
    """Per-cell ``EmbeddingDelta`` entities (ADR-002) from de-quantized vectors, pyramided per cell
    by summing and renormalising. Res-9 cells are household-scale: internal only (ADR-005 P2)."""
    if pre.shape != post.shape or pre.shape[1:] != (DIMS,) or len(cells_r9) != len(pre):
        raise ValueError("pre/post must be (n, 64) and match the cell list")
    out: list[EmbeddingDelta] = []
    for cell in sorted(set(cells_r9)):
        m = np.array([c == cell for c in cells_r9])
        a, b = pre[m].sum(axis=0), post[m].sum(axis=0)
        d = float(cosine_delta(a, b)[0])
        out.append(
            EmbeddingDelta(h3_r9=cell, year_a=year_a, year_b=year_b, cosine_distance=round(d, 10), prov=prov)
        )
    return out
