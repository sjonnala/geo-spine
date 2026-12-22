"""Read TIGER/Line shapefiles and Census text tables with the standard library only.

TIGER ships each layer as a zip holding .dbf (attributes) and .shp (geometry) in the same record
order. Only the pieces the real-data builds need are here: dBASE III attribute rows, PolyLine
(type 3) and Polygon (type 5) shapes as lists of (lon, lat) rings, and the pipe-delimited ACS
Table-Based Summary File rows. No GDAL, pyshp or pandas.
"""

from __future__ import annotations

import struct
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

Ring = list[tuple[float, float]]  # (lon, lat) vertices


def read_dbf(data: bytes, encoding: str = "utf-8") -> list[dict[str, str]]:
    """Parse a dBASE III table into rows of stripped strings (deleted rows are skipped)."""
    nrec, header_len, rec_len = struct.unpack("<IHH", data[4:12])
    fields: list[tuple[str, int]] = []
    pos = 32
    while data[pos] != 0x0D:
        desc = data[pos : pos + 32]
        fields.append((desc[:11].split(b"\0", 1)[0].decode("ascii"), desc[16]))
        pos += 32
    rows: list[dict[str, str]] = []
    for i in range(nrec):
        start = header_len + i * rec_len
        rec = data[start : start + rec_len]
        if rec[:1] == b"*":
            continue
        p, row = 1, {}
        for name, width in fields:
            row[name] = rec[p : p + width].decode(encoding, errors="replace").strip()
            p += width
        rows.append(row)
    return rows


def read_shp(data: bytes) -> list[list[Ring]]:
    """Parse PolyLine/Polygon records into their parts. Null shapes come back as an empty list."""
    out: list[list[Ring]] = []
    pos = 100
    n = len(data)
    while pos + 8 <= n:
        content_words = struct.unpack(">i", data[pos + 4 : pos + 8])[0]
        body = data[pos + 8 : pos + 8 + 2 * content_words]
        pos += 8 + 2 * content_words
        shape_type = struct.unpack("<i", body[:4])[0]
        if shape_type == 0:
            out.append([])
            continue
        if shape_type not in (3, 5):
            raise ValueError(f"unsupported shape type {shape_type}")
        num_parts, num_points = struct.unpack("<ii", body[36:44])
        parts = list(struct.unpack(f"<{num_parts}i", body[44 : 44 + 4 * num_parts]))
        pts_off = 44 + 4 * num_parts
        flat = struct.unpack(f"<{2 * num_points}d", body[pts_off : pts_off + 16 * num_points])
        pts = list(zip(flat[0::2], flat[1::2], strict=True))
        bounds = [*parts, num_points]
        out.append([pts[bounds[k] : bounds[k + 1]] for k in range(num_parts)])
    return out


def read_shapefile_zip(path: str | Path) -> list[tuple[dict[str, str], list[Ring]]]:
    """Pair every attribute row with its shape from a TIGER/Line zip."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        dbf = next(n for n in names if n.endswith(".dbf"))
        shp = next(n for n in names if n.endswith(".shp"))
        rows = read_dbf(zf.read(dbf))
        shapes = read_shp(zf.read(shp))
    if len(rows) != len(shapes):
        raise ValueError(f"{path}: {len(rows)} attribute rows but {len(shapes)} shapes")
    return list(zip(rows, shapes, strict=True))


def read_dbf_zip(path: str | Path) -> list[dict[str, str]]:
    """Attributes only (skips the geometry when a build needs just internal points)."""
    with zipfile.ZipFile(path) as zf:
        dbf = next(n for n in zf.namelist() if n.endswith(".dbf"))
        return read_dbf(zf.read(dbf))


def read_tsv_zip(path: str | Path) -> list[dict[str, str]]:
    """A zipped tab-separated Census file (e.g. the Gazetteer), header names stripped."""
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".txt"))
        text = zf.read(name).decode("utf-8")
    lines = text.splitlines()
    header = [h.strip() for h in lines[0].split("\t")]
    return [dict(zip(header, (v.strip() for v in ln.split("\t")), strict=False)) for ln in lines[1:] if ln]


def iter_acs_rows(lines: Iterable[str], geo_prefix: str) -> Iterator[dict[str, str]]:
    """Rows of an ACS Table-Based Summary File (.dat, pipe-delimited) whose GEO_ID starts with
    ``geo_prefix`` (e.g. ``1400000US06085`` for Santa Clara tracts)."""
    it = iter(lines)
    header = next(it).rstrip("\n").split("|")
    for line in it:
        if line.startswith(geo_prefix):
            yield dict(zip(header, line.rstrip("\n").split("|"), strict=False))


def acs_rows_from_file(path: str | Path, geo_prefix: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return list(iter_acs_rows(f, geo_prefix))
