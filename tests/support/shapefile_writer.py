"""Write tiny SYNTHETIC TIGER-shaped shapefile zips for tests (stdlib only)."""

from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path

Ring = list[tuple[float, float]]


def dbf_bytes(fields: list[tuple[str, int]], rows: list[dict[str, str]]) -> bytes:
    rec_len = 1 + sum(w for _, w in fields)
    header_len = 32 + 32 * len(fields) + 1
    out = io.BytesIO()
    out.write(struct.pack("<B3BIHH20x", 3, 124, 12, 22, len(rows), header_len, rec_len))
    for name, width in fields:
        out.write(struct.pack("<11sc4xBB14x", name.encode(), b"C", width, 0))
    out.write(b"\x0d")
    for r in rows:
        out.write(b" " + b"".join(str(r.get(n, "")).ljust(w)[:w].encode() for n, w in fields))
    out.write(b"\x1a")
    return out.getvalue()


def shp_bytes(shape_type: int, shapes: list[list[Ring]]) -> bytes:
    body = io.BytesIO()
    for i, parts in enumerate(shapes, 1):
        pts = [p for part in parts for p in part]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        content = struct.pack("<i4d", shape_type, min(xs), min(ys), max(xs), max(ys))
        content += struct.pack("<ii", len(parts), len(pts))
        starts, k = [], 0
        for part in parts:
            starts.append(k)
            k += len(part)
        content += struct.pack(f"<{len(parts)}i", *starts)
        content += b"".join(struct.pack("<2d", x, y) for x, y in pts)
        body.write(struct.pack(">ii", i, len(content) // 2) + content)
    data = body.getvalue()
    header = struct.pack(">i5ii", 9994, 0, 0, 0, 0, 0, (100 + len(data)) // 2)
    header += struct.pack("<ii4d4d", 1000, shape_type, 0, 0, 0, 0, 0, 0, 0, 0)
    return header + data


def write_shapefile_zip(
    path: Path,
    stem: str,
    shape_type: int,
    fields: list[tuple[str, int]],
    rows: list[dict[str, str]],
    shapes: list[list[Ring]],
) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{stem}.dbf", dbf_bytes(fields, rows))
        zf.writestr(f"{stem}.shp", shp_bytes(shape_type, shapes))


def square(lon: float, lat: float, size: float) -> Ring:
    """Clockwise square ring (a shapefile outer ring), closed."""
    return [(lon, lat), (lon, lat + size), (lon + size, lat + size), (lon + size, lat), (lon, lat)]
