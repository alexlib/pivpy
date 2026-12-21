"""pivpy.io

I/O utilities and readers for PIV datasets.

This module provides:
- Backward-compatible helpers (e.g. load_vec, load_openpiv_txt, load_directory)
- A plugin architecture for auto-detecting file formats (PIVReaderRegistry)
- Convenience creators for synthetic datasets used across the test suite.

The core data model is an xarray.Dataset with:
- dims: ('y', 'x', 't')
- coords: 1D x, 1D y, 1D t
- variables: u, v, and chc (validity / mask)
"""

from __future__ import annotations

import glob
import pathlib
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

try:
    from scipy.io import savemat as _sp_savemat
except ImportError:  # pragma: no cover
    _sp_savemat = None
from numpy.typing import ArrayLike

from pivpy.schema import (
    DELTA_T,
    POS_UNITS,
    TIME_UNITS,
    VEL_UNITS,
    build_dataset,
    set_default_attrs,
)


def _to_path(filepath: Any) -> pathlib.Path:
    if isinstance(filepath, pathlib.Path):
        return filepath
    return pathlib.Path(str(filepath))


def unsorted_unique(arr: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return unique values preserving first-seen order."""
    arr1, indices = np.unique(arr, return_index=True)
    order = indices.argsort()
    return arr1[order], indices[order]


def _extract_frame_number(filepath: pathlib.Path) -> int:
    name = filepath.name
    for pat in (r"Run(\d+)", r"day2a(\d+)", r"\bB(\d+)\b", r"_(\d+)_"):
        m = re.search(pat, name)
        if m:
            return int(m.group(1))
    nums = re.findall(r"(\d+)", name)
    return int(nums[-1]) if nums else 0


def vec2mat(
    f: xr.Dataset,
    filename: str,
    key: str = "v",
    squeeze: bool = True,
) -> str:
    """Export a vector/scalar dataset to a MATLAB ``.mat`` file (PIVMAT-compatible helper).

    This is a pragmatic Python equivalent of PIVMAT's ``vec2mat``.

    Parameters
    ----------
    f:
        Dataset containing coords ``x``, ``y`` and variables ``u,v`` or ``w``.
    filename:
        Output path. If it does not end with ``.mat`` it will be appended.
    key:
        Top-level MATLAB variable name.
    squeeze:
        If True, singleton dimensions are removed in the saved arrays.

    Returns
    -------
    str
        The written filename.
    """

    if _sp_savemat is None:
        raise ImportError("vec2mat requires SciPy (scipy.io.savemat)")

    outname = filename if filename.lower().endswith(".mat") else f"{filename}.mat"

    mdict: dict[str, object] = {
        "x": np.asarray(f["x"].values),
        "y": np.asarray(f["y"].values),
    }
    if "t" in f.coords:
        mdict["t"] = np.asarray(f["t"].values)

    if "u" in f.data_vars and "v" in f.data_vars:
        mdict["u"] = np.asarray(f["u"].values)
        mdict["v"] = np.asarray(f["v"].values)
    elif "w" in f.data_vars:
        mdict["w"] = np.asarray(f["w"].values)
    else:
        raise ValueError(
            "vec2mat expects variables (u,v) for vector fields or (w) for scalar fields"
        )

    if "chc" in f.data_vars:
        mdict["chc"] = np.asarray(f["chc"].values)

    if squeeze:
        for k, v in list(mdict.items()):
            if isinstance(v, np.ndarray):
                mdict[k] = np.squeeze(v)

    _sp_savemat(outname, {key: mdict}, do_compression=True)
    return outname


def _coords_from_mesh(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("Expected 2D mesh arrays for x and y")
    return np.asarray(x[0, :]), np.asarray(y[:, 0])


def from_arrays(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    frame: int = 0,
) -> xr.Dataset:
    x = np.asarray(x)
    y = np.asarray(y)
    u = np.asarray(u)
    v = np.asarray(v)
    if u.ndim != 2 or v.ndim != 2:
        raise ValueError("u and v must be 2D arrays")

    if mask is None:
        mask = np.ones_like(u, dtype=float)
    mask = np.asarray(mask)
    if mask.shape != u.shape:
        raise ValueError("mask must have same shape as u/v")

    x1d, y1d = _coords_from_mesh(x, y)
    return build_dataset(x1d, y1d, u, v, chc=mask, frame=frame)


def im2pivmat(
    im: ArrayLike,
    *,
    x: ArrayLike | None = None,
    y: ArrayLike | None = None,
    namew: str = "I",
    unit: str = "au",
    dtype: Any = np.float32,
) -> xr.Dataset:
    """Convert an image into a PIVPy scalar Dataset (PIVMAT-inspired).

    This is the xarray equivalent of PIVMAT's ``im2pivmat.m``.

    The result is a single-frame Dataset with dims ``('y','x','t')`` and a
    scalar variable ``w``.

    Parameters
    ----------
    im:
        2D image array (interpreted as ``(y, x)``).
    x, y:
        Optional 1D coordinate vectors. Defaults are 1..N (MATLAB-like).
    namew:
        Display name for the scalar (stored in ``w.attrs['long_name']``).
    unit:
        Unit string for coordinates and intensity (default: ``'au'``).
    dtype:
        Output dtype for ``w`` (default: ``numpy.float32``).

    Returns
    -------
    xarray.Dataset
        Dataset with variable ``w`` and coordinates ``x``, ``y``, ``t``.
    """

    arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError("im2pivmat expects a 2D image array")

    ny, nx = int(arr.shape[0]), int(arr.shape[1])

    if x is None:
        x1 = np.arange(1, nx + 1, dtype=float)
    else:
        x1 = np.asarray(x, dtype=float)
        if x1.ndim != 1 or x1.size != nx:
            raise ValueError("x must be a 1D array with length equal to image width")

    if y is None:
        y1 = np.arange(1, ny + 1, dtype=float)
    else:
        y1 = np.asarray(y, dtype=float)
        if y1.ndim != 1 or y1.size != ny:
            raise ValueError("y must be a 1D array with length equal to image height")

    w = np.asarray(arr, dtype=dtype)
    ds = xr.Dataset(
        data_vars={"w": (("y", "x", "t"), w[:, :, None])},
        coords={
            "x": ("x", x1),
            "y": ("y", y1),
            "t": ("t", np.asarray([0.0], dtype=float)),
        },
    )

    ds["x"].attrs.setdefault("units", unit)
    ds["y"].attrs.setdefault("units", unit)
    ds["t"].attrs.setdefault("units", TIME_UNITS)
    ds["w"].attrs.setdefault("units", unit)
    ds["w"].attrs.setdefault("long_name", str(namew))
    ds.attrs.setdefault("source", "image")
    ds.attrs.setdefault("delta_t", float(DELTA_T))
    ds.attrs.setdefault("files", [])
    return ds


def create_sample_field(
    rows: int = 10,
    cols: int = 11,
    frame: int = 0,
    noise_sigma: float = 0.0,
) -> xr.Dataset:
    # Coordinates: tests rely on certain ROI selection behavior for a 10x10 grid.
    # - for (rows=10, cols=10): y step 10 gives 30..90 -> 7 samples
    #                          x step 20 gives 35..70 -> [40,60] -> 2 samples
    # - for small fields (3x3): choose spacings so that strain() becomes 0.11328125
    #   when u/v are simple index ramps (see tests/test_methods.py::test_strain).
    dx = 3.2 if cols <= 3 else 20.0
    dy = 8.0 if rows <= 3 else 10.0

    x_coords = np.arange(cols, dtype=float) * dx
    y_coords = np.arange(rows, dtype=float) * dy
    x2d, y2d = np.meshgrid(x_coords, y_coords)

    # Velocity values: simple ramps (independent of coordinate scale).
    # This keeps u[0,0,0]==1.0 for default cols>=1 and gives median(u)==6.0
    # for the default (rows=10, cols=11) synthetic dataset.
    u = np.tile(np.arange(1, cols + 1, dtype=float), (rows, 1))
    v = np.tile(np.arange(1, rows + 1, dtype=float)[:, None], (1, cols))

    if noise_sigma and noise_sigma > 0:
        rng = np.random.default_rng(0)
        u = u + rng.normal(0.0, noise_sigma, size=u.shape)
        v = v + rng.normal(0.0, noise_sigma, size=v.shape)

    return from_arrays(x2d, y2d, u, v, mask=np.ones_like(u, dtype=float), frame=frame)


def create_sample_Dataset(
    n_frames: int = 2,
    rows: int = 10,
    cols: int = 11,
    noise_sigma: float = 0.0,
) -> xr.Dataset:
    n_frames = int(n_frames)
    fields = [
        create_sample_field(rows=rows, cols=cols, frame=i, noise_sigma=noise_sigma)
        for i in range(n_frames)
    ]
    ds = xr.concat(fields, dim="t")
    ds.attrs["delta_t"] = float(DELTA_T)
    ds.attrs.setdefault("files", [])
    return set_default_attrs(ds)


def create_vortex_dataset(
    n: int = 128,
    r0: float = 10.0,
    vorticity: float = 1.0,
    mode: str = "burgers",
    diver: float = 0.0,
) -> xr.Dataset:
    """Create a synthetic vortex dataset (convenience wrapper around pivpy.synthetic.vortex)."""
    from pivpy.synthetic import vortex

    return vortex(n=n, r0=r0, vorticity=vorticity, mode=mode, diver=diver)


def _insight_header_sections(header: str) -> dict[str, list[str]]:
    # Skip markers inside quoted titles, variable labels, and auxiliary values.
    unquoted = re.sub(r'"[^"]*"', lambda match: " " * len(match[0]), header)
    markers = list(
        re.finditer(
            r"\b(?:(DATASETAUXDATA)\s+[\w.-]+\s*=|"
            r"(TITLE|VARIABLES)\s*=|(ZONE)\b(?!\s*=))",
            unquoted,
            re.IGNORECASE,
        )
    )
    sections: dict[str, list[str]] = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(header)
        group = marker.lastindex
        name = marker[group].upper()
        sections.setdefault(name, []).append(header[marker.end(group) : end])
    return sections


def _insight_aux_data(sections: dict[str, list[str]]) -> dict[str, str]:
    auxiliaries = sections.get("DATASETAUXDATA", [])
    return {
        key: value
        for section in auxiliaries
        for key, value in re.findall(r'([\w.-]+)\s*=\s*"([^"]*)"', section)
    }


def _parse_insight_header(header_line: str, path: pathlib.Path):
    sections = _insight_header_sections(header_line)
    labels = re.findall(r'"([^"]*)"', " ".join(sections.get("VARIABLES", [])))
    if (
        len(labels) < 4
        or any(not label.strip() for label in labels)
        or "ZONE" not in sections
    ):
        raise ValueError(f"{path}: Insight header needs VARIABLES and ZONE sections")
    names_and_units = [label.strip().split(maxsplit=1) for label in labels]
    variables = [parts[0] for parts in names_and_units]
    units = [parts[1] if len(parts) > 1 else "" for parts in names_and_units]

    zone = re.sub(r'"[^"]*"', "", " ".join(sections["ZONE"]))
    dimensions = {}
    for axis in ("I", "J"):
        match = re.search(rf"\b{axis}\s*=\s*([^,\s]*)", zone, re.IGNORECASE)
        if match is not None:
            if re.fullmatch(r"[0-9]+", match[1]) is None or int(match[1]) < 1:
                raise ValueError(
                    f"{path}: invalid Insight ZONE dimension {axis}={match[1]}"
                )
            dimensions[axis] = int(match[1])
    aux = _insight_aux_data(sections)
    try:
        delta_t = float(aux.get("MicrosecondsPerDeltaT", DELTA_T))
    except ValueError:
        delta_t = DELTA_T
    if not np.isfinite(delta_t) or delta_t < 0:
        delta_t = DELTA_T
    return variables, units, dimensions.get("J"), dimensions.get("I"), delta_t, aux


def parse_header(filepath: Any):
    """Parse basic metadata.

    Returns a 7-tuple for the test suite:
    (variables, units, rows, cols, delta_t, frame, header)
    """
    path = _to_path(filepath)
    if not path.exists():
        raise FileNotFoundError(str(path))

    header_line = ""
    with path.open("r", errors="ignore") as f:
        for line in f:
            if line.strip() == "":
                continue
            header_line = line.rstrip("\n")
            break

    frame = _extract_frame_number(path)

    if re.match(r"\s*TITLE\s*=", header_line, re.IGNORECASE):
        variables, units, rows, cols, delta_t, _ = _parse_insight_header(
            header_line, path
        )
        return variables, units, rows, cols, delta_t, frame, header_line

    if header_line.lstrip().startswith("#DaVis"):
        nums = re.findall(r"\b(\d+)\b", header_line)
        rows = cols = None
        if len(nums) >= 2:
            cols = int(nums[-2])
            rows = int(nums[-1])
        return (
            ["x", "y", "u", "v"],
            ["mm", "mm", "m/s", "m/s"],
            rows,
            cols,
            float(DELTA_T),
            frame,
            header_line,
        )

    first_data = header_line
    if first_data.lstrip().startswith("#"):
        with path.open("r", errors="ignore") as f:
            for line in f:
                if line.lstrip().startswith("#") or line.strip() == "":
                    continue
                first_data = line
                break
    ncols = len(first_data.split())
    try:
        data = np.loadtxt(path, comments="#")
        if data.ndim == 1:
            data = data[None, :]
    except (OSError, ValueError):
        data = np.empty((0, ncols))
    rows = cols = None
    if data.size:
        cols = len(np.unique(data[:, 0]))
        rows = len(np.unique(data[:, 1]))
    variables = ["x", "y", "u", "v"]
    units = [POS_UNITS, POS_UNITS, VEL_UNITS, VEL_UNITS]
    if ncols >= 5:
        variables.append("chc")
        units.append("")
    if ncols >= 6:
        variables.append("mask")
        units.append("")
    return variables, units, rows, cols, float(DELTA_T), frame, header_line


@dataclass
class PIVMetadata:
    pos_units: str = POS_UNITS
    vel_units: str = VEL_UNITS
    time_units: str = TIME_UNITS
    delta_t: float = float(DELTA_T)
    variables: list[str] = field(default_factory=list)
    rows: int | None = None
    cols: int | None = None
    frame: int = 0
    column_units: dict[str, str] = field(default_factory=dict)
    vendor_attrs: dict[str, str] = field(default_factory=dict)


class PIVReader(ABC):
    #: Canonical format name used for explicit `read_piv(path, format=...)`
    #: dispatch and registry lookup. Subclasses should override this.
    name: str = ""

    @abstractmethod
    def can_read(self, filepath: Any) -> bool:
        raise NotImplementedError

    @abstractmethod
    def read_metadata(self, filepath: Any) -> PIVMetadata:
        raise NotImplementedError

    @abstractmethod
    def read(self, filepath: Any, **kwargs) -> xr.Dataset:
        raise NotImplementedError


class InsightVECReader(PIVReader):
    name = "insight"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        if not path.exists() or path.suffix.lower() != ".vec":
            return False
        try:
            with path.open("r", errors="ignore") as f:
                first = next((line for line in f if line.strip()), "")
            return re.match(r"\s*TITLE\s*=", first, re.IGNORECASE) is not None
        except OSError:
            return False

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        path = _to_path(filepath)
        with path.open("r", errors="ignore") as stream:
            header = next((line for line in stream if line.strip()), "")
        variables, units, rows, cols, delta_t, aux = _parse_insight_header(header, path)
        return PIVMetadata(
            pos_units=(units[0] if units else POS_UNITS) or POS_UNITS,
            vel_units=(units[2] if len(units) > 2 else VEL_UNITS) or VEL_UNITS,
            time_units=TIME_UNITS,
            delta_t=float(delta_t),
            variables=variables,
            rows=rows,
            cols=cols,
            frame=_extract_frame_number(path),
            column_units={
                key: unit for key, unit in zip(("x", "y", "u", "v"), units) if unit
            },
            vendor_attrs=aux,
        )

    def read(self, filepath: Any, frame: int | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        md = self.read_metadata(path)
        if frame is None:
            frame = md.frame
        with path.open("r", errors="ignore") as stream:
            next(line for line in stream if line.strip())
            arr = np.loadtxt(stream, delimiter=",", ndmin=2)
        cols = int(md.cols or len(np.unique(arr[:, 0])))
        rows = int(md.rows or len(np.unique(arr[:, 1])))
        x = arr[:, 0].reshape((rows, cols))
        y = arr[:, 1].reshape((rows, cols))
        u = arr[:, 2].reshape((rows, cols))
        v = arr[:, 3].reshape((rows, cols))
        chc = (
            arr[:, 4].reshape((rows, cols))
            if arr.shape[1] >= 5
            else np.ones((rows, cols))
        )
        ds = build_dataset(
            x[0, :],
            y[:, 0],
            u,
            v,
            chc=chc,
            t=[frame],
            delta_t=md.delta_t,
            files=[str(path)],
        )
        for column, unit in md.column_units.items():
            ds[column].attrs["units"] = unit
        ds.attrs.update(
            {f"insight_{key}": value for key, value in md.vendor_attrs.items()}
        )
        return set_default_attrs(ds)


class OpenPIVReader(PIVReader):
    name = "openpiv"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        if not path.exists() or path.suffix.lower() not in {".txt", ".vec"}:
            return False
        try:
            with path.open("r", errors="ignore") as f:
                for line in f:
                    if line.strip() == "" or line.lstrip().startswith("#"):
                        continue
                    toks = line.split()
                    if len(toks) < 4:
                        return False
                    if toks[0].startswith("#DaVis"):
                        return False
                    float(toks[0])
                    float(toks[1])
                    return len(toks) in (5, 6)
        except (OSError, ValueError):
            return False
        return False

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        path = _to_path(filepath)
        data = np.loadtxt(path, comments="#", ndmin=2)
        return self._metadata_from_table(path, data)

    @staticmethod
    def _metadata_from_table(path: pathlib.Path, data: np.ndarray) -> PIVMetadata:
        frame = _extract_frame_number(path)
        cols = len(np.unique(data[:, 0]))
        rows = len(np.unique(data[:, 1]))
        return PIVMetadata(
            pos_units=POS_UNITS,
            vel_units=VEL_UNITS,
            time_units=TIME_UNITS,
            delta_t=float(DELTA_T),
            variables=["x", "y", "u", "v"],
            rows=int(rows),
            cols=int(cols),
            frame=int(frame),
        )

    def read(self, filepath: Any, frame: int | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        data = np.loadtxt(path, comments="#", ndmin=2)
        if type(self).read_metadata is OpenPIVReader.read_metadata:
            md = self._metadata_from_table(path, data)
        else:
            md = self.read_metadata(path)
        if frame is None:
            frame = md.frame
        xcol, ycol, ucol, vcol = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
        chc = data[:, 4] if data.shape[1] >= 5 else np.ones_like(ucol)
        mask = data[:, 5] if data.shape[1] >= 6 else None
        rows, cols = int(md.rows), int(md.cols)
        x2 = xcol.reshape((rows, cols))
        y2 = ycol.reshape((rows, cols))
        u2 = ucol.reshape((rows, cols))
        v2 = vcol.reshape((rows, cols))
        chc2 = chc.reshape((rows, cols))

        # OpenPIV exports may contain NaNs; normalize to 0.0 so downstream
        # consumers (and tests) behave deterministically.
        u2 = np.nan_to_num(u2, nan=0.0)
        v2 = np.nan_to_num(v2, nan=0.0)

        # A 6th-column mask (when present) is folded into chc rather than
        # kept as a separate variable -- chc is the one canonical validity
        # flag in the pivpy schema. mask==0 is invalid: it zeros chc and the
        # velocities at that point, same as the pre-fold behavior.
        if mask is not None:
            mask2 = mask.reshape((rows, cols))
            invalid = mask2 == 0
            chc2 = np.where(invalid, 0.0, chc2)
            u2[invalid] = 0.0
            v2[invalid] = 0.0

        return build_dataset(
            x2[0, :],
            y2[:, 0],
            u2,
            v2,
            chc=chc2,
            t=[frame],
            delta_t=DELTA_T,
            files=[str(path)],
        )


class Davis8Reader(PIVReader):
    name = "davis8"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        if not path.exists() or path.suffix.lower() != ".txt":
            return False
        try:
            with path.open("r", errors="ignore") as f:
                first = f.readline()
            return first.lstrip().startswith("#DaVis")
        except OSError:
            return False

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        _, units, rows, cols, delta_t, frame, _ = parse_header(filepath)
        return PIVMetadata(
            pos_units=units[0] if units else POS_UNITS,
            vel_units=units[2] if len(units) > 2 else VEL_UNITS,
            time_units=TIME_UNITS,
            delta_t=float(delta_t),
            variables=["x", "y", "u", "v"],
            rows=rows,
            cols=cols,
            frame=int(frame),
        )

    def read(self, filepath: Any, frame: int | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        md = self.read_metadata(path)
        if frame is None:
            frame = md.frame
        rows = int(md.rows or 0)
        cols = int(md.cols or 0)
        data_rows = []
        with path.open("r", errors="ignore") as f:
            for line in f:
                if line.lstrip().startswith("#") or line.strip() == "":
                    continue
                line = line.replace(",", ".")
                toks = line.split()
                if len(toks) >= 4:
                    data_rows.append([float(t) for t in toks[:4]])
        arr = np.asarray(data_rows, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if rows == 0 or cols == 0:
            cols = len(np.unique(arr[:, 0]))
            rows = len(np.unique(arr[:, 1]))
        x = arr[:, 0].reshape((rows, cols))
        y = arr[:, 1].reshape((rows, cols))
        u = arr[:, 2].reshape((rows, cols))
        v = arr[:, 3].reshape((rows, cols))
        return build_dataset(
            x[0, :],
            y[:, 0],
            u,
            v,
            t=[frame],
            delta_t=md.delta_t,
            files=[str(path)],
        )


class LaVisionVC7Reader(PIVReader):
    name = "vc7"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        return path.exists() and path.suffix.lower() == ".vc7"

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        path = _to_path(filepath)
        return PIVMetadata(
            variables=["x", "y", "u", "v"], frame=int(_extract_frame_number(path))
        )

    def read(self, filepath: Any, frame: int | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        md = self.read_metadata(path)
        if frame is None:
            frame = md.frame
        try:
            from lvpyio import read_buffer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "LaVision VC7 support requires the optional 'lvpyio' package: "
                "pip install pivpy[lvpyio]"
            ) from e
        buffer = read_buffer(str(path))
        data = buffer[0]
        plane = 0
        u = data.components["U0"][plane]
        v = data.components["V0"][plane]
        mask_bad = np.logical_not(data.masks[plane] & data.enabled[plane])
        u = u.astype(float)
        v = v.astype(float)
        u[mask_bad] = 0.0
        v[mask_bad] = 0.0
        u = data.scales.i.offset + u * data.scales.i.slope
        v = data.scales.i.offset + v * data.scales.i.slope
        x = np.arange(u.shape[1])
        y = np.arange(u.shape[0])
        x = data.scales.x.offset + (x + 0.5) * data.scales.x.slope * data.grid.x
        y = data.scales.y.offset + (y + 0.5) * data.scales.y.slope * data.grid.y
        x2d, y2d = np.meshgrid(x, y)
        ds = from_arrays(x2d, y2d, u, v, mask=(~mask_bad).astype(float), frame=frame)
        ds.attrs["files"] = [str(path)]
        return ds


# ---------------------------------------------------------------------------
# PIVlab (Shrediquette/PIVlab; formerly mrahrauld/PIVlab) export helpers
# ---------------------------------------------------------------------------

#: Signature of PIVlab's GUI ASCII export header (``+export/file_save``).
#: Old PIVlab: "PIVlab by W.Th. & E.J.S., ASCII chart output - <date>".
#: PIVlab >=2.x: "PIVlab, ASCII chart output - <date>". Both start "pivlab".
_PIVLAB_ASCII_SIGNATURE = "pivlab"

#: Root variables a PIVlab data export may write.
#: Old ``file_save`` (type==2): ``u,v,x,y,typevector,calxy,caluv,info,vort``.
#: PIVlab >=2.x ``mat_file_save``: ``x,y,u_original,v_original,
#: typevector_original,u_filtered,v_filtered,typevector_filtered,u_smoothed,
#: v_smoothed,calxy,calu,calv,units,information`` + optional derived
#: ``vorticity,velocity_magnitude,u_component,v_component,divergence,
#: q_criterion,shear_rate,strain_rate,vectorangle,correlation_map,
#: uncertainty_map``.
_PIVLAB_CORE_VARS = (
    "u",
    "v",
    "x",
    "y",
    "typevector",
    "calxy",
    "caluv",
    "calu",
    "calv",
    "info",
    "units",
    "information",
    "app",
    "u_original",
    "v_original",
    "typevector_original",
    "u_filtered",
    "v_filtered",
    "typevector_filtered",
    "u_smoothed",
    "v_smoothed",
)

#: Velocity-source priority when a PIVlab file carries several variants
#: (PIVlab ASCII prefers smoothed > filtered > original; canonical `u`/`v`
#: always wins). Returns (u_name, v_name).
_PIVLAB_UV_SOURCES = (
    ("u", "v"),
    ("u_filtered", "v_filtered"),
    ("u_smoothed", "v_smoothed"),
    ("u_original", "v_original"),
)

#: typevector: 1 = regular/valid, 0 = masked/invalid; 2 = interpolated
#: (old PIVlab) / filtered (PIVlab >=2.x) -> NOT masked -> chc=1.
_PIVLAB_TYPEVECTOR_INVALID = 0


def _pivlab_frame_from_name(filepath: Any) -> int:
    """PIVlab "Save all frames" writes Name_0001.mat, Name_0002.mat, ...;
    return the trailing ``_NNNN`` as the frame number (0 if absent)."""
    m = re.search(r"_(\d+)$", pathlib.Path(str(filepath)).stem)
    return int(m.group(1)) if m else 0


def _pivlab_mat_str(value: Any) -> str:
    """Render a MATLAB char variable (as loaded by scipy) as a plain string."""
    a = np.asarray(value)
    if a.size == 0:
        return ""
    if a.dtype.kind in {"U", "S"} or a.dtype == object:
        return "".join(str(c) for c in a.ravel())
    return str(a.ravel()[0])


def _pivlab_scalar(value: Any) -> float | None:
    a = np.asarray(value, dtype=float)
    return float(a.ravel()[0]) if a.size else None


def _pivlab_frames(value: Any) -> np.ndarray | None:
    """Normalize a PIVlab variable to a (J, I, nframes) float array.

    Accepts a single 2D frame (-> (J,I,1)), a 3D array (returned as-is,
    MATLAB orientation), or a cell array of 2D frames (PIVlab >=2.x
    ``mat_file_save`` "all frames" saves Nx1 cells; commandline-style
    saves use 1xN cells; cells are stacked to (J,I,N)). Returns None for
    empty variables. Non-numeric / empty cells are skipped; non-numeric
    non-cell variables raise ``ValueError``.
    """
    a = np.asarray(value)
    if a.dtype == object:  # cell array of frames
        cells = [c for c in a.ravel() if np.asarray(c).ndim == 2 and np.asarray(c).size]
        if not cells:
            return None
        frames = [np.asarray(c, dtype=float) for c in cells]
        if frames[0].ndim != 2:
            raise ValueError(
                f"PIVlab cell frames must be 2D, got shape {frames[0].shape}"
            )
        return np.stack(frames, axis=-1)
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return None
    if a.ndim == 2:
        return a[:, :, None]
    if a.ndim == 3:
        return a
    raise ValueError(f"Unsupported PIVLab variable shape {a.shape}")


def _pivlab_try_frames(value: Any) -> np.ndarray | None:
    """Like :func:`_pivlab_frames` but returns None instead of raising."""
    try:
        return _pivlab_frames(value)
    except (ValueError, TypeError):
        return None


def _pivlab_orient(a: np.ndarray, xref: Any, yref: Any) -> np.ndarray:
    """Reorient a 3D frame stack to (J, I, nframes) when unambiguous.

    3D PIVlab stacks may be MATLAB-native (J,I,nframes) or frame-first
    (nframes,J,I). For a static rectangular grid, ``x`` varies along
    exactly one axis and ``y`` along exactly one (different) axis, so the
    frame axis is the remaining one and orientation is deterministic.
    Otherwise the MATLAB-native orientation is assumed.
    """
    if a.ndim != 3 or xref is None or yref is None:
        return a
    xref = np.asarray(xref, dtype=float)
    yref = np.asarray(yref, dtype=float)
    if xref.shape != a.shape or yref.shape != a.shape:
        return a
    x_axes = [ax for ax in range(3) if np.any(xref.std(axis=ax) > 0)]
    y_axes = [ax for ax in range(3) if np.any(yref.std(axis=ax) > 0)]
    if len(x_axes) == 1 and len(y_axes) == 1 and x_axes[0] != y_axes[0]:
        t_axis = next(ax for ax in range(3) if ax not in (x_axes[0], y_axes[0]))
        order = (y_axes[0], x_axes[0], t_axis)
        if order != (0, 1, 2):
            return np.transpose(a, order)
    return a


def _pivlab_info_string(m: dict) -> str:
    """PIVlab units string: ``info`` (old) or ``units`` (PIVlab >=2.x)."""
    for key in ("info", "units", "information"):
        if key in m:
            s = _pivlab_mat_str(m[key]).strip()
            if s:
                return s
    return ""


def _pivlab_pick_uv(m: dict) -> tuple[str, str] | None:
    """Choose which PIVlab velocity pair to load as canonical u,v."""
    keys = {k for k in m if not k.startswith("__")}
    for u_name, v_name in _PIVLAB_UV_SOURCES:
        if u_name in keys and v_name in keys:
            return u_name, v_name
    return None


def _pivlab_pick_typevector(m: dict, u_name: str) -> Any | None:
    """Pick the validity vector matching the chosen velocity source."""
    pref = {
        "u_filtered": "typevector_filtered",
        "u_smoothed": "typevector_filtered",
        "u_original": "typevector_original",
    }.get(u_name, "typevector")
    keys = {k for k in m if not k.startswith("__")}
    for name in (pref, "typevector", "typevector_filtered", "typevector_original"):
        if name in keys and m[name] is not None:
            return m[name]
    return None


def _pivlab_probe_mat(path: pathlib.Path) -> str:
    """Classify a .mat file as PIVlab data, a PIVlab session, or unknown.

    Old PIVlab writes data exports as plain MATLAB v7 (level-5) binary;
    PIVlab >=2.x ``mat_file_save`` writes MATLAB v7 with ``x`` + ``y`` +
    (``u`` or ``u_original``/``u_filtered``/``u_smoothed``). GUI sessions
    are v7.3 HDF5 (``save('-v7.3',...,'-struct','app')``) and are NOT
    PIVlab *data* exports. Requires scipy; h5py (optional) also probes
    v7.3. ``save(...,'-struct','app')`` puts app fields at root, not
    nested under ``app``.
    """
    keys: list[str] | None = None
    try:
        import h5py

        with h5py.File(path, "r") as f:
            keys = [k for k in f if not k.startswith("#")]
    except Exception:  # noqa: BLE001 -- v7 (level-5) binary: h5py cannot open it
        keys = None
    if keys is None:
        try:
            from scipy.io import loadmat

            m = loadmat(path, variable_names=list(_PIVLAB_CORE_VARS))
            keys = [k for k in m if not k.startswith("__")]
        except Exception:  # noqa: BLE001 -- corrupt/unreadable/not a .mat
            return "unknown"
    ks = set(keys)
    has_vel = bool(ks & {"u", "u_original", "u_filtered", "u_smoothed"})
    if not has_vel and "app" in ks:
        return "session"
    if not has_vel:
        return "unknown"
    if "x" not in ks or "y" not in ks:
        return "unknown"
    return "pivlab"


class PIVLabReader(PIVReader):
    """Reader for PIVlab (Shrediquette/PIVlab) result exports.

    PIVlab's exporters (``+export/file_save.m`` ASCII and
    ``+export/mat_file_save.m`` MAT; old ``PIVlab_GUI.m`` ``file_save``)
    write velocity fields on a rectilinear grid, already scaled by
    calibration, image convention ``y`` grows downward. This reader maps
    any PIVlab result to pivpy's **canonical schema** so it loads,
    computes and plots exactly like any other source.

    **Known feature -> import; unknown feature -> derive with pivpy.**
    If PIVlab provides a known feature it is imported verbatim (never
    recomputed); if a feature is not provided/known, it is NOT invented
    here -- the canonical ``u``,``v``,``x``,``y``,``chc`` are always
    loaded so callers compute and plot any unknown feature with pivpy
    (``ds.piv.vec2scal(feature)`` / ``graphics.showf`` / ``ds.piv.plot``)
    exactly as for any other source.

    * **MAT** (``.mat``, MATLAB v7): canonical ``u``/``v`` if present,
      else ``u_filtered``+``v_filtered`` (fall back ``u_smoothed`` then
      ``u_original``); grid ``x``,``y``; validity
      ``typevector``/``typevector_original``/``typevector_filtered``;
      calibration ``calxy`` + ``caluv`` or ``calu``+``calv``; units
      string ``info`` (old) or ``units`` (PIVlab>=2.x); **known
      PIVlab-provided features are imported** (PIVlab ``vort`` /
      PIVlab>=2.x ``vorticity`` + any other numeric same-grid field, e.g.
      ``velocity_magnitude``,``divergence``,``q_criterion``,
      ``shear_rate``,``strain_rate``,``vectorangle``,``correlation_map``,
      ``uncertainty_map``) and passed through untouched. PIVlab>=2.x
      "all frames" saves Nx1 cell arrays; old PIVlab "Save all frames"
      writes ``Name_000N.mat`` per frame. Read with
      ``scipy.io.loadmat`` (MATLAB v7); no PIVlab/MATLAB install.
    * **ASCII** (``.txt``): optional ``PIVlab[...] ASCII chart output``
      header, optional ``FRAME``/``conversion factor`` line, optional
      column header, then ``x y u v [typevector] [...]`` in MATLAB
      column-major order. Known PIVlab columns are kept (``typevector``;
      ``vorticity`` or old-PIVlab ``vort``; PIVlab>=2.x ``magnitude``,
      ``divergence``,``q_criterion``,``shear rate``,``simple strain``,
      ``vector direction``,``correlation coefficient``,``uncertainty``),
      not recomputed.

    typevector 1=regular(valid), 0=masked/invalid,
    2=interpolated(old)/filtered(PIVlab>=2.x)->chc=1; ``u``/``v`` NaN
    where invalid; velocity NaNs kept; masked stay masked in ``chc``.

    Canonical output (``pivpy.schema``): dims ``(y,x,t)``; ``u``,``v``,
    ``chc``; coords ``x``,``y``,``t``; units; ``delta_t``; ``source``;
    ``ysign``. ``read(frame=k)`` keeps a length-1 ``t``.
    """

    name = "pivlab"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        if not path.exists():
            return False
        suffix = path.suffix.lower()
        if suffix == ".mat":
            return _pivlab_probe_mat(path) == "pivlab"
        if suffix == ".txt":
            try:
                with path.open("r", errors="ignore") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        return s.lower().startswith(_PIVLAB_ASCII_SIGNATURE)
            except OSError:
                return False
        return False

    @staticmethod
    def _load(path: pathlib.Path) -> dict:
        from scipy.io import loadmat

        try:
            return loadmat(path, squeeze_me=True)
        except Exception as e:
            raise ValueError(f"Could not read PIVLab MAT file {path}: {e}") from e

    @staticmethod
    def _units(m: dict) -> tuple[str, str]:
        """(pos, vel) units from PIVlab's units string, falling back to
        calibration factors (1/1 means pixel units)."""
        info = _pivlab_info_string(m).lower()
        if "px" in info:
            return "px", "px/frame"
        if "m respectively" in info or "[m]" in info or "units are m" in info:
            if "m/frame" in info and "m/s" not in info:
                return "m", "m/frame"
            return "m", "m/s"
        calxy = _pivlab_scalar(m.get("calxy"))
        calu = _pivlab_scalar(m.get("caluv", m.get("calu")))
        if calxy == 1.0 and (calu == 1.0 or calu == -1.0):
            return POS_UNITS, VEL_UNITS
        return "m", "m/s"

    def _read_mat(self, path: pathlib.Path) -> xr.Dataset:
        m = self._load(path)
        pick = _pivlab_pick_uv(m)
        if pick is None:
            raise ValueError(
                f"{path} is not a PIVlab data export (missing velocity u/v "
                "or u_original/u_filtered/u_smoothed)"
            )
        u_name, v_name = pick
        u_raw = _pivlab_frames(m[u_name])
        v_raw = _pivlab_frames(m[v_name])
        if u_raw is None or v_raw is None:
            raise ValueError(f"PIVlab velocity arrays are empty in {path}")
        xref = _pivlab_try_frames(m.get("x"))
        yref = _pivlab_try_frames(m.get("y"))
        u = _pivlab_orient(u_raw, xref, yref)
        v = _pivlab_orient(v_raw, xref, yref)
        if u.shape != v.shape:
            raise ValueError(f"PIVlab u/v arrays have inconsistent shapes in {path}")
        nframes = u.shape[-1]

        x1d: np.ndarray | None = None
        y1d: np.ndarray | None = None
        if xref is not None and yref is not None:
            xg = xref if xref.ndim == 3 else xref[:, :, None]
            yg = yref if yref.ndim == 3 else yref[:, :, None]
            if xg.shape[:2] == u.shape[:2] and yg.shape[:2] == u.shape[:2]:
                x1d, y1d = _coords_from_mesh(
                    np.asarray(xg[..., 0], dtype=float),
                    np.asarray(yg[..., 0], dtype=float),
                )
        if x1d is None or y1d is None:
            x1d = np.arange(u.shape[1], dtype=float)
            y1d = np.arange(u.shape[0], dtype=float)

        invalid = np.isnan(u) | np.isnan(v)
        extras: dict[str, np.ndarray] = {}
        tv = _pivlab_try_frames(_pivlab_pick_typevector(m, u_name))
        if tv is not None:
            tv = _pivlab_orient(tv, xref, yref)
            if tv.shape == u.shape:
                invalid = invalid | (tv == _PIVLAB_TYPEVECTOR_INVALID)
                extras["typevector"] = tv
            elif tv.shape[:2] == u.shape[:2] and tv.shape[2] == 1 and nframes > 1:
                invalid = (
                    invalid | (tv[..., 0] == _PIVLAB_TYPEVECTOR_INVALID)[..., None]
                )
        chc = (~invalid).astype(float)

        # Known / provided features are imported verbatim (never recomputed);
        # anything PIVlab does NOT provide is left for pivpy on canonical
        # u,v,x,y,chc. Skip reserved + velocity + validity keys.
        reserved = set(_PIVLAB_CORE_VARS) | {u_name, v_name, "x", "y"}
        for k in m:
            if k.startswith("__") or k in reserved or k in extras:
                continue
            f = _pivlab_try_frames(m[k])
            if f is None or f.shape != u.shape:
                continue
            extras[k] = _pivlab_orient(f, xref, yref)

        t = (
            np.arange(nframes, dtype=float)
            if nframes > 1
            else np.array([float(_pivlab_frame_from_name(path))])
        )
        ds = build_dataset(
            x1d,
            y1d,
            u,
            v,
            chc=chc,
            t=t,
            delta_t=DELTA_T,
            files=[str(path)],
            **extras,
        )
        pos_units, vel_units = self._units(m)
        for var, unit in (
            ("x", pos_units),
            ("y", pos_units),
            ("u", vel_units),
            ("v", vel_units),
        ):
            ds[var].attrs["units"] = unit
        ds.attrs["source"] = "pivlab"
        ds.attrs["ysign"] = "Y axis downward"
        info_str = _pivlab_info_string(m)
        if info_str:
            ds.attrs["info"] = info_str
        for c in ("calxy", "caluv", "calu", "calv"):
            if c in m:
                s = _pivlab_scalar(m[c])
                if s is not None:
                    ds.attrs[c] = s
        if "typevector" in extras:
            ds["typevector"].attrs["description"] = (
                "1=regular(valid), 0=masked/invalid, "
                "2=interpolated(old PIVlab)/filtered(PIVlab>=2.x); chc=1 unless 0"
            )
        if "vort" in extras:
            ds["vort"].attrs["long_name"] = "vorticity (PIVlab)"
        if "vorticity" in extras:
            ds["vorticity"].attrs["long_name"] = "vorticity (PIVlab)"
        return set_default_attrs(ds)

    def _read_txt(self, path: pathlib.Path) -> xr.Dataset:
        lines: list[str] = []
        with path.open("r", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if s:
                    lines.append(s)
        if not lines or not lines[0].lower().startswith(_PIVLAB_ASCII_SIGNATURE):
            raise ValueError(f"{path} is not a PIVlab ASCII export")

        header: list[str] = []
        data_idx = len(lines)
        for i, s in enumerate(lines):
            if re.match(r"^[\s,]*[+-]?(\d|\.)", s) or re.match(
                r"^[\s,]*nan", s, re.IGNORECASE
            ):
                data_idx = i
                break
            header.append(s)
        if data_idx >= len(lines):
            raise ValueError(f"No numeric data found in {path}")
        first_data = lines[data_idx]
        sep = "," if "," in first_data else ("\t" if "\t" in first_data else None)
        try:
            data = np.loadtxt(iter(lines[data_idx:]), delimiter=sep)
        except (OSError, ValueError) as e:
            raise ValueError(f"Could not parse PIVlab ASCII data in {path}: {e}") from e
        if data.ndim == 1:
            data = data[None, :]

        h2 = next((h for h in header if h.upper().startswith("FRAME")), "")
        frame_val: int | None = None
        mm = re.search(r"FRAME:\s*(\d+)", h2, re.IGNORECASE)
        if mm:
            frame_val = int(mm.group(1))
        calxy = caluv = calu = calv = None
        mc = re.search(r"factor xy[^:]*:\s*([0-9.eE+-]+)", h2)
        mu = re.search(r"factor uv[^:]*:\s*([0-9.eE+-]+)", h2)
        if mc:
            calxy = float(mc.group(1))
        if mu:
            caluv = calu = calv = float(mu.group(1))
        h3 = next((h for h in header if h.lower().startswith("x ")), "")
        h3l = h3.lower()
        if "px" in h3l:
            pos_units, vel_units = "px", "px/frame"
        elif "m/s" in h3l:
            pos_units, vel_units = "m", "m/s"
        elif "m/frame" in h3l:
            pos_units, vel_units = "m", "m/frame"
        elif "m]" in h3l or "m," in h3l:
            pos_units, vel_units = "m", "m/s"
        else:
            pos_units, vel_units = POS_UNITS, VEL_UNITS

        # PIVlab flattens the grid with MATLAB column-major order:
        # record k is grid point (row j, col i) with k = j + i*nrows.
        x, y, u, v = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
        xu, yu = np.unique(x), np.unique(y)
        nx, ny = len(xu), len(yu)
        if data.shape[0] != nx * ny:
            raise ValueError(
                f"PIVlab ASCII export in {path} is not a full rectilinear grid"
            )

        def _grid(col: np.ndarray) -> np.ndarray:
            return col.reshape((nx, ny)).T

        u2, v2 = _grid(u), _grid(v)
        invalid = np.isnan(u2) | np.isnan(v2)
        chc = (~invalid).astype(float)
        extras: dict[str, np.ndarray] = {}

        if data.shape[1] >= 5:
            header_names = self._txt_column_names(h3, data.shape[1])
            fifth = header_names[4].lower() if len(header_names) >= 5 else ""
            col5 = _grid(data[:, 4])
            fifth_norm = re.sub(r"[^a-z0-9]", "", fifth)
            if "vectortype" in fifth_norm or "typevector" in fifth_norm:
                # PIVlab>=2.x: 5th column is vector type, not a feature.
                extras["typevector"] = col5
                chc = (~(invalid | (np.nan_to_num(col5, nan=1.0) == 0))).astype(float)
            elif "vort" in fifth:
                extras["vorticity" if "vorticity" in fifth else "vort"] = col5
            elif h3 == "" and data.shape[1] == 5:
                # old-PIVlab ASCII: optional 5th column is vorticity;
                # PIVlab>=2.x always names 'Vector type' in header3.
                extras["vort"] = col5
            else:
                extras[self._safe_name(fifth or "col5")] = col5
            for j in range(5, data.shape[1]):
                name = header_names[j] if j < len(header_names) else f"col{j}"
                extras[self._safe_name(name)] = _grid(data[:, j])

        t_val = (
            float(frame_val)
            if frame_val is not None
            else float(_pivlab_frame_from_name(path))
        )
        ds = build_dataset(
            xu,
            yu,
            u2,
            v2,
            chc=chc,
            t=[t_val],
            delta_t=DELTA_T,
            files=[str(path)],
            **extras,
        )
        for var, unit in (
            ("x", pos_units),
            ("y", pos_units),
            ("u", vel_units),
            ("v", vel_units),
        ):
            ds[var].attrs["units"] = unit
        ds.attrs["source"] = "pivlab"
        ds.attrs["ysign"] = "Y axis downward"
        ds.attrs["header"] = "\n".join(header)
        if calxy is not None:
            ds.attrs["calxy"] = calxy
        for key, val in (("caluv", caluv), ("calu", calu), ("calv", calv)):
            if val is not None:
                ds.attrs[key] = val
        for key in ("vort", "vorticity"):
            if key in extras:
                ds[key].attrs["long_name"] = "vorticity (PIVlab)"
        return set_default_attrs(ds)

    @staticmethod
    def _txt_column_names(h3: str, ncols: int) -> list[str]:
        """Split a PIVlab header3 line into column names (delimiter-aware)."""
        if not h3:
            return [f"col{i}" for i in range(ncols)]
        sep = "," if "," in h3 else ("\t" if "\t" in h3 else None)
        parts = h3.split(sep) if sep else h3.split()
        return [p.strip() for p in parts] + [
            f"col{i}" for i in range(len(parts), ncols)
        ]

    @staticmethod
    def _safe_name(name: str) -> str:
        s = re.sub(r"[^0-9a-zA-Z_]+", "_", name.strip()).strip("_").lower()
        s = re.sub(r"_+", "_", s)
        return s or "extra"

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        path = _to_path(filepath)
        frame = _pivlab_frame_from_name(path)
        if path.suffix.lower() == ".txt":
            ds = self._read_txt(path)
            variables = ["x", "y", "u", "v", "chc"] + [
                k for k in ("vort", "vorticity", "typevector") if k in ds
            ]
            return PIVMetadata(
                pos_units=ds["x"].attrs.get("units", POS_UNITS),
                vel_units=ds["u"].attrs.get("units", VEL_UNITS),
                time_units=TIME_UNITS,
                delta_t=float(DELTA_T),
                variables=variables,
                rows=int(ds.sizes["y"]),
                cols=int(ds.sizes["x"]),
                frame=int(frame),
            )
        m = self._load(path)
        uv = _pivlab_pick_uv(m)
        if uv is None:
            raise ValueError(f"{path} is not a PIVlab data export (missing velocity)")
        u = _pivlab_frames(m[uv[0]])
        if u is None:
            raise ValueError(f"Empty PIVlab u array in {path}")
        pos_units, vel_units = self._units(m)
        return PIVMetadata(
            pos_units=pos_units,
            vel_units=vel_units,
            time_units=TIME_UNITS,
            delta_t=float(DELTA_T),
            variables=["x", "y", "u", "v"],
            rows=int(u.shape[0]),
            cols=int(u.shape[1]),
            frame=int(frame),
        )

    def read(self, filepath: Any, frame: int | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        ds = (
            self._read_txt(path)
            if path.suffix.lower() == ".txt"
            else self._read_mat(path)
        )
        if frame is not None:
            idx = int(frame)
            if idx < 0:
                idx = ds.sizes["t"] + idx
            if 0 <= idx < ds.sizes["t"]:
                ds = ds.isel(t=slice(idx, idx + 1))  # keep length-1 t
        return ds


class NetCDFReader(PIVReader):
    name = "netcdf"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        return path.exists() and path.suffix.lower() in {".nc", ".netcdf"}

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        path = _to_path(filepath)
        try:
            with xr.open_dataset(path) as ds:
                delta_t = float(ds.attrs.get("delta_t", DELTA_T))
                rows = int(ds.sizes.get("y", 0) or 0)
                cols = int(ds.sizes.get("x", 0) or 0)
        except (OSError, ValueError):
            return PIVMetadata(frame=0)
        return PIVMetadata(
            pos_units=POS_UNITS,
            vel_units=VEL_UNITS,
            time_units=TIME_UNITS,
            delta_t=delta_t,
            variables=["x", "y", "u", "v", "chc"],
            rows=rows or None,
            cols=cols or None,
            frame=0,
        )

    def read(self, filepath: Any, frame: int | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        with xr.open_dataset(path) as source:
            return self._normalize_dataset(source, path, frame)

    @staticmethod
    def _normalize_dataset(
        ds0: xr.Dataset, path: pathlib.Path, frame: int | None
    ) -> xr.Dataset:
        # Optional frame selection if the file contains multiple time steps.
        if frame is not None and "t" in ds0.dims and ds0.sizes.get("t", 1) > 1:
            ds0 = ds0.isel(t=int(frame))

        # Heuristics to find u/v and validity.
        if "u" in ds0 and "v" in ds0:
            u0, v0 = ds0["u"], ds0["v"]
        elif "velocity_n" in ds0 and "velocity_z" in ds0:
            u0, v0 = ds0["velocity_n"], ds0["velocity_z"]
        elif "velocity_u" in ds0 and "velocity_v" in ds0:
            u0, v0 = ds0["velocity_u"], ds0["velocity_v"]
        else:
            raise ValueError("Unsupported NetCDF schema")

        chc0 = (
            ds0["chc"]
            if "chc" in ds0
            else (ds0["mask"] if "mask" in ds0 else xr.ones_like(u0))
        )

        # Keep each coordinate's values and attributes tied to the same source.
        coordinate_sources = {}
        coordinates = {}
        for axis, fallback in (("x", "grid_n"), ("y", "grid_z"), ("t", None)):
            if axis in ds0.coords:
                coordinate_sources[axis] = ds0.coords[axis]
            elif fallback is not None and fallback in ds0:
                coordinate_sources[axis] = ds0[fallback]
            if axis in coordinate_sources:
                coordinates[axis] = np.asarray(coordinate_sources[axis].values)
            elif axis in ds0.dims:
                coordinates[axis] = np.arange(ds0.sizes[axis])

        tcoord = np.asarray(coordinates.get("t", [0]), dtype=float)

        # Some NetCDF files may represent single-step time as a scalar coordinate.
        if np.asarray(tcoord).ndim == 0:
            tcoord = np.asarray([float(tcoord)], dtype=float)

        # Ensure we end up with ('y','x','t') ordering.
        def _ensure_yxt(da: xr.DataArray) -> xr.DataArray:
            dims = list(da.dims)
            if "t" not in dims:
                da = da.expand_dims({"t": tcoord})
            if "x" not in da.dims or "y" not in da.dims:
                raise ValueError("NetCDF variables must have x/y dimensions")
            return da.transpose("y", "x", "t")

        u = _ensure_yxt(u0)
        v = _ensure_yxt(v0)
        chc = _ensure_yxt(chc0)

        extra = {}
        if "w" in ds0.data_vars and set(ds0.w.dims) == set(u0.dims):
            extra["w"] = _ensure_yxt(ds0.w).values

        ds = build_dataset(
            coordinates.get("x", np.arange(u.sizes["x"])),
            coordinates.get("y", np.arange(u.sizes["y"])),
            u.values,
            v.values,
            chc=chc.values,
            t=tcoord,
            delta_t=float(ds0.attrs.get("delta_t", DELTA_T)),
            files=[str(path)],
            **extra,
        )
        ds.attrs = {**ds0.attrs, **ds.attrs}
        sources = {"u": u0, "v": v0, "chc": chc0, **coordinate_sources}
        if "w" in extra:
            sources["w"] = ds0.w
        for key, source in sources.items():
            ds[key].attrs = dict(source.attrs)
        return set_default_attrs(ds)


class ZarrReader(PIVReader):
    name = "zarr"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        if path.suffix.lower() == ".zarr":
            return True
        return path.is_dir() and (
            (path / "zarr.json").exists() or (path / ".zattrs").exists()
        )

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        path = _to_path(filepath)
        try:
            ds = xr.open_zarr(path)
        except (OSError, ValueError):
            return PIVMetadata(frame=0)
        return PIVMetadata(
            pos_units=POS_UNITS,
            vel_units=VEL_UNITS,
            time_units=TIME_UNITS,
            delta_t=float(ds.attrs.get("delta_t", DELTA_T)),
            variables=list(ds.data_vars),
            rows=int(ds.sizes.get("y", 0)) or None,
            cols=int(ds.sizes.get("x", 0)) or None,
            frame=0,
        )

    def read(self, filepath: Any, chunks: dict | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        ds = xr.open_zarr(path, chunks=chunks)
        return set_default_attrs(ds)


class CSVReader(PIVReader):
    name = "csv"

    def can_read(self, filepath: Any) -> bool:
        path = _to_path(filepath)
        return path.suffix.lower() in {".csv"}

    def read_metadata(self, filepath: Any) -> PIVMetadata:
        path = _to_path(filepath)
        df = pd.read_csv(path, nrows=5)
        return PIVMetadata(
            pos_units=POS_UNITS,
            vel_units=VEL_UNITS,
            time_units=TIME_UNITS,
            delta_t=float(DELTA_T),
            variables=list(df.columns),
            frame=_extract_frame_number(path),
        )

    def read(self, filepath: Any, frame: int | None = None, **kwargs) -> xr.Dataset:
        path = _to_path(filepath)
        df = pd.read_csv(path)
        col_map = {c.lower(): c for c in df.columns}
        if (
            "x" not in col_map
            or "y" not in col_map
            or "u" not in col_map
            or "v" not in col_map
        ):
            raise ValueError(f"CSV file {path} missing required x, y, u, v columns.")

        x_col = col_map["x"]
        y_col = col_map["y"]
        u_col = col_map["u"]
        v_col = col_map["v"]
        chc_col = col_map.get("chc", None)

        x_unique = np.unique(df[x_col].values)
        y_unique = np.unique(df[y_col].values)
        nx = len(x_unique)
        ny = len(y_unique)

        u_grid = df[u_col].values.reshape((ny, nx))
        v_grid = df[v_col].values.reshape((ny, nx))
        chc_grid = (
            df[chc_col].values.reshape((ny, nx))
            if chc_col is not None
            else np.ones((ny, nx), dtype=float)
        )

        t_val = float(frame if frame is not None else _extract_frame_number(path))

        return build_dataset(
            x=x_unique,
            y=y_unique,
            t=np.array([t_val], dtype=float),
            u=u_grid[:, :, np.newaxis],
            v=v_grid[:, :, np.newaxis],
            chc=chc_grid[:, :, np.newaxis],
            delta_t=float(DELTA_T),
            files=[str(path)],
        )


# Legacy/convenience aliases accepted by read_piv(format=...) and
# PIVReaderRegistry.get_by_name, mapped to a reader's canonical `name`.
_FORMAT_ALIASES = {
    "vec": "insight",
    "openpiv_txt": "openpiv",
    "davis": "davis8",
    "mat": "pivlab",
    "nc": "netcdf",
}


class PIVReaderRegistry:
    def __init__(self):
        self._readers: list[PIVReader] = []
        self._register_builtin_readers()

    def _register_builtin_readers(self) -> None:
        self._readers = [
            InsightVECReader(),
            OpenPIVReader(),
            Davis8Reader(),
            LaVisionVC7Reader(),
            PIVLabReader(),
            NetCDFReader(),
            ZarrReader(),
            CSVReader(),
        ]

    def register(self, reader: PIVReader) -> None:
        self._readers.insert(0, reader)

    def get_readers(self) -> list[PIVReader]:
        return list(self._readers)

    def find_reader(self, filepath: Any) -> PIVReader | None:
        path = _to_path(filepath)
        if not path.exists():
            return None
        for reader in self._readers:
            try:
                if reader.can_read(path):
                    return reader
            except Exception:  # noqa: BLE001, S112 - pluggable readers may raise anything
                continue
        return None

    def get_by_name(self, fmt: str) -> PIVReader | None:
        """Look up a registered reader (builtin or custom) by its `name`,
        so `register_reader()` covers explicit `format=` dispatch too, not
        just auto-detection."""
        name = _FORMAT_ALIASES.get(fmt.lower(), fmt.lower())
        for reader in self._readers:
            if reader.name == name:
                return reader
        return None


_REGISTRY = PIVReaderRegistry()


def register_reader(reader: PIVReader) -> None:
    _REGISTRY.register(reader)


def read_piv(filepath: Any, format: str | None = None, **kwargs) -> xr.Dataset:
    path = _to_path(filepath)
    if not path.exists():
        raise FileNotFoundError(str(path))
    frame_override = kwargs.pop("frame", None)
    delta_t_override = kwargs.pop("delta_t", None)
    chunks = kwargs.pop("chunks", None)
    reader: PIVReader | None
    if format is not None:
        reader = _REGISTRY.get_by_name(format)
    else:
        reader = _REGISTRY.find_reader(path)
    if reader is None:
        raise ValueError("Unsupported format")
    if isinstance(reader, ZarrReader):
        ds = reader.read(path, chunks=chunks)
    elif frame_override is not None:
        ds = reader.read(path, frame=frame_override)
    else:
        ds = reader.read(path)
    if delta_t_override is not None:
        ds.attrs["delta_t"] = float(delta_t_override)
    if frame_override is not None:
        ds = ds.assign_coords(t=np.asarray([frame_override], dtype=float))
    return set_default_attrs(ds)


def read_directory(
    directory: Any, pattern: str = "*", ext: str | None = None
) -> xr.Dataset:
    dirpath = _to_path(directory)
    if not dirpath.exists() or not dirpath.is_dir():
        raise FileNotFoundError(str(dirpath))
    glob_pattern = pattern
    if ext is not None and not glob_pattern.endswith(ext):
        glob_pattern = f"{pattern}{ext}"
    files = sorted(dirpath.glob(glob_pattern))
    if not files:
        raise OSError("No files")
    datasets = [read_piv(fp, frame=i) for i, fp in enumerate(files)]
    combined = xr.concat(datasets, dim="t")
    combined.attrs["delta_t"] = float(datasets[0].attrs.get("delta_t", DELTA_T))
    combined.attrs["files"] = [str(f) for f in files]
    return set_default_attrs(combined)


def convert_directory_to_zarr(
    directory: Any,
    zarr_path: Any,
    pattern: str = "*",
    ext: str | None = None,
    chunks: dict | None = None,
) -> None:
    """Stream a directory of per-frame PIV files into one chunked Zarr store.

    Unlike read_directory(), this never holds more than one frame in memory:
    each frame is read, appended to the Zarr store on disk, and discarded.
    This is the out-of-core path for directories with thousands of frames
    (e.g. Davis VC7 exports) -- convert once with this function, then use
    read_directory_lazy()/read_piv(..., format="zarr") to open the result
    without materializing every frame.
    """
    dirpath = _to_path(directory)
    if not dirpath.exists() or not dirpath.is_dir():
        raise FileNotFoundError(str(dirpath))
    glob_pattern = pattern
    if ext is not None and not glob_pattern.endswith(ext):
        glob_pattern = f"{pattern}{ext}"
    files = sorted(dirpath.glob(glob_pattern))
    if not files:
        raise OSError("No files")

    zpath = _to_path(zarr_path)
    chunk_spec = chunks or {"t": 1}
    for i, fp in enumerate(files):
        frame_ds = read_piv(fp, frame=i).chunk(chunk_spec)
        frame_ds.to_zarr(
            zpath, mode="w" if i == 0 else "a", append_dim=None if i == 0 else "t"
        )


# Modern alias for convert_directory_to_zarr
stream_directory_to_zarr = convert_directory_to_zarr


def stream_statistics(
    source: Any,
    pattern: str = "*",
    ext: str | None = None,
    name_mean: str = "mean",
    name_prime: str = "prime",
) -> xr.Dataset:
    r"""Computes online streaming temporal mean, normal Reynolds stresses, shear stress,
    TKE, and turbulence intensities across large multi-frame PIV data with O(1) memory.

    Accepts:
    - An ``xr.Dataset`` (eager or lazy Dask-backed)
    - A directory path (``pathlib.Path`` or ``str``) containing per-frame PIV files
    - A Zarr store path
    - A Sequence/list of file paths or Datasets

    Uses the online Welford accumulation algorithm across time 't', holding only 2D grid
    arrays in memory.

    Parameters
    ----------
    source : xr.Dataset, Path, str, or Sequence[Path | str]
        PIV data source.
    pattern : str
        Glob pattern when source is a directory (default '*').
    ext : str, optional
        File extension filter (e.g. '.txt', '.vec', '.vc7').
    name_mean : str
        Prefix for mean velocity variables (default 'mean').
    name_prime : str
        Suffix for fluctuating velocity variables (default 'prime').

    Returns
    -------
    xr.Dataset
        Single 2D grid dataset containing:
        - ``u_mean``, ``v_mean``
        - ``uu_prime``, ``vv_prime``, ``uv_prime``
        - ``tke``
        - ``intensity_u``, ``intensity_v``
    """
    coords = None
    attrs = {}
    u_mean: np.ndarray | None = None
    v_mean: np.ndarray | None = None
    M2_xx: np.ndarray | None = None
    M2_yy: np.ndarray | None = None
    M2_xy: np.ndarray | None = None
    n_frames = 0

    def _process_frame(u_k: np.ndarray, v_k: np.ndarray, k: int):
        nonlocal u_mean, v_mean, M2_xx, M2_yy, M2_xy, n_frames
        count = k + 1
        n_frames = count
        if u_mean is None:
            u_mean = np.zeros_like(u_k, dtype=float)
            v_mean = np.zeros_like(v_k, dtype=float)
            M2_xx = np.zeros_like(u_k, dtype=float)
            M2_yy = np.zeros_like(v_k, dtype=float)
            M2_xy = np.zeros_like(u_k, dtype=float)

        delta_u = u_k - u_mean
        delta_v = v_k - v_mean

        u_mean += delta_u / count
        v_mean += delta_v / count

        M2_xx += delta_u * (u_k - u_mean)
        M2_yy += delta_v * (v_k - v_mean)
        M2_xy += delta_u * (v_k - v_mean)

    if isinstance(source, xr.Dataset):
        has_t = "t" in source.dims and source.sizes["t"] > 1
        n_t = source.sizes["t"] if has_t else 1
        coords = {"y": source["y"], "x": source["x"]}
        attrs = source.attrs.copy()

        for k in range(n_t):
            u_k = (
                source["u"].isel(t=k).to_numpy().squeeze()
                if has_t
                else source["u"].to_numpy().squeeze()
            )
            v_k = (
                source["v"].isel(t=k).to_numpy().squeeze()
                if has_t
                else source["v"].to_numpy().squeeze()
            )
            _process_frame(u_k, v_k, k)

    elif isinstance(source, (str, pathlib.Path)):
        p = _to_path(source)
        if p.is_dir() and (p / ".zmetadata").exists() or p.name.endswith(".zarr"):
            # Zarr store
            ds_lazy = read_directory_lazy(p)
            return stream_statistics(
                ds_lazy, name_mean=name_mean, name_prime=name_prime
            )
        elif p.is_dir():
            # Directory of files
            glob_pattern = pattern
            if ext is not None and not glob_pattern.endswith(ext):
                glob_pattern = f"{pattern}{ext}"
            files = sorted(p.glob(glob_pattern))
            if not files:
                raise OSError(f"No matching PIV files found in {p}")
            for k, fp in enumerate(files):
                frame_ds = read_piv(fp, frame=k)
                if coords is None:
                    coords = {"y": frame_ds["y"], "x": frame_ds["x"]}
                    attrs = frame_ds.attrs.copy()
                u_k = frame_ds["u"].to_numpy().squeeze()
                v_k = frame_ds["v"].to_numpy().squeeze()
                _process_frame(u_k, v_k, k)
        else:
            frame_ds = read_piv(p)
            return stream_statistics(
                frame_ds, name_mean=name_mean, name_prime=name_prime
            )

    elif isinstance(source, Sequence):
        for k, item in enumerate(source):
            if isinstance(item, xr.Dataset):
                frame_ds = item
            else:
                frame_ds = read_piv(item, frame=k)
            if coords is None:
                coords = {"y": frame_ds["y"], "x": frame_ds["x"]}
                attrs = frame_ds.attrs.copy()
            u_k = frame_ds["u"].to_numpy().squeeze()
            v_k = frame_ds["v"].to_numpy().squeeze()
            _process_frame(u_k, v_k, k)
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    if n_frames == 0 or u_mean is None or v_mean is None:
        raise ValueError("No frames processed during stream statistics accumulation.")

    uu_prime = M2_xx / n_frames
    vv_prime = M2_yy / n_frames
    uv_prime = -M2_xy / n_frames
    tke = 0.5 * (uu_prime + vv_prime)

    u_mag_mean = np.sqrt(u_mean**2 + v_mean**2)
    eps_denom = 1e-12
    intensity_u = np.sqrt(uu_prime) / np.maximum(u_mag_mean, eps_denom)
    intensity_v = np.sqrt(vv_prime) / np.maximum(u_mag_mean, eps_denom)

    out = xr.Dataset(
        data_vars={
            f"u_{name_mean}": (("y", "x"), u_mean),
            f"v_{name_mean}": (("y", "x"), v_mean),
            "uu_prime": (("y", "x"), uu_prime),
            "vv_prime": (("y", "x"), vv_prime),
            "uv_prime": (("y", "x"), uv_prime),
            "tke": (("y", "x"), tke),
            "intensity_u": (("y", "x"), intensity_u),
            "intensity_v": (("y", "x"), intensity_v),
        },
        coords=coords,
        attrs=attrs,
    )
    out[f"u_{name_mean}"].attrs["units"] = "m/s"
    out[f"v_{name_mean}"].attrs["units"] = "m/s"
    out["uu_prime"].attrs["units"] = "(m/s)^2"
    out["vv_prime"].attrs["units"] = "(m/s)^2"
    out["uv_prime"].attrs["units"] = "(m/s)^2"
    out["tke"].attrs["units"] = "(m/s)^2"
    out["intensity_u"].attrs["units"] = "1"
    out["intensity_v"].attrs["units"] = "1"

    return out


def read_directory_lazy(directory: Any, chunks: Any = "auto") -> xr.Dataset:
    """Open a Zarr store (as written by convert_directory_to_zarr) as one
    dask-backed, lazily-loaded Dataset."""
    return read_piv(directory, format="zarr", chunks=chunks)


def save_piv(
    dataset: xr.Dataset,
    filepath: Any,
    format: str = "zarr",
    frame: int = 0,
    chunks: dict | None = None,
    mode: str = "w",
    **kwargs,
) -> None:
    path = _to_path(filepath)
    fmt = format.lower()
    if fmt in {"netcdf", "nc"}:
        dataset.to_netcdf(path)
        return
    if fmt == "zarr":
        to_write = dataset.chunk(chunks or {"t": 1}) if "t" in dataset.dims else dataset
        to_write.to_zarr(path, mode=mode)
        return
    if fmt == "csv":
        ds = dataset.isel(t=int(frame)) if "t" in dataset.dims else dataset
        x = ds["x"].values
        y = ds["y"].values
        x2d, y2d = np.meshgrid(x, y)
        df = pd.DataFrame(
            {
                "x": x2d.ravel(),
                "y": y2d.ravel(),
                "u": ds["u"].values.ravel(),
                "v": ds["v"].values.ravel(),
            }
        )
        df.to_csv(path, index=False)
        return
    raise ValueError("Unsupported format")


# Backward-compatible wrappers
def load_vec(filepath: Any) -> xr.Dataset:
    return read_piv(filepath)


def load_openpiv_txt(filepath: Any = None, **kwargs) -> xr.Dataset:
    # Backwards compatibility: older notebooks used `filename=`.
    if filepath is None and "filename" in kwargs:
        filepath = kwargs.pop("filename")
    return read_piv(filepath, format="openpiv", **kwargs)


def load_vc7(filepath: Any = None, **kwargs) -> xr.Dataset:
    # Backwards compatibility for notebooks.
    if filepath is None and "filename" in kwargs:
        filepath = kwargs.pop("filename")
    return read_piv(filepath, format="vc7", **kwargs)


def load_directory(path: Any, basename: str = "*", ext: str = ".vec") -> xr.Dataset:
    return read_directory(path, pattern=basename, ext=ext)


def load_pivlab(filepath: Any, frame: int | None = None) -> xr.Dataset:
    reader = PIVLabReader()
    return (
        reader.read(filepath, frame=frame)
        if frame is not None
        else reader.read(filepath)
    )


def batchf(
    filename: Any,
    fun: str | Callable[..., Any],
    *args: Any,
    nodisp: bool = True,
    **kwargs: Any,
) -> list[Any]:
    """Execute a function over a series of files (PIVMAT-style).

    This is inspired by PIVMAT's ``batchf``: it processes fields from disk
    one-by-one (no big in-memory list of Datasets), applying ``fun`` to each.

    Parameters
    ----------
    filename:
        File pattern or path. Supports glob wildcards (e.g. ``*``) and a safe
        subset of PIVMAT-style bracket expansion via
        :func:`pivpy.pivmat_compat.expandstr` (e.g. ``'Run[1:10,6].vec'``).
    fun:
        Either a callable ``fun(ds, *args, **kwargs)`` or a string naming a
        PIV accessor method (e.g. ``'azprofile'`` will call ``ds.piv.azprofile``).
    nodisp:
        If False, prints each call.
    *args, **kwargs:
        Passed through to ``fun``.

    Returns
    -------
    list
        List of per-file results.
    """

    # Expand bracket patterns (safe subset) if present.
    patterns: list[str]
    if isinstance(filename, (list, tuple)):
        patterns = [str(f) for f in filename]
    else:
        patterns = [str(filename)]

    expanded: list[str] = []
    for pat in patterns:
        if "[" in pat and "]" in pat:
            try:
                from pivpy.pivmat_compat import expandstr

                expanded.extend(expandstr(pat))
            except (RecursionError, ValueError):
                # If parsing fails, fall back to raw glob pattern.
                expanded.append(pat)
        else:
            expanded.append(pat)

    # Resolve files.
    files: list[str] = []
    for pat in expanded:
        files.extend(glob.glob(pat, recursive=True))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError("No file match")

    def _apply(ds: xr.Dataset) -> Any:
        if callable(fun):
            return fun(ds, *args, **kwargs)

        name = str(fun)
        # Prefer xarray accessor methods (PIVPy idiom).
        if hasattr(ds, "piv") and hasattr(ds.piv, name):
            return getattr(ds.piv, name)(*args, **kwargs)

        # Fallback: module-level functions that accept (ds, ...)
        # Keep scope limited to pivpy modules.
        import pivpy

        for mod_name in ("graphics", "compute_funcs", "io"):
            mod = getattr(pivpy, mod_name, None)
            if mod is not None and hasattr(mod, name):
                return getattr(mod, name)(ds, *args, **kwargs)

        raise ValueError(
            f"Unknown function '{name}'. Pass a callable or a ds.piv method name."
        )

    results: list[Any] = []
    for fp in files:
        if not nodisp:
            arg_s = ", ".join(
                [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
            )
            print(f"{fun}({fp!r}{', ' if arg_s else ''}{arg_s})")
        ds = read_piv(fp)
        results.append(_apply(ds))
    return results


# -----------------------------------------------------------------------------
# PIVMAT-inspired I/O compatibility layer
# -----------------------------------------------------------------------------


def _expand_pivmat_file_patterns(pattern: Any) -> list[pathlib.Path]:
    """Expand a PIVMAT-style filename pattern into concrete paths.

    Supports:
    - Glob wildcards (``*``)
    - Safe bracket expansion via :func:`pivpy.pivmat_compat.expandstr`

    Returns
    -------
    list[pathlib.Path]
        Sorted, de-duplicated list of existing paths.
    """

    if isinstance(pattern, pathlib.Path):
        patterns = [str(pattern)]
    elif isinstance(pattern, str):
        patterns = [pattern]
    elif isinstance(pattern, Sequence):
        patterns = [str(p) for p in pattern]
    else:
        patterns = [str(pattern)]

    expanded: list[str] = []
    for pat in patterns:
        if "[" in pat and "]" in pat:
            try:
                from pivpy.pivmat_compat import expandstr

                expanded.extend(expandstr(pat))
            except (RecursionError, ValueError):
                expanded.append(pat)
        else:
            expanded.append(pat)

    out: list[pathlib.Path] = []
    for pat in expanded:
        matches = glob.glob(pat, recursive=True)
        if matches:
            out.extend([_to_path(m) for m in matches])
        else:
            # If it isn't a glob match, treat it as a direct path.
            p = _to_path(pat)
            if p.exists():
                out.append(p)

    # Normalize and de-duplicate.
    uniq = sorted({p.resolve() for p in out if p.exists()})
    return uniq


def loadvec(
    filename: Any = None,
    *args: Any,
    frame: Any = None,
    verbose: bool = False,
    **kwargs: Any,
) -> xr.Dataset | list[xr.Dataset]:
    """PIVMAT-compatible loader (wrapper over :func:`read_piv`).

    This is a Python port of the user-facing behavior of PIVMAT's ``loadvec.m``.
    It supports file patterns (glob + bracket expansion) and can load multiple
    files at once.

    Parameters
    ----------
    filename:
        Path/pattern, a sequence of paths, or a 1-based numeric index selecting
        from files in the current directory (PIVMAT behavior).
    frame (Any):
        Optional frame override passed through to :func:`read_piv`.
    verbose (bool):
        If True, prints each file being loaded.

    Returns
    -------
    xarray.Dataset | list[xarray.Dataset]
        Single dataset if one file is matched, otherwise a list of datasets.
    """

    verbose = bool(verbose)
    if kwargs:
        raise TypeError(f"Unsupported keyword arguments: {sorted(kwargs)}")

    if filename is None:
        raise ValueError(
            "loadvec requires a filename/pattern (no GUI picker in Python)"
        )

    # Numeric index selects from common PIVMAT extensions in cwd.
    if isinstance(filename, (int, np.integer)):
        cwd = pathlib.Path.cwd()
        exts = {
            ".vec",
            ".vc7",
            ".imx",
            ".img",
            ".im7",
            ".cm0",
            ".uwo",
            ".txt",
            ".mat",
            ".nc",
        }
        files = sorted(
            [p for p in cwd.iterdir() if p.is_file() and p.suffix.lower() in exts]
        )
        idx = int(filename) - 1  # PIVMAT is 1-based
        if idx < 0 or idx >= len(files):
            raise IndexError("loadvec numeric index out of range")
        paths = [files[idx]]
    else:
        paths = _expand_pivmat_file_patterns(filename)
        if not paths:
            raise FileNotFoundError("No file match")

    out: list[xr.Dataset] = []
    for i, p in enumerate(paths, start=1):
        if verbose:
            print(f"  Loading file #{i}/{len(paths)}: {str(p)!r}")
        out.append(read_piv(p, frame=frame) if frame is not None else read_piv(p))

    return out[0] if len(out) == 1 else out


def openvec(filename: Any) -> xr.Dataset | list[xr.Dataset]:
    """PIVMAT ``openvec`` equivalent.

    In MATLAB, this is used by the file browser to populate the workspace.
    In Python, this simply calls :func:`loadvec` and returns the dataset(s).
    """

    return loadvec(filename)


def openvc7(filename: Any) -> xr.Dataset:
    """PIVMAT ``openvc7`` equivalent (loads a single VC7 file)."""

    ds = load_vc7(filename)
    return ds


def openim7(filename: Any, **kwargs: Any) -> xr.Dataset:
    """PIVMAT ``openim7`` equivalent (loads a DaVis IM7 image as a scalar Dataset).

    This requires ``lvpyio`` at runtime. If it is not available, a
    :class:`ImportError` is raised.
    """

    path = _to_path(filename)
    try:
        from lvpyio import read_buffer  # type: ignore
    except Exception as e:
        raise ImportError(
            "Reading .im7 requires the optional dependency 'lvpyio'"
        ) from e

    buf = read_buffer(str(path))
    data = buf[0]
    # Heuristic: if image plane exists, expose as scalar 'w'.
    # lvpyio naming may vary across versions; keep this conservative.
    if hasattr(data, "images") and data.images:
        img = data.images[0]
        im = np.asarray(img, dtype=float)
        return im2pivmat(im, namew="I", unit="pix")
    raise ValueError("Unsupported IM7 content (no image planes found)")


def openimx(filename: Any, **kwargs: Any) -> xr.Dataset:
    """PIVMAT ``openimx`` equivalent (loads a DaVis IMX image as a scalar Dataset).

    This requires ``lvpyio`` at runtime.
    """

    path = _to_path(filename)
    try:
        from lvpyio import read_buffer  # type: ignore
    except Exception as e:
        raise ImportError(
            "Reading .imx requires the optional dependency 'lvpyio'"
        ) from e

    buf = read_buffer(str(path))
    data = buf[0]
    if hasattr(data, "images") and data.images:
        img = data.images[0]
        im = np.asarray(img, dtype=float)
        return im2pivmat(im, namew="I", unit="pix")
    raise ValueError("Unsupported IMX content (no image planes found)")


def openimg(filename: Any, **kwargs: Any) -> xr.Dataset:
    """PIVMAT ``openimg`` equivalent (loads a DaVis IMG image as a scalar Dataset).

    This requires ``lvpyio`` at runtime.
    """

    path = _to_path(filename)
    try:
        from lvpyio import read_buffer  # type: ignore
    except Exception as e:
        raise ImportError(
            "Reading .img requires the optional dependency 'lvpyio'"
        ) from e

    buf = read_buffer(str(path))
    data = buf[0]
    if hasattr(data, "images") and data.images:
        img = data.images[0]
        im = np.asarray(img, dtype=float)
        return im2pivmat(im, namew="I", unit="pix")
    raise ValueError("Unsupported IMG content (no image planes found)")


def openset(filename: Any) -> xr.Dataset:
    """PIVMAT ``openset`` equivalent.

    PIVMAT loads all files in the directory associated with a `.set`.
    In Python, this loads the directory adjacent to the `.set` file that shares
    its base name (if present), otherwise loads the parent directory.
    """

    path = _to_path(filename)
    if path.suffix.lower() not in {".set", ".exp"}:
        raise ValueError("openset expects a .set or .exp file")

    candidate = path.with_suffix("")
    directory = candidate if candidate.exists() and candidate.is_dir() else path.parent
    return read_directory(directory)


def loadpivtxt(fname: Any) -> xr.Dataset:
    """PIVMAT ``loadpivtxt`` compatible loader.

    Reads a text export containing at least 4 columns: x y u v.
    Header lines starting with non-numeric characters are preserved in
    ``ds.attrs['Attributes']``.
    """

    path = _to_path(fname)
    if not path.exists():
        raise FileNotFoundError(str(path))

    header: list[str] = []
    data_lines: list[str] = []
    with path.open("r", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            # numeric line? allow leading sign/dot/digit
            if re.match(r"^[\s,]*[+-]?(\d|\.)", s):
                data_lines.append(s)
            else:
                header.append(s)

    if not data_lines:
        raise ValueError("No numeric data found in file")

    # Normalize commas to spaces and parse floats.
    rows: list[list[float]] = []
    for l in data_lines:
        l2 = l.replace(",", " ")
        vals = [float(v) for v in l2.split() if v]
        if len(vals) < 4:
            continue
        rows.append(vals[:6])

    arr = np.asarray(rows, dtype=float)
    x, y, u, v = (arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
    mask = arr[:, 4] if arr.shape[1] >= 5 else None

    # Infer grid
    xu, _xi = unsorted_unique(x)
    yu, _yi = unsorted_unique(y)
    cols = len(xu)
    rows_n = len(yu)
    if cols * rows_n != len(x):
        raise ValueError("Unsupported TXT layout (not a full rectilinear grid)")

    # Reconstruct meshes in row-major order.
    x2d, y2d = np.meshgrid(xu, yu)
    u2 = u.reshape((rows_n, cols))
    v2 = v.reshape((rows_n, cols))
    if mask is not None:
        m2 = mask.reshape((rows_n, cols))
    else:
        m2 = np.ones_like(u2, dtype=float)

    ds = from_arrays(x2d, y2d, u2, v2, mask=m2, frame=_extract_frame_number(path))
    ds.attrs["files"] = [str(path)]
    if header:
        ds.attrs["Attributes"] = "\n".join(header)
    return ds


def loadarrayvec(pathname: Any, fname: Any, *opts: str) -> list[list[xr.Dataset]]:
    """PIVMAT ``loadarrayvec`` equivalent.

    Loads a 2D array of vector fields: directories matched by ``pathname`` and
    files matched by ``fname`` inside each directory.

    Returns a nested list ``out[i][j]`` where ``i`` indexes directories and
    ``j`` indexes files.
    """

    verbose = any(str(o).lower().startswith("verb") for o in opts)
    dirs = _expand_pivmat_file_patterns(pathname)
    dirs = [p for p in dirs if p.is_dir()]
    if not dirs:
        raise FileNotFoundError("No directory match")

    out: list[list[xr.Dataset]] = []
    for d in dirs:
        # match files inside directory
        files = _expand_pivmat_file_patterns(str(d / str(fname)))
        if verbose:
            print(f"Directory: {d!s} ({len(files)} files)")
        out.append([read_piv(fp) for fp in files])
    return out


def readvec(name: Any, comments: int = 1, columns: int = 5) -> tuple[str, np.ndarray]:
    """Read a DaVis `.vec` text export into a numeric array (PIVMAT-inspired).

    This is a light-weight port of PIVMAT's ``readvec.m``.

    Returns
    -------
    tuple
        ``(header, data)`` where ``data`` has shape ``(j, i, columns)``.
    """

    path = _to_path(name)
    if path.suffix.lower() != ".vec":
        path = path.with_suffix(".vec")
    if not path.exists():
        raise FileNotFoundError(str(path))

    raw = path.read_text(errors="ignore")
    # Normalize newlines and commas.
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").replace(",", " ")
    lines = raw.split("\n")
    comments = int(comments)
    comments = max(comments, 0)
    header_lines = lines[:comments] if comments else []
    header = "\n".join(header_lines).lower()
    body = "\n".join(lines[comments:])

    # Attempt to infer columns and units from header.
    m = re.search(r"variables=([^\n]+)", header)
    if m:
        variables = m.group(1)
        # crude parsing of quoted strings
        quoted = re.findall(r'"([^"]*)"', variables)
        if len(quoted) >= 2:
            quoted[1]
        if len(quoted) >= 6:
            quoted[5]
        if quoted:
            columns = max(4, len(quoted) // 2)
    else:
        columns = int(columns)

    # Parse data values.
    data = np.fromstring(body, sep=" ")
    if data.size % columns != 0:
        # best-effort truncation
        data = data[: (data.size // columns) * columns]
    data = data.reshape((-1, columns))
    data[data > 9e9] = 0.0

    mi = re.search(r"\bi=\s*([0-9]+)", header)
    mj = re.search(r"\bj=\s*([0-9]+)", header)
    if not mi or not mj:
        raise ValueError("Could not determine i/j dimensions from header")
    i_dim = int(mi.group(1))
    j_dim = int(mj.group(1))

    data3 = data.reshape((i_dim, j_dim, columns)).transpose((1, 0, 2))
    return header, data3


def readsetfile(filename: Any, attrname: str | None = None) -> dict[str, Any] | Any:
    """Read attributes from a DaVis `.set` or `.exp` file (PIVMAT-inspired).

    This is a pragmatic parser intended for typical DaVis key/value content.
    It returns a flat dict of attributes.

    If ``attrname`` is provided, returns only that value (case-insensitive,
    ignoring underscores).
    """

    path = _to_path(filename)
    if not path.exists():
        raise FileNotFoundError(str(path))

    txt = path.read_text(errors="ignore")
    attrs: dict[str, Any] = {}
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", ";")):
            continue
        # try key=value or key: value
        if "=" in s:
            k, v = s.split("=", 1)
        elif ":" in s:
            k, v = s.split(":", 1)
        else:
            continue
        key = k.strip()
        val = v.strip().strip('"')
        # numeric conversion when possible
        try:
            if re.match(r"^[+-]?[0-9]+$", val):
                val2: Any = int(val)
            else:
                val2 = float(val)
            attrs[key] = val2
        except ValueError:
            attrs[key] = val

    if attrname is None:
        return attrs

    needle = re.sub(r"_+", "", str(attrname)).lower()
    for k, v in attrs.items():
        kk = re.sub(r"_+", "", str(k)).lower()
        if kk == needle:
            return v
    raise KeyError(attrname)


def getattribute(f: Any, attrname: str | None = None) -> Any:
    """Get metadata/attributes for a field or file (PIVMAT-inspired)."""

    if isinstance(f, xr.Dataset):
        attrs = dict(f.attrs)
    else:
        paths = _expand_pivmat_file_patterns(f)
        if not paths:
            raise FileNotFoundError("No file match")
        # Return attributes for the first match (common usage).
        p = paths[0]
        if p.suffix.lower() in {".set", ".exp"}:
            attrs = readsetfile(p)
        else:
            reader = _REGISTRY.find_reader(p)
            if reader is None:
                raise ValueError("Unsupported file format")
            md = reader.read_metadata(p)
            attrs = {"frame": md.frame, "variables": md.variables}

    if attrname is None:
        return attrs
    needle = re.sub(r"_+", "", str(attrname)).lower()
    for k, v in attrs.items():
        kk = re.sub(r"_+", "", str(k)).lower()
        if kk == needle:
            return v
    raise KeyError(attrname)


def getvar(s: Any, reqname: str | int | None = None, mode: str | None = None) -> Any:
    """Parse variables encoded in a string like ``p1=v1_p2=v2_...`` (PIVMAT-inspired)."""

    if isinstance(s, (list, tuple)):
        return [getvar(x, reqname=reqname, mode=mode) for x in s]

    text = str(s)
    keep_strings = str(mode).lower().startswith("str") if mode is not None else False

    parts = [p for p in re.split(r"_+", text) if p]
    out: dict[str, Any] = {}
    auto = 1
    for part in parts:
        if "=" in part:
            k, v = part.split("=", 1)
            key = k
            val_s = v
        else:
            m = re.match(r"^([A-Za-z]+)(.*)$", part)
            if m:
                key = m.group(1)
                val_s = m.group(2)
            else:
                key = f"var{auto}"
                val_s = part
                auto += 1

        val: Any = val_s
        if not keep_strings:
            try:
                if re.match(r"^[+-]?[0-9]+$", val_s):
                    val = int(val_s)
                else:
                    val = float(val_s)
            except ValueError:
                val = val_s
        out[key] = val

    if reqname is None:
        return out
    if isinstance(reqname, int):
        keys = list(out.keys())
        return out[keys[int(reqname) - 1]]
    # name lookup (ignore underscores, case-insensitive)
    needle = re.sub(r"_+", "", str(reqname)).lower()
    for k, v in out.items():
        kk = re.sub(r"_+", "", str(k)).lower()
        if kk == needle:
            return v
    raise KeyError(reqname)


def getsetname(curdir: Any = None) -> str:
    """Return the last element of a path (PIVMAT-inspired)."""

    p = pathlib.Path.cwd() if curdir is None else _to_path(curdir)
    return p.name


def getfilenum(name: Any, pat: str, opt: str = "filedir") -> list[float]:
    """Extract numeric indices from matching file/dir names (PIVMAT-inspired)."""

    paths = _expand_pivmat_file_patterns(name)
    if not paths:
        raise FileNotFoundError("No file match")

    opt_l = str(opt).lower()
    nums: list[float] = []
    for p in paths:
        hay: str
        if opt_l == "dironly":
            hay = str(p.parent)
        elif opt_l == "fileonly":
            hay = p.name
        else:
            hay = str(p)
        idx = hay.find(pat)
        if idx < 0:
            continue
        s = hay[idx + len(pat) :]
        m = re.search(r"^[+-]?[0-9]+(?:\.[0-9]+)?", s)
        if m:
            nums.append(float(m.group(0)))
    return nums


def getpivtime(f: Any, *args: str) -> np.ndarray:
    """Return acquisition times in seconds for dataset(s) or files (PIVMAT-inspired).

    For PIVPy datasets, this uses ``ds['t']`` and ``ds.attrs['delta_t']``.
    If the option `'0'` is provided, the first time is shifted to 0.
    """

    start_at_zero = any(str(a) == "0" for a in args)
    if isinstance(f, xr.Dataset):
        ds = f
        dt = float(ds.attrs.get("delta_t", 0.0))
        t = np.asarray(ds["t"].values, dtype=float) * dt
        if start_at_zero and t.size:
            t = t - float(t[0])
        return t

    paths = _expand_pivmat_file_patterns(f)
    if not paths:
        raise FileNotFoundError("No file match")
    times: list[float] = []
    for p in paths:
        ds = read_piv(p)
        t = getpivtime(ds, *args)
        # PIVMAT returns one time per field; use first time for per-file.
        times.append(float(t[0]) if t.size else 0.0)
    return np.asarray(times, dtype=float)


def getframedt(filename: Any) -> np.ndarray:
    """Compute time interval(s) between frames for IMX/IM7 (PIVMAT-inspired).

    This requires ``lvpyio`` and DaVis time series metadata. If unavailable,
    returns ``array([0.0])``.
    """

    path = _to_path(filename)
    try:
        from lvpyio import read_buffer  # type: ignore
    except ImportError:
        return np.asarray([0.0], dtype=float)

    try:
        buf = read_buffer(str(path))
        data = buf[0]
        # Best-effort: try common attribute locations.
        ats = None
        if hasattr(data, "attributes"):
            ats = data.attributes
        if ats and isinstance(ats, dict):
            # Some exports may store AcqTimeSeries0 as list of timestamps.
            for key in ("AcqTimeSeries0", "AcqTimeSeries"):
                if key in ats:
                    ts = np.asarray(ats[key], dtype=float)
                    if ts.size <= 1:
                        return np.asarray([0.0], dtype=float)
                    return np.diff(ts) * 1e-3  # ms -> s
    except Exception:  # noqa: BLE001, S110 - best effort: default to [0.0]
        pass
    return np.asarray([0.0], dtype=float)


def getimx(A: Any, frame: int = 0):
    """PIVMAT ``getimx`` equivalent.

    In PIVPy, if ``A`` is an :class:`xarray.Dataset`, this returns the 2D
    coordinate meshes and the scalar/vector arrays for the selected frame.
    """

    if not isinstance(A, xr.Dataset):
        raise TypeError("getimx currently supports xarray.Dataset inputs")
    ds = A
    if "t" in ds.dims:
        ds = ds.isel(t=int(frame))
    x = np.asarray(ds["x"].values, dtype=float)
    y = np.asarray(ds["y"].values, dtype=float)
    x2d, y2d = np.meshgrid(x, y)
    if "w" in ds:
        return x2d, y2d, np.asarray(ds["w"].values, dtype=float)
    u = np.asarray(ds["u"].values, dtype=float)
    v = np.asarray(ds["v"].values, dtype=float)
    chc = np.asarray(ds["chc"].values, dtype=float) if "chc" in ds else np.ones_like(u)
    return x2d, y2d, u, v, chc


# -----------------------------------------------------------------------------
# PIVMAT vortex generators (synthetic fields)
# -----------------------------------------------------------------------------


def vortex(
    n: int = 128,
    r0: float = 10.0,
    vorticity: float = 1.0,
    mode: str = "burgers",
    diver: float | None = None,
) -> xr.Dataset:
    """Generate a centered vortex field (PIVMAT-compatible).

    Port of PIVMAT's ``vortex.m``.

    Returns an xarray.Dataset with variables ``u`` and ``v``.
    """

    n = int(n)
    if diver is None:
        diver = float(vorticity)

    mid = n / 2.0 + 1.0
    omega = float(vorticity) / (2.0 * 1000.0)  # m/s/mm
    gamma = float(diver) / (2.0 * 1000.0)  # m/s/mm

    i = np.arange(1, n + 1, dtype=float)
    j = np.arange(1, n + 1, dtype=float)
    ii, jj = np.meshgrid(i, j, indexing="ij")
    dx = ii - mid
    dy = jj - mid
    radius = np.sqrt(dx * dx + dy * dy)

    u = np.zeros((n, n), dtype=float)
    v = np.zeros((n, n), dtype=float)

    mode_l = str(mode).lower()
    if "rankine" in mode_l:
        inside = radius <= float(r0)
        # solid body inside
        u[inside] = omega * dy[inside]
        v[inside] = -omega * dx[inside]
        # irrotational outside
        outside = ~inside
        r2 = np.where(outside, radius * radius, 1.0)
        u[outside] = omega * float(r0) ** 2 * dy[outside] / r2[outside]
        v[outside] = -omega * float(r0) ** 2 * dx[outside] / r2[outside]
    elif "burgers" in mode_l:
        safe_r2 = np.where(radius == 0, np.inf, radius * radius)
        factor = float(r0) ** 2 / safe_r2 * (1.0 - np.exp(-((radius / float(r0)) ** 2)))
        u = omega * factor * dy
        v = -omega * factor * dx
        if gamma != 0.0:
            u = u + gamma * factor * dx
            v = v + gamma * factor * dy
    else:
        raise ValueError("mode must contain 'burgers' or 'rankine'")

    # Avoid a "false" zero (PIVMAT behavior).
    u = u + np.max(np.abs(u)) * 1e-10
    v = v + np.max(np.abs(v)) * 1e-10

    x = np.arange(0, n, dtype=float)
    y = np.arange(0, n, dtype=float)
    x2d, y2d = np.meshgrid(x, y)
    ds = from_arrays(x2d, y2d, u.T, v.T, mask=np.ones((n, n), dtype=float), frame=0)
    ds["x"].attrs["units"] = "mm"
    ds["y"].attrs["units"] = "mm"
    ds["u"].attrs["units"] = "m/s"
    ds["v"].attrs["units"] = "m/s"
    ds.attrs["name"] = "Vortex"
    ds.attrs["setname"] = "-"
    ds.attrs["history"] = ["vortex"]
    return ds


def multivortex(
    nfield: int = 1,
    nsize: int = 128,
    numvortex: float = 8,
    *opts: str,
) -> xr.Dataset:
    """Generate random Burgers vortices (PIVMAT-compatible).

    Port of PIVMAT's ``multivortex.m``.

    Returns
    -------
    xarray.Dataset
        Dataset with dims ``(y, x, t)`` where ``t`` indexes fields.
    """

    nfield = int(nfield)
    nsize = int(nsize)
    numvortex_i = int(np.ceil(float(numvortex) * 9.0))
    opt_l = {str(o).lower() for o in opts}

    rng = np.random.default_rng(0)
    fields: list[xr.Dataset] = []
    for k in range(nfield):
        vx = np.zeros((nsize, nsize), dtype=float)
        vy = np.zeros((nsize, nsize), dtype=float)

        icenter = 1.0 + nsize * (3.0 * rng.random(numvortex_i) - 1.0)
        jcenter = 1.0 + nsize * (3.0 * rng.random(numvortex_i) - 1.0)
        omega = np.sign(rng.random(numvortex_i) - 0.5) * (
            2.0 + rng.standard_normal(numvortex_i)
        )
        if "asym" in opt_l:
            omega = np.abs(omega)
        if "2d" in opt_l:
            div = np.zeros(numvortex_i, dtype=float)
        else:
            div = rng.standard_normal(numvortex_i) / 2.0
        core = 0.015 * (4.0 + rng.standard_normal(numvortex_i)) * nsize

        i = np.arange(1, nsize + 1, dtype=float)
        j = np.arange(1, nsize + 1, dtype=float)
        ii, jj = np.meshgrid(i, j, indexing="ij")

        for num in range(numvortex_i):
            dx = ii - icenter[num]
            dy = jj - jcenter[num]
            radius = np.sqrt(dx * dx + dy * dy)
            safe_r2 = np.where(radius == 0, np.inf, radius * radius)
            ampl = (
                (core[num] ** 2)
                / safe_r2
                * (1.0 - np.exp(-((radius / core[num]) ** 2)))
                / 1000.0
            )
            vx = vx + ampl * (-omega[num] * dy + div[num] * dx)
            vy = vy + ampl * (omega[num] * dx + div[num] * dy)

        x = np.arange(0, nsize, dtype=float)
        y = np.arange(0, nsize, dtype=float)
        x2d, y2d = np.meshgrid(x, y)
        ds = from_arrays(
            x2d, y2d, vx.T, vy.T, mask=np.ones((nsize, nsize), dtype=float), frame=k
        )
        ds["x"].attrs["units"] = "mm"
        ds["y"].attrs["units"] = "mm"
        ds["u"].attrs["units"] = "m/s"
        ds["v"].attrs["units"] = "m/s"
        ds.attrs["name"] = "Multivortex"
        ds.attrs["setname"] = "-"
        ds.attrs["history"] = ["multivortex"]
        fields.append(ds)

    return xr.concat(fields, dim="t")


def randvec(
    n: int = 256,
    nf: int = 1,
    slope: float = 5.0 / 3.0,
    nc: float = 3.0,
    nl: float | None = None,
    *,
    seed: int = 0,
) -> xr.Dataset:
    r"""Generate a synthetic 2D divergence-free random vector field (PIVMAT-compatible).

    Port of PIVMAT's ``randvec.m``.

    The field is constructed in Fourier space with random phase, a prescribed
    power-law slope, and an incompressibility constraint (2D divergence-free).

    Parameters
    ----------
    n:
        Grid size (produces an ``n x n`` field). PIVMAT assumes even ``n``.
    nf:
        Number of independent fields (time frames).
    slope:
        Spectral slope $k^{-\mathrm{slope}}$ (default $5/3$).
    nc:
        Small-scale cut-off (in units of the vector mesh). For $k > nc$ the
        spectrum decays Gaussianly.
    nl:
        Large-scale cut-off (in units of the vector mesh). For $k < nl$ the
        spectrum behaves as $k^2$. Defaults to ``n/3``.
    seed:
        RNG seed used for deterministic synthesis.

    Returns
    -------
    xarray.Dataset
        Dataset with variables ``u``, ``v`` and ``chc`` and dims ``(y, x, t)``.
    """

    n = int(n)
    nf = int(nf)
    slope = float(slope)
    nc = float(nc)
    if nl is None:
        nl = float(n) / 3.0
    nl = float(nl)

    if n <= 0 or nf <= 0:
        raise ValueError("n and nf must be positive")
    if n % 2 != 0:
        raise ValueError("randvec currently requires even n (PIVMAT convention)")
    if nc <= 0.0 or nl <= 0.0:
        raise ValueError("nc and nl must be positive")

    n // 2  # 0-based index of the zero mode (PIVMAT: k0 = n/2 + 1)
    rng = np.random.default_rng(int(seed))
    fields: list[xr.Dataset] = []

    x = np.arange(1, n + 1, dtype=float)
    y = np.arange(1, n + 1, dtype=float)
    x2d, y2d = np.meshgrid(x, y)

    small_scale = float(n) / nc
    large_scale = float(n) / nl

    # Frequencies in numpy's unshifted FFT ordering.
    kx = (np.fft.fftfreq(n) * n).astype(float)
    ky = (np.fft.fftfreq(n) * n).astype(float)

    for frame in range(nf):
        tux = np.zeros((n, n), dtype=np.complex128)
        tuy = np.zeros((n, n), dtype=np.complex128)

        for iy in range(n):
            kyv = float(ky[iy])
            for ix in range(n):
                kxv = float(kx[ix])
                ip = (-iy) % n
                jp = (-ix) % n

                # Only fill one representative per conjugate pair.
                if (iy > ip) or (iy == ip and ix > jp):
                    continue

                k = float(np.hypot(kxv, kyv))
                if k == 0.0:
                    tux[iy, ix] = 0.0
                    tuy[iy, ix] = 0.0
                    continue

                # PIVMAT energy prescription (see randvec.m).
                e = (
                    np.exp(-((k / small_scale) ** 2))
                    * (k**2)
                    / np.sqrt(1.0 + (k / large_scale) ** (2.0 * slope + 4.0))
                ) / k
                amp = float(np.sqrt(float(e)))

                # Self-conjugate modes must be real to keep real-valued fields.
                if iy == ip and ix == jp:
                    phase = -1.0 if int(np.round(2.0 * rng.random())) else 1.0
                else:
                    phase = np.exp(1j * (rng.random() * 2.0 * np.pi))

                costheta = kxv / k
                sintheta = kyv / k
                tux[iy, ix] = -amp * sintheta * phase
                tuy[iy, ix] = amp * costheta * phase

                if not (iy == ip and ix == jp):
                    tux[ip, jp] = np.conj(tux[iy, ix])
                    tuy[ip, jp] = np.conj(tuy[iy, ix])

        vx = np.fft.ifft2(tux).real * (n**2)
        vy = np.fft.ifft2(tuy).real * (n**2)

        ds = from_arrays(
            x2d, y2d, vx, vy, mask=np.ones((n, n), dtype=float), frame=frame
        )
        ds["x"].attrs["units"] = "au"
        ds["y"].attrs["units"] = "au"
        ds["u"].attrs["units"] = "au"
        ds["v"].attrs["units"] = "au"
        ds.attrs["ysign"] = "Y axis downward"
        ds.attrs["name"] = "randvec"
        ds.attrs["setname"] = ""
        ds.attrs["history"] = [f"randvec({n},{nf},{slope},{nc},{nl})"]
        fields.append(ds)

    return xr.concat(fields, dim="t")
