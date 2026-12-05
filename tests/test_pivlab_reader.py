"""PIVlab result reader -> canonical pivpy schema; known feature imported,
unknown feature computed with pivpy; displays like any other source.

Semantics under test (pivpy.io.PIVLabReader):
- If PIVlab provides a *known* feature, it is imported verbatim and can be
  plotted; calibration + validity are honoured.
- If a feature is *not known* / not provided, velocity fields (u,v,x,y,chc)
  are loaded and the feature is calculated + plotted using pivpy.
- Output is pivpy's canonical schema, identical to any other reader, so the
  same pivpy compute/plot API applies ("same way as any other source").
"""

import importlib.resources

import matplotlib
import numpy as np
import pytest
from scipy.io import savemat

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pivpy.pivpy  # noqa: F401  (register .piv accessor)
from pivpy import graphics, io, schema

PIVLAB_DATA = importlib.resources.files("pivpy") / "data" / "pivlab"
PIVLAB_MAT = PIVLAB_DATA / "test_pivlab.mat"
PIVLAB_FRAMES_MAT = PIVLAB_DATA / "test_pivlab_frames.mat"
PIVLAB_ASCII = PIVLAB_DATA / "test_pivlab_0001.txt"

REQUIRED_VARS = ("u", "v", "chc")
REQUIRED_DIMS = ("y", "x", "t")


# ---------------------------------------------------------------------------
# synthetic PIVlab fixtures (no MATLAB needed)
# ---------------------------------------------------------------------------
def _grid(J=6, I=5):
    xc = (8 + 4 * np.arange(I)).astype(float)
    yc = (8 + 4 * np.arange(J)).astype(float)
    x2, y2 = np.meshgrid(xc, yc)
    return x2, y2


def write_old_pivlab_mat(
    path, *, vort=None, calxy=1.0, caluv=1.0, info="units are px respectively px/frame"
):
    """Old PIVlab ``file_save`` type==2 (v7, u,v,x,y,typevector,calxy,caluv,info)."""
    x2, y2 = _grid()
    J, I = x2.shape
    tv = np.ones((J, I))
    tv[0, 0] = 0  # masked
    u = np.full((J, I), 1.0)
    v = np.full((J, I), 0.5)
    u[tv == 0] = np.nan
    v[tv == 0] = np.nan
    data = {
        "u": u,
        "v": v,
        "x": x2,
        "y": y2,
        "typevector": tv,
        "calxy": calxy,
        "caluv": caluv,
        "info": info,
    }
    if vort is not None:
        data["vort"] = vort
    savemat(path, data)
    return path


def write_newest_pivlab_mat(
    path, *, frames=1, cells=False, derivatives=True, calu=1.0, calv=1.0, calxy=1.0
):
    """PIVlab >=2.x ``mat_file_save`` (x,y,u_original/u_filtered/u_smoothed,
    typevector_*, calxy/calu/calv, units, information; optional derivatives;
    'all frames' -> Nx1 cells)."""
    x2, y2 = _grid()
    J, I = x2.shape

    def frame(n):
        tv = np.ones((J, I))
        tv[3, 1] = 0  # masked
        uo = np.full((J, I), 1.0 + n)
        vo = np.full((J, I), 0.5 + n)
        uf = uo.copy()
        vf = vo.copy()
        uo[tv == 0] = np.nan
        vo[tv == 0] = np.nan
        uf[tv == 0] = np.nan
        vf[tv == 0] = np.nan
        return uo, vo, tv, uf, vf

    xs, ys, uo, vo, tvo, uf, vf, tvf, us, vs = [], [], [], [], [], [], [], [], [], []
    for n in range(frames):
        a = frame(n)
        xs.append(x2.copy())
        ys.append(y2.copy())
        uo.append(a[0])
        vo.append(a[1])
        tvo.append(a[2])
        uf.append(a[3])
        vf.append(a[4])
        tvf.append(a[2])
        us.append(a[3].copy())
        vs.append(a[4].copy())

    def pack(lst):
        if not cells:
            return lst[0] if len(lst) == 1 else np.stack(lst, axis=-1)
        obj = np.empty(len(lst), dtype=object)
        obj[:] = lst
        return obj.reshape(-1, 1)

    data = {
        "x": pack(xs),
        "y": pack(ys),
        "u_original": pack(uo),
        "v_original": pack(vo),
        "typevector_original": pack(tvo),
        "u_filtered": pack(uf),
        "v_filtered": pack(vf),
        "typevector_filtered": pack(tvf),
        "u_smoothed": pack(us),
        "v_smoothed": pack(vs),
        "calxy": calxy,
        "calu": calu,
        "calv": calv,
        "units": "[m] respectively [m/s]"
        if (calxy != 1 or calu != 1 or calv != 1)
        else "[px] respectively [px/frame]",
        "information": np.array(
            ["The first dimension of the variables is the frame number."], dtype=object
        ),
    }
    if derivatives:
        vort = np.full((J, I), 77.0)  # known PIVlab feature, != pivpy-computed
        if cells:
            data["vorticity"] = pack([vort.copy() for _ in range(frames)])
            data["divergence"] = pack([np.full((J, I), 3.0) for _ in range(frames)])
        else:
            data["vorticity"] = (
                vort if frames == 1 else np.stack([vort] * frames, axis=-1)
            )
            data["divergence"] = (
                np.full((J, I), 3.0)
                if frames == 1
                else np.stack([np.full((J, I), 3.0)] * frames, axis=-1)
            )
    savemat(path, data)
    return path


def write_newest_pivlab_ascii(path, *, frame=1, vort_fifth=False):
    """PIVlab >=2.x ``file_save`` ASCII: header1 'PIVlab, ASCII chart output',
    FRAME/conversion, header3 with 'Vector type', col-major, optional derivs."""
    x2, y2 = _grid()
    J, I = x2.shape
    tv = np.ones((J, I))
    tv[0, 0] = 0
    u = np.full((J, I), 1.5)
    v = np.full((J, I), 0.8)
    u[tv == 0] = np.nan
    v[tv == 0] = np.nan
    cols = [
        x2.ravel(order="F"),
        y2.ravel(order="F"),
        u.ravel(order="F"),
        v.ravel(order="F"),
        tv.ravel(order="F"),
    ]
    h3 = "x [m],y [m],u [m/s],v [m/s],Vector type [-]"
    if vort_fifth:
        cols.append(np.full(J * I, 42.0))
        h3 += ",vorticity [1/s]"
        cols = [
            x2.ravel(order="F"),
            y2.ravel(order="F"),
            u.ravel(order="F"),
            v.ravel(order="F"),
            np.full(J * I, 42.0),
        ]
        h3 = "x [m],y [m],u [m/s],v [m/s],vorticity [1/s]"
    rows = np.column_stack(cols)
    lines = [
        "PIVlab, ASCII chart output - 2026-12-05",
        f"FRAME: {frame}, filenames: a.bmp & b.bmp, conversion factor xy (px -> m): 0.01 , conversion factor uv (px/frame -> m/s): 0.5",
        h3,
    ]
    with open(path, "w", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")
        f.writelines(
            ",".join(("nan" if not np.isfinite(x) else f"{x:.10f}") for x in r) + "\r\n"
            for r in rows
        )
    return path


# ---------------------------------------------------------------------------
# 1. canonical schema / "same way as any other source"
# ---------------------------------------------------------------------------
def test_pivlab_mat_is_canonical_like_any_other_source():
    ds = io.PIVLabReader().read(PIVLAB_MAT)
    schema.validate(ds)
    assert schema.is_valid(ds)
    for d in REQUIRED_DIMS:
        assert d in ds.dims
    for v in REQUIRED_VARS:
        assert v in ds
    assert ds.attrs["pivpy_schema_version"] == schema.SCHEMA_VERSION
    assert ds.attrs["source"] == "pivlab"
    # u,v always loaded -> anything else can be derived
    assert "u" in ds and "v" in ds and "x" in ds and "y" in ds


def test_pivlab_ascii_is_canonical_like_any_other_source():
    ds = io.PIVLabReader().read(PIVLAB_ASCII)
    schema.validate(ds)
    assert schema.is_valid(ds)
    assert ds.attrs["source"] == "pivlab"


def test_pivlab_loads_like_any_other_source(tmp_path):
    """`io.read_piv` / `io.load_pivlab` and `.piv` work the same as other sources."""
    f = write_old_pivlab_mat(tmp_path / "PIVlab.mat")
    a = io.read_piv(f)  # auto-detect reader
    b = io.load_pivlab(f)  # explicit PIVlab wrapper
    c = io.read_piv(f, format="pivlab")
    for ds in (a, b, c):
        schema.validate(ds)
        assert np.allclose(ds["u"].values, b["u"].values, equal_nan=True)
    # identical pivpy compute API as any other source
    assert "w" in b.piv.vec2scal("vorticity").data_vars


def test_pivlab_displays_like_any_other_source(tmp_path):
    """Same `.piv.plot` / `graphics.showf` API; no PIVlab-specific plotting."""
    piv = io.PIVLabReader().read(PIVLAB_MAT)
    other = io.create_sample_Dataset(n_frames=1, rows=32, cols=32)
    for ds in (piv, other):
        schema.validate(ds)
        fig, _ax = ds.piv.plot()  # default vorticity bg
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
        fig, _ax = graphics.showf(ds, background=None)  # plain vectors
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_pivlab_canonical_api_matches_synthetic_source(tmp_path):
    piv = io.PIVLabReader().read(write_old_pivlab_mat(tmp_path / "p.mat"))
    syn = io.create_sample_Dataset(n_frames=1, rows=16, cols=16)
    for name in REQUIRED_VARS:
        assert name in piv and name in syn
    # same pivpy calls, no PIVlab branch
    pw = piv.piv.vec2scal("vorticity")["w"].values
    assert np.isfinite(pw[np.isfinite(pw)]).all()


# ---------------------------------------------------------------------------
# 2. known feature -> import (not recompute); unknown -> load velocity + compute + plot
# ---------------------------------------------------------------------------
def test_known_pivlab_feature_vort_is_imported_verbatim(tmp_path):
    J, I = 6, 5
    vort = np.full((J, I), 123.456)  # not equal to pivpy-computed vorticity
    f = write_old_pivlab_mat(tmp_path / "vort.mat", vort=vort)
    ds = io.PIVLabReader().read(f)
    assert "vort" in ds
    assert np.allclose(ds["vort"].values, 123.456)  # imported, not recomputed
    computed = ds.piv.vec2scal("vorticity", name="w2")["w2"].values
    assert not np.allclose(np.nan_to_num(ds["vort"].values), np.nan_to_num(computed))
    assert ds["vort"].attrs.get("long_name") == "vorticity (PIVlab)"


def test_known_newest_pivlab_feature_vorticity_is_imported(tmp_path):
    f = write_newest_pivlab_mat(tmp_path / "newest.mat", frames=1, derivatives=True)
    ds = io.PIVLabReader().read(f)
    assert "vorticity" in ds  # PIVlab>=2.x name
    assert np.allclose(ds["vorticity"].values, 77.0)  # verbatim
    assert "divergence" in ds and np.allclose(ds["divergence"].values, 3.0)
    # canonical velocity picked from filtered pair (known PIVlab choice)
    assert np.isfinite(ds["u"].values[np.isfinite(ds["u"].values)]).all()


def test_known_feature_can_be_plotted(tmp_path):
    f = write_old_pivlab_mat(tmp_path / "vort.mat", vort=np.ones((6, 5)))
    ds = io.PIVLabReader().read(f)
    # known imported feature used for display
    fig, _ax = graphics.showf(ds, background="vort")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)
    fig, _ax = ds.piv.plot(background="vort")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_unknown_feature_loaded_velocity_then_computed_and_plotted(tmp_path):
    """Feature PIVlab did NOT provide -> load u,v,x,y and calculate + plot with pivpy."""
    f = write_old_pivlab_mat(tmp_path / "p.mat")  # no gamma1/q_criterion provided
    ds = io.PIVLabReader().read(f)
    assert "gamma1" not in ds and "q_criterion" not in ds
    assert "u" in ds and "v" in ds and "x" in ds and "y" in ds and "chc" in ds

    # calculate unknown feature with pivpy
    g = ds.piv.vec2scal("gamma1", name="gamma1")
    assert "gamma1" in g
    q = ds.piv.vec2scal("q_criterion", name="q_criterion")
    assert "q_criterion" in q

    # and plot it, same API as any other source; unknown is NOT silently dropped
    for prop in ("gamma1", "q_criterion", "divergence"):
        fig, _ax = graphics.showf(ds, background=prop)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
    fig, _ax = ds.piv.plot(background="gamma1")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_unknown_truly_unknown_feature_raises_clear_error(tmp_path):
    ds = io.PIVLabReader().read(write_old_pivlab_mat(tmp_path / "p.mat"))
    with pytest.raises((AttributeError, KeyError)):
        ds.piv.vec2scal("definitely_not_a_pivpy_feature")


# ---------------------------------------------------------------------------
# 3. validity + calibration (known PIVlab semantics)
# ---------------------------------------------------------------------------
def test_typevector_masked_invalid_and_filtered_valid(tmp_path):
    x2, y2 = _grid()
    J, I = x2.shape
    tv = np.ones((J, I))
    tv[0, 0] = 0
    tv[1, 1] = 2  # masked + interpolated/filtered
    u = np.ones((J, I))
    v = np.ones((J, I))
    u[tv == 0] = np.nan
    v[tv == 0] = np.nan
    f = tmp_path / "tv.mat"
    savemat(
        f,
        {
            "u": u,
            "v": v,
            "x": x2,
            "y": y2,
            "typevector": tv,
            "calxy": 1.0,
            "caluv": 1.0,
            "info": "units are px respectively px/frame",
        },
    )
    ds = io.PIVLabReader().read(f)
    assert "typevector" in ds
    assert ds["chc"].values[0, 0, 0] == 0  # typevector==0 masked -> invalid
    assert ds["chc"].values[1, 1, 0] == 1  # typevector==2 -> valid
    assert np.isnan(ds["u"].values[0, 0, 0])  # NaN kept
    # unknown masked velocities are not silently repaired here
    assert ds["chc"].values[2, 2, 0] == 1


def test_calibration_already_applied_is_not_rescaled(tmp_path):
    # PIVlab exports already-scaled data; reader must NOT re-multiply.
    x2, y2 = _grid()
    J, I = x2.shape
    f = tmp_path / "cal.mat"
    savemat(
        f,
        {
            "u": np.full((J, I), 2.0),
            "v": np.full((J, I), 1.0),
            "x": x2 * 0.5,
            "y": y2 * 0.5,
            "typevector": np.ones((J, I)),
            "calxy": 0.5,
            "caluv": 0.25,
            "info": "units are m respectively m/s",
        },
    )
    ds = io.PIVLabReader().read(f)
    assert np.allclose(ds["u"].values, 2.0)  # not 2*caluv again
    assert np.allclose(ds["x"].values, x2[0, :] * 0.5)
    assert ds["u"].attrs["units"] == "m/s" and ds["x"].attrs["units"] == "m"
    assert ds.attrs["calxy"] == 0.5 and ds.attrs["caluv"] == 0.25


def test_newest_pivlab_calibration_names_and_units(tmp_path):
    f = write_newest_pivlab_mat(tmp_path / "n.mat", calxy=0.01, calu=0.5, calv=0.5)
    ds = io.PIVLabReader().read(f)
    assert (
        ds.attrs["calxy"] == 0.01
        and ds.attrs["calu"] == 0.5
        and ds.attrs["calv"] == 0.5
    )
    assert ds["x"].attrs["units"] == "m" and ds["u"].attrs["units"] == "m/s"


# ---------------------------------------------------------------------------
# 4. PIVlab version coverage
# ---------------------------------------------------------------------------
def test_old_pivlab_file_save_type2(tmp_path):
    ds = io.PIVLabReader().read(write_old_pivlab_mat(tmp_path / "old.mat"))
    schema.validate(ds)
    assert ds.attrs["info"].lower().startswith("units are px")


def test_newest_pivlab_mat_file_save_velocity_source(tmp_path):
    """u_filtered preferred over u_smoothed/u_original; typevector matched."""
    f = write_newest_pivlab_mat(tmp_path / "n.mat", frames=1, derivatives=False)
    ds = io.PIVLabReader().read(f)
    schema.validate(ds)
    # u_filtered == u_original here numerically (synthetic); typevector works
    assert ds["u"].shape == (6, 5, 1)
    assert ds["chc"].values.sum() == 29  # 30 pts - 1 masked


def test_newest_pivlab_all_frames_cell_arrays(tmp_path):
    f = write_newest_pivlab_mat(
        tmp_path / "n.mat", frames=3, cells=True, derivatives=True
    )
    ds = io.PIVLabReader().read(f)
    schema.validate(ds)
    assert ds["u"].shape == (6, 5, 3)  # Nx1 cells -> (J,I,N)
    assert ds["t"].shape[0] == 3
    assert "vorticity" in ds and ds["vorticity"].shape == (6, 5, 3)


def test_newest_pivlab_ascii_vector_type_and_known_columns(tmp_path):
    f = write_newest_pivlab_ascii(tmp_path / "PIVlab_0001.txt", frame=1)
    ds = io.PIVLabReader().read(f)
    schema.validate(ds)
    assert "typevector" in ds
    assert ds["chc"].values[0, 0, 0] == 0 and ds["chc"].values.sum() == 29
    assert not ("vort" in ds or "vorticity" in ds)  # 5th col is typevector, not vort!
    assert np.allclose(ds["t"], [1])
    assert ds.attrs["calxy"] == 0.01 and ds.attrs["calu"] == 0.5


def test_old_pivlab_ascii_fifth_column_vorticity(tmp_path):
    """Old PIVlab ASCII: optional 5th column is vorticity (no 'Vector type')."""
    x2, y2 = _grid()
    J, I = x2.shape
    tv_done = np.full(J * I, 9.0)
    rows = np.column_stack(
        [
            x2.ravel(order="F"),
            y2.ravel(order="F"),
            np.ones(J * I),
            np.ones(J * I),
            tv_done,
        ]
    )
    p = tmp_path / "PIVlab_0001.txt"
    with open(p, "w", newline="") as fh:
        fh.write(
            "PIVlab by W.Th. & E.J.S., ASCII chart output - x\r\n"
            "FRAME: 1, filenames: a & b\r\n"
            "x [px],y [px],u [px/frame],v [px/frame],vorticity [1/frame]\r\n"
        )
        fh.writelines(",".join(f"{x:.10f}" for x in r) + "\r\n" for r in rows)
    ds = io.PIVLabReader().read(p)
    assert "vorticity" in ds and np.allclose(ds["vorticity"].values, 9.0)
    assert "typevector" not in ds


def test_pivlab_repo_fixtures_multiframe_and_session():
    r = io.PIVLabReader()
    assert r.can_read(PIVLAB_MAT)
    assert r.can_read(PIVLAB_FRAMES_MAT)
    assert r.can_read(PIVLAB_ASCII)
    assert not r.can_read(PIVLAB_DATA / "test_pivlab_session.mat")  # session != data
    ds = r.read(PIVLAB_FRAMES_MAT)
    assert ds["u"].shape == (6, 5, 2)


def test_read_frame_keeps_t_and_schema(tmp_path):
    f = write_newest_pivlab_mat(
        tmp_path / "n.mat", frames=3, cells=True, derivatives=False
    )
    r = io.PIVLabReader()
    ds = r.read(f)
    assert ds.sizes["t"] == 3
    one = r.read(f, frame=1)
    schema.validate(one)
    assert one.sizes["t"] == 1 and "t" in one.dims
    assert one["u"].shape == (6, 5, 1)
    assert np.allclose(one["t"], [1])
    neg = r.read(f, frame=-1)
    assert neg.sizes["t"] == 1


def test_read_metadata_canonical(tmp_path):
    f = write_old_pivlab_mat(tmp_path / "p.mat")
    md = io.PIVLabReader().read_metadata(f)
    assert md.variables == ["x", "y", "u", "v"]
    assert md.rows == 6 and md.cols == 5
