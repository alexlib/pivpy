import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PIVlab → pivpy demo

    Read a **PIVlab** result (`.mat` / `.txt`, old PIVlab *or*
    PIVlab ≥2.x `mat_file_save`/`file_save`) with `pivpy.io`, and
    display it **exactly like any other pivpy source**.

    Semantics:

    * **known feature** provided by PIVlab (e.g. `vort` /
      `vorticity`, `typevector`, calibration `calxy`/`caluv`/`calu`/
      `calv`, `units`/`info`, PIVlab-derived `divergence`,
      `q_criterion`, …) → **imported verbatim** and can be plotted;
    * **feature not known / not provided** → pivpy loads the velocity
      fields `u`,`v`,`x`,`y`,`chc` and **calculates + plots it with
      pivpy** (`ds.piv.vec2scal(...)`, `ds.piv.plot(...)`,
      `graphics.showf(...)`) — no PIVlab-specific plotting.

    Switch the **feature** below; PIVlab-provided features are used
    directly, unknown ones are computed from velocity.
    """)


@app.cell
def _():
    import pathlib
    from importlib.resources import files

    import matplotlib.pyplot as plt
    import numpy as np

    import pivpy.pivpy  # noqa: F401  (register the .piv accessor)
    from pivpy import graphics, io, schema

    return files, graphics, io, np, pathlib, plt, schema


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 1. choose a PIVlab result
    "
        "Bundled fixture, or point `PIVLAB_PATH` at any PIVlab "
        "`.mat` / `.txt` export.
    """)


@app.cell
def _(files, mo, pathlib):
    _bundled = pathlib.Path(files("pivpy").joinpath("data/pivlab/test_pivlab.mat"))
    pivlab_path = mo.ui.text(value=str(_bundled), label="PIVlab result path")
    pivlab_path
    return (pivlab_path,)


@app.cell
def _(io, pathlib, pivlab_path, schema):
    pivlab_file = pathlib.Path(pivlab_path.value)
    reader = io.PIVLabReader()

    # Same entry points as any other source; format auto-detected.
    ds = io.read_piv(pivlab_file)  # == io.load_pivlab(pivlab_file)

    # PIVlab results are mapped to pivpy's canonical schema...
    schema.validate(ds)

    print("reader.can_read:", reader.can_read(pivlab_file))
    print("metadata:", reader.read_metadata(pivlab_file))
    print("dims:", dict(ds.sizes))
    print("data_vars:", list(ds.data_vars))  # u,v,chc + known PIVlab features
    print("attrs:", {k: v for k, v in ds.attrs.items() if k != "files"})
    return (ds,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 2. raw velocity field — identical API to any other source
    "
        "`ds.piv.plot()` / `graphics.showf`; nothing PIVlab-specific.
    """)


@app.cell
def _(ds, plt):
    fig_vectors, _ax = ds.piv.plot(background=None, title="PIVlab velocity")
    fig_vectors.set_size_inches(7, 5)
    plt.gca()
    fig_vectors


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 3. feature selector: known feature → import; "
        "unknown → compute with pivpy
    "
        "Choose any pivpy property. If PIVlab provided it (e.g. `vort`, "
        "`vorticity`, `divergence`), the **imported** value is used; "
        "otherwise it is **calculated from velocity** with pivpy.
    """)


@app.cell
def _(mo):
    feature = mo.ui.dropdown(
        options=[
            "vorticity",
            "vort",
            "curl",
            "w",  # vorticity
            "mag",
            "speed",
            "kinetic_energy",
            "ke",  # magnitude / KE
            "divergence",
            "div",
            "strain",
            "max_shear",
            "shear_strain",
            "q_criterion",
            "q",
            "okubo_weiss",
            "q_ow",
            "gamma1",
            "gamma2",
            "acceleration",
            "accel",
            "tke",
            "reynolds_stress",
            "rms",
            "dissipation",
            "dissip",
            "chc",
            "typevector",  # canonical + PIVlab-provided
        ],
        value="vorticity",
        label="feature (known -> import; unknown -> compute with pivpy)",
    )
    feature
    return (feature,)


@app.cell
def _(ds, feature, mo):
    name = feature.value
    alias = {
        "vort": "vorticity",
        "curl": "vorticity",
        "w": "vorticity",
        "div": "divergence",
        "ke": "kinetic_energy",
        "ken": "kinetic_energy",
        "speed": "mag",
        "q": "q_criterion",
        "q_ow": "okubo_weiss",
        "accel": "acceleration",
        "dissip": "dissipation",
    }
    canonical = alias.get(name, name)

    provided_by_pivlab = name in ds or canonical in ds  # known, imported
    if name in ("chc", "typevector"):
        provided_by_pivlab = name in ds

    if name in ds:  # known PIVlab feature -> use imported
        scalar_name = name
        source_ds = ds
        note = f"**imported from PIVlab** (`{name}`)"
    elif canonical in ds:  # known PIVlab feature (canonical name)
        scalar_name = canonical
        source_ds = ds
        note = f"**imported from PIVlab** (`{canonical}`)"
    elif name == "vorticity" and "vort" in ds:  # PIVlab calls vorticity 'vort'
        scalar_name = "vort"
        source_ds = ds
        note = "**imported from PIVlab** (`vort` = vorticity)"
    elif canonical == "vorticity" and "vorticity" in ds:
        scalar_name = "vorticity"
        source_ds = ds
        note = "**imported from PIVlab** (`vorticity`)"
    elif name in ("chc",):  # canonical validity
        scalar_name = "chc"
        source_ds = ds
        note = "**canonical validity `chc`** (from PIVlab typevector)"
    elif name in ("mag", "speed"):  # velocity magnitude
        scalar_name = "__mag__"
        source_ds = ds
        note = "**not provided by PIVlab -> computed with pivpy** velocity magnitude"
    else:  # unknown -> load velocity + compute with pivpy
        scalar_name = name
        source_ds = ds.copy().piv.vec2scal(canonical, name=name)  # don't mutate ds
        note = f"**not provided by PIVlab -> computed with pivpy** `vec2scal('{canonical}')`"

    mo.md(
        f"**feature = `{name}`** — {note}. "
        f"PIVlab provided it directly: `{provided_by_pivlab}`."
    )
    return scalar_name, source_ds


@app.cell
def _(np, plt, scalar_name, source_ds):
    import xarray as xr

    _s = source_ds
    if scalar_name == "__mag__":  # velocity magnitude, computed
        _val = np.sqrt(_s["u"] ** 2 + _s["v"] ** 2).values
        _da = xr.DataArray(_val, dims=("y", "x", "t"), name="mag")
        _x = _s["x"].values
        _y = _s["y"].values
    else:
        _da = (
            _s[scalar_name].isel(t=0)
            if "t" in _s[scalar_name].dims
            else _s[scalar_name]
        )
        _x = _s["x"].values
        _y = _s["y"].values

    fig, ax = plt.subplots(figsize=(7, 5))
    mesh = ax.pcolormesh(_x, _y, _da.values, shading="auto", cmap="RdBu_r")
    plt.colorbar(mesh, ax=ax, label=scalar_name)
    ax.set_aspect("equal")
    ax.set_title(f"feature: {scalar_name}")
    fig


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 4. `graphics.showf` / `piv.plot(background=...)`
    "
        "pivpy resolves the feature the same way for **any** source: "
        "**if the feature is in the dataset use it; otherwise compute it "
        "from velocity with pivpy.**
    """)


@app.cell
def _(ds, feature, graphics):
    _f = feature.value
    _fig, _ax = graphics.showf(ds, background=_f)
    _fig.set_size_inches(7, 5)
    _fig


@app.cell
def _(ds, feature):
    _f = feature.value
    _fig, _ax = ds.piv.plot(background=_f, title=f"background={_f}")
    _fig.set_size_inches(7, 5)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 5. PIVlab known features that were imported
    "
        "Everything PIVlab provided beyond `u,v,x,y,chc`.
    """)


@app.cell
def _(ds):
    known_core = {"u", "v", "x", "y", "chc", "t"}
    extra = [k for k in ds.data_vars if k not in known_core]
    print("PIVlab-provided features imported:", extra or "(none beyond u,v,chc)")
    print(
        "calibration attrs:",
        {
            k: ds.attrs[k]
            for k in ds.attrs
            if k
            in ("calxy", "caluv", "calu", "calv", "info", "units", "source", "ysign")
        },
    )
    ds


if __name__ == "__main__":
    app.run()
