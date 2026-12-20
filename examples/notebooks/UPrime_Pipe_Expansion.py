import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import re
    from pathlib import Path
    from zipfile import ZipFile

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr

    import pivpy.pivpy  # noqa: F401 (registers the .piv accessor)
    from pivpy import graphics, schema

    return Path, ZipFile, graphics, mo, np, plt, re, schema, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Pipe-expansion PIV with PIVPy

    Explore the [uPrime sample from Jibu Tom Jose and Omri Ram](https://doi.org/10.5281/zenodo.19539711).
    The **100 stereo snapshots (2D3C)** give three-component ensemble statistics on a
    measurement plane. The **200 high-speed planar snapshots (2D2C)** provide a short
    time series at **8,000 Hz**. Use the stereo sequence at 15 Hz as an ensemble.

    Download **Sample Datasets.zip** (164 MB) from Zenodo and enter its path below.
    The notebook reads the Tecplot ASCII frames directly from the ZIP and reports the
    grid and coverage. It can take a few seconds to load both series.

    PIVPy's TKE budget, convergence, vortex detection, 2D FFT, stress/TKE variants,
    and anisotropy features were inspired by uPrime and implemented independently.
    This notebook uses the experimental sample for exploration. The known-answer
    checks in the [uPrime core example](https://github.com/CmdrRyder/uPrime/blob/main/examples/core_api_example.py)
    use synthetic fields. See the [uPrime manual](https://cmdrryder.github.io/uPrime/)
    for POD, TR-POD, and DMD workflows.
    """)
    return


@app.cell
def _(Path, mo):
    _sample = Path(__file__).resolve().parent / "_generated/uprime/Sample Datasets.zip"
    archive_path = mo.ui.text(
        value=str(_sample), label="Zenodo ZIP path", full_width=True
    ).form(submit_button_label="Load archive")
    archive_path
    return (archive_path,)


@app.cell
def _(ZipFile, np, re, schema):
    def load_series(archive, folder, components, frame_count, sample_rate=None):
        """Read the published Tecplot POINT layout into the PIVPy schema."""
        columns = (
            "x [mm]",
            "y [mm]",
            *(f"Velocity {c} [m/s]" for c in components),
            "isValid",
        )
        with ZipFile(archive) as zip_file:
            names = sorted(
                name
                for name in zip_file.namelist()
                if name.startswith(f"Sample Datasets/{folder}/")
                and name.endswith(".dat")
            )
            if len(names) != frame_count:
                raise ValueError(
                    f"{folder}: expected {frame_count} frames, found {len(names)}."
                )

            for i, name in enumerate(names):
                with zip_file.open(name) as stream:
                    _title, variables, zone, _time = (
                        stream.readline().decode() for _ in range(4)
                    )
                    shape = re.search(r"\bI=(\d+),\s*J=(\d+),\s*F=POINT", zone)
                    if (
                        shape is None
                        or tuple(re.findall(r'"([^"]+)"', variables)) != columns
                    ):
                        raise ValueError(f"Unexpected Tecplot header in {name}.")
                    nx, ny = map(int, shape.groups())
                    table = np.loadtxt(stream).reshape(ny, nx, len(columns))

                # Tecplot lists the top row first. Convert mm to m and order y ascending.
                table = table[::-1]
                frame_x, frame_y = table[0, :, 0] / 1000, table[:, 0, 1] / 1000
                if i == 0:
                    x, y = frame_x, frame_y
                    shape = (ny, nx, frame_count)
                    velocity = {c: np.empty(shape) for c in components}
                    valid = np.empty(shape)
                if (
                    not np.array_equal(frame_x, x)
                    or not np.array_equal(frame_y, y)
                    or not np.allclose(table[..., 0] / 1000, x[None, :])
                    or not np.allclose(table[..., 1] / 1000, y[:, None])
                ):
                    raise ValueError(f"Nonmatching rectilinear grid in {name}.")

                values = table[..., 2:-1]
                good = (table[..., -1] == 1) & np.isfinite(values).all(axis=-1)
                valid[..., i] = good
                for j, component in enumerate(components):
                    velocity[component][..., i] = np.where(good, values[..., j], np.nan)

        # The high-speed SOLUTIONTIME header repeats across frames. Reconstruct
        # elapsed time from consecutive filenames and the documented sample rate.
        frames = np.arange(frame_count)
        ds = schema.build_dataset(
            x,
            y,
            chc=valid,
            files=names,
            t=frames if sample_rate is None else frames / sample_rate,
            delta_t=0 if sample_rate is None else 1 / sample_rate,
            **velocity,
        )
        for c in components:
            ds[c].attrs["units"] = "m/s"
        for axis in ("x", "y"):
            ds[axis].attrs["units"] = "m"
        ds.t.attrs["units"] = "frame" if sample_rate is None else "s"
        schema.validate(ds)
        return ds

    return (load_series,)


@app.cell
def _(Path, archive_path, load_series, mo):
    _archive = Path(archive_path.value or archive_path.element.value).expanduser()
    mo.stop(
        not _archive.is_file(),
        mo.md("Enter the path to the Zenodo ZIP and select **Load archive**."),
    )
    stereo = load_series(_archive, "Stereo", ("u", "v", "w"), 100)
    planar = load_series(_archive, "High-Speed", ("u", "v"), 200, sample_rate=8000)
    mo.md(
        f"| Series | Grid (x × y) | Snapshots | Points valid in every frame |\n"
        f"| --- | ---: | ---: | ---: |\n"
        f"| Stereo | {stereo.sizes['x']} × {stereo.sizes['y']} | {stereo.sizes['t']} | "
        f"{float(stereo.chc.min('t').mean()):.1%} |\n"
        f"| High-speed | {planar.sizes['x']} × {planar.sizes['y']} | {planar.sizes['t']} | "
        f"{float(planar.chc.min('t').mean()):.1%} |"
    )
    return planar, stereo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stereo PIV · mean flow, stresses, and TKE

    The arrows show the in-plane ensemble mean. The colors show its in-plane speed.
    Use the stress selector to compare normal and shear covariances or view
    \(k=\tfrac12(\overline{u'^2}+\overline{v'^2}+\overline{w'^2})\).
    The covariances use the velocity fluctuations about the local ensemble mean.
    Invalid vectors are masked before averaging, including zero placeholders.
    """)
    return


@app.cell
def _(stereo):
    stereo_mean = stereo.mean("t", keep_attrs=True)
    stresses = stereo.piv.reynolds_stresses()
    tke = 0.5 * (stresses["u'u'"] + stresses["v'v'"] + stresses["w'w'"])
    return stereo_mean, stresses, tke


@app.cell
def _(plt, stereo_mean):
    _fig, _ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    stereo_mean.piv.plot(
        ax=_ax,
        background="speed",
        streamlines=False,
        quiver_key=False,
        blur=0,
        cbar_label="In-plane speed [m/s]",
        title="Stereo ensemble mean",
    )
    _fig
    return


@app.cell
def _(mo, stresses):
    stress = mo.ui.dropdown(
        options=["TKE", *stresses.data_vars], value="TKE", label="Stereo statistic"
    )
    stress
    return (stress,)


@app.cell
def _(np, plt, stress, stresses, tke):
    _name = stress.value
    _field = tke if _name == "TKE" else stresses[_name]
    _signed = _name in {"u'v'", "u'w'", "v'w'"}
    _limit = float(np.nanpercentile(np.abs(_field), 99))
    _fig, _ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    _field.plot.pcolormesh(
        ax=_ax,
        cmap="RdBu_r" if _signed else "viridis",
        vmin=-_limit if _signed else 0,
        vmax=_limit,
        cbar_kwargs={"label": "m²/s²"},
    )
    _ax.set(title=_name, xlabel="x [m]", ylabel="y [m]", aspect="equal")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stereo PIV · anisotropy, convergence, and the TKE budget

    Assemble the full stress matrix \(R_{ij}=\overline{u_i'u_j'}\) using the six
    covariances above. With \(b=R/\mathrm{tr}(R)-I/3\), the Lumley plot uses
    \(III=\det b\) and \(-II=\tfrac12\mathrm{tr}(b^2)\). The origin corresponds
    to isotropy. This calculation uses all three measured components. PIVPy's
    `anisotropy_invariants()` currently uses an in-plane approximation.

    The budget maps show terms available from in-plane derivatives on a cropped
    stereo window. The plane leaves out spanwise gradients and pressure transport.
    The example leaves viscosity unspecified, so it displays TKE, production,
    advection, and turbulent transport. Read these as contributions to a partial
    budget. Compare the shear-stress profile across the stereo window with the
    running in-plane TKE estimate at one point as the ensemble grows.
    """)
    return


@app.cell
def _(graphics, np, stresses, xr):
    _r = np.empty((*stresses["u'u'"].shape, 3, 3))
    for _i, _a in enumerate("uvw"):
        for _j, _b in enumerate("uvw"[_i:], start=_i):
            _r[..., _i, _j] = _r[..., _j, _i] = stresses[f"{_a}'{_b}'"]
    _trace = np.trace(_r, axis1=-2, axis2=-1)
    _b = _r / np.where(_trace > 0, _trace, np.nan)[..., None, None] - np.eye(3) / 3
    _good = np.isfinite(_b).all(axis=(-2, -1))
    _invariants = xr.Dataset(
        {
            "III": ("point", np.linalg.det(_b[_good])),
            "neg_II": ("point", 0.5 * (_b[_good] ** 2).sum(axis=(-2, -1))),
        }
    )
    _fig, _ax = graphics.anisotropy_disp(_invariants)
    _ax.set_title("Three-component anisotropy")
    _fig
    return


@app.cell
def _(graphics, np, stereo, tke):
    stereo_window = stereo.sel(x=slice(-0.020, 0.035), y=slice(-0.018, 0.005))
    _budget = stereo_window.piv.tke_budget()
    _expected = tke.sel(x=stereo_window.x, y=stereo_window.y)
    _complete = stereo_window.chc.min("t").astype(bool).values
    np.testing.assert_allclose(_budget.k.values[_complete], _expected.values[_complete])
    _fig, _axes = graphics.tke_budget_disp(
        _budget,
        terms=["k", "production", "advection", "turbulent_transport"],
        figsize=(11, 6),
        cmap="RdBu_r",
    )
    for _ax, _label in zip(
        _axes,
        (
            "TKE [m²/s²]",
            "Production [m²/s³]",
            "Advection [m²/s³]",
            "Turbulent transport [m²/s³]",
        ),
    ):
        _ax.set(title=_label, xlabel="x [m]", ylabel="y [m]", aspect="equal")
    _fig
    return (stereo_window,)


@app.cell
def _(graphics, mo, np, plt, stereo_window):
    _iy = int(np.argmin(abs(stereo_window.y.values)))
    _ix = int(np.argmin(abs(stereo_window.x.values - 0.015)))
    _conv = stereo_window.piv.convergence(quantities=["k"], point=(_iy, _ix))
    _convergence_fig, _ax = graphics.convergence_disp(_conv)
    _ax.set(ylabel="In-plane TKE [m²/s²]", title="Cumulative TKE near (15, 0) mm")

    _profile = stereo_window.piv.stress_line_profile(
        0.015, -0.015, 0.015, 0.004, component="uv"
    )
    _profile_fig, _ax = plt.subplots(figsize=(8, 3), layout="constrained")
    _ax.plot(1000 * _profile.y, _profile.value)
    _ax.axhline(0, color="0.5", linewidth=0.8)
    _ax.set(
        xlabel="y [mm]",
        ylabel="u′v′ ensemble mean [m²/s²]",
        title="Transverse shear-stress profile at x ≈ 15 mm",
    )
    mo.vstack([_convergence_fig, _profile_fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stereo PIV · vortex centers

    \(\Gamma_2\) measures local rotation relative to neighborhood motion in the
    measurement plane. The map counts the fraction of the 100 snapshots where a
    connected region with \(|\Gamma_2|\ge 2/\pi\) had its peak at a grid point.
    Crosses mark the peaks in the selected snapshot on the grid points that
    are valid in every frame. The color is a center
    frequency per grid point. Moving centers can leave a broad, low-frequency
    footprint even when vortices appear in many frames.
    """)
    return


@app.cell
def _(mo, np, stereo_window):
    vortex_threshold = 2 / np.pi
    vortex_probability = stereo_window.piv.vortex_probability(
        threshold=vortex_threshold
    )
    snapshot = mo.ui.slider(
        1, stereo_window.sizes["t"], value=1, label="Stereo snapshot", show_value=True
    )
    snapshot
    return snapshot, vortex_probability, vortex_threshold


@app.cell
def _(graphics, snapshot, stereo_window, vortex_probability, vortex_threshold):
    _frame = stereo_window.isel(t=snapshot.value - 1)
    _complete = stereo_window.chc.min("t") > 0
    _centers = [
        _vortex
        for _vortex in _frame.piv.detect_vortices(threshold=vortex_threshold)
        if _complete.values[_vortex["center"]]
    ]
    _probability = vortex_probability.where(_complete)
    _fig, _ax = graphics.vortex_disp(_probability, _centers, figsize=(8, 4))
    _ax.set(
        title=f"Center frequency with detections from snapshot {snapshot.value}",
        xlabel="x [m]",
        ylabel="y [m]",
        aspect="equal",
    )
    _fig.axes[-1].set_ylabel("Fraction of stereo snapshots")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## High-speed planar PIV · spatial and temporal scales

    The Hann-windowed 2D FFT uses streamwise fluctuations on an interior rectangle
    with complete coverage, so the masked boundary does not enter the FFT. The
    curve averages over snapshots and groups spatial power by radial wavenumber in
    rad/m. It describes variation across the plane.

    The probe plots describe variation over **time**. The velocity trace uses elapsed
    time reconstructed from the documented 8 kHz rate and frame order. PIVPy estimates
    a one-sided temporal spectrum in Hz. The autocorrelation uses the mean-subtracted
    probe trace and normalizes by its zero-lag value. With only 200 frames (25 ms at
    8 kHz), use both estimates to explore the sample rather than infer a precise
    characteristic frequency or correlation time.
    """)
    return


@app.cell
def _(graphics, np, planar):
    _patch = planar.sel(x=slice(0, 0.030), y=slice(-0.010, 0.010))
    if not np.isfinite(_patch.u).all():
        raise ValueError("The spatial FFT requires a complete interior rectangle.")
    _spectrum = _patch.piv.fluct().piv.fft_spectrum(component="u", window="hann")
    _fig, _ax = graphics.fft_spectrum_disp(_spectrum)
    _ax.set(
        xlabel="Radial wavenumber [rad/m]",
        ylabel="Radial FFT power (PIVPy normalization)",
        title="Spatial spectrum of planar u′",
    )
    _fig
    return


@app.cell
def _(mo):
    probe = mo.ui.dropdown(
        options={
            "Near y = 0 mm": (0.015, 0),
            "Near y = −10 mm": (0.015, -0.010),
            "Near y = +15 mm": (0.015, 0.015),
        },
        value="Near y = 0 mm",
        label="Probe at x ≈ 15 mm",
    )
    probe
    return (probe,)


@app.cell
def _(np, planar, plt, probe):
    _x, _y = probe.value
    _point = planar.sel(x=_x, y=_y, method="nearest")
    _x, _y = float(_point.x), float(_point.y)
    _trace = planar.piv.probef(_x, _y, variables=["u"], method="nearest").u
    _esd = planar.piv.probe_esd(_x, _y, variable="u", method="nearest", windows=3)
    _values = _trace.values - _trace.values.mean()
    _correlation = np.correlate(_values, _values, mode="full")[_values.size - 1 :]
    _lags = np.arange(_values.size) * planar.attrs["delta_t"]
    _fig, _axes = plt.subplots(3, 1, figsize=(8, 7), layout="constrained")
    _axes[0].plot(1000 * _trace.t, _trace)
    _axes[0].set(
        xlabel="Elapsed time [ms]",
        ylabel="u [m/s]",
        title=f"Probe at ({1000 * _x:.1f}, {1000 * _y:.1f}) mm",
    )
    _axes[1].semilogy(_esd.f, _esd.esd)
    _axes[1].set(xlabel="Frequency [Hz]", ylabel="ESD [(m/s)²/Hz]")
    _axes[2].plot(1000 * _lags, _correlation / _correlation[0])
    _axes[2].axhline(0, color="0.5", linewidth=0.8)
    _axes[2].set(xlabel="Lag [ms]", ylabel="Autocorrelation", ylim=(-1, 1.05))
    _fig
    return


if __name__ == "__main__":
    app.run()
