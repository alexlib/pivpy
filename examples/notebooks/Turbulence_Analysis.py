import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr

    import pivpy.pivpy  # noqa: F401 (registers the .piv accessor)
    from pivpy import graphics, schema

    return graphics, mo, np, plt, schema, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Turbulence analysis with PIVPy

    Explore an idealized shear layer with two synthetic PIV datasets. A
    three-component ensemble illustrates Reynolds stresses, turbulent kinetic energy
    (TKE), anisotropy, and vortex identification. A time-resolved two-component
    sequence illustrates spectra and autocorrelation.

    The fields are generated in the notebook so you can rerun the analysis or
    change the flow parameters. [uPrime](https://cmdrryder.github.io/uPrime/)
    inspired several PIVPy analysis features used here.
    """)


@app.cell
def _(np, schema):
    def synthetic_shear_layer(frames, *, sample_rate=None):
        """Make a wave along an idealized shear layer on a rectilinear PIV grid."""
        x = np.linspace(-0.045, 0.045, 121)
        y = np.linspace(-0.024, 0.024, 81)
        t = np.arange(frames)
        elapsed = t if sample_rate is None else t / sample_rate
        cycle = (
            2 * np.pi * t / frames if sample_rate is None else 2 * np.pi * 250 * elapsed
        )

        X, Y = x[None, :, None], y[:, None, None]
        phase = 2 * np.pi * X / 0.018 - cycle
        envelope = np.exp(-(((Y + 0.005) / 0.011) ** 2))
        u = 1.8 + 0.65 * np.tanh((Y + 0.005) / 0.004)
        u = u + 0.8 * envelope * np.sin(phase) + 0.12 * np.cos(5 * cycle)
        v = 0.65 * envelope * np.cos(phase) + 0.08 * np.sin(3 * cycle + Y / 0.010)

        components = {}
        if sample_rate is None:
            components["w"] = 0.55 * envelope * np.sin(2 * phase + Y / 0.006)
        ds = schema.build_dataset(
            x,
            y,
            u,
            v,
            t=elapsed,
            delta_t=0 if sample_rate is None else 1 / sample_rate,
            **components,
        )
        for axis in ("x", "y"):
            ds[axis].attrs["units"] = "m"
        for component in ("u", "v", *components):
            ds[component].attrs["units"] = "m/s"
        ds.t.attrs["units"] = "frame" if sample_rate is None else "s"
        schema.validate(ds)
        return ds

    stereo = synthetic_shear_layer(96)
    planar = synthetic_shear_layer(192, sample_rate=4000)
    return planar, stereo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stereo PIV · mean flow, stresses, and TKE

    The arrows show the in-plane ensemble mean. The colors show its in-plane speed.
    Use the stress selector to compare normal and shear covariances or view
    \(k=\tfrac12(\overline{u'^2}+\overline{v'^2}+\overline{w'^2})\).
    The covariances use the velocity fluctuations about the local ensemble mean.
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stereo PIV · vortex centers

    \(\Gamma_2\) measures local rotation relative to neighborhood motion in the
    measurement plane. The map counts the fraction of the stereo snapshots where a
    connected region with \(|\Gamma_2|\ge 2/\pi\) had its peak at a grid point.
    Crosses mark the peaks in the selected snapshot on the grid points that
    are valid in every frame. The color is a center
    frequency per grid point. Moving centers can leave a broad, low-frequency
    footprint even when vortices appear in many frames.
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## High-speed planar PIV · spatial and temporal scales

    The Hann-windowed 2D FFT uses streamwise fluctuations on an interior rectangle
    with complete coverage, so the masked boundary does not enter the FFT. The
    curve averages over snapshots and groups spatial power by radial wavenumber in
    rad/m. It describes variation across the plane.

    The probe plots describe variation over **time**. The velocity trace uses elapsed
    time at the prescribed 4 kHz sampling rate. PIVPy estimates
    a one-sided temporal spectrum in Hz. The autocorrelation uses the mean-subtracted
    probe trace and normalizes by its zero-lag value. With 192 frames (48 ms at
    4 kHz), use both estimates to explore the sample rather than infer a precise
    characteristic frequency or correlation time. Compare the spectrum with the
    prescribed 250 Hz wave.
    """)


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


if __name__ == "__main__":
    app.run()
