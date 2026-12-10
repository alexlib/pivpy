"""tests of pivpy.graphics module"""

import pathlib

from pivpy import graphics, io

# Ensure compatibility with different Python versions (3.9+ has 'files', 3.7 and 3.8 need 'path')
try:
    from importlib.resources import files
except ImportError:
    from importlib.resources import path as resource_path

# For Python 3.9+
try:
    path = files("pivpy") / "data"
except NameError:
    # For Python 3.7 and 3.8
    with resource_path("pivpy", "data") as data_path:
        path = data_path

# Convert to pathlib.Path if not already
path = pathlib.Path(path)

filename = path / "Insight" / "Run000001.T000.D000.P000.H001.L.vec"

# load data
_d = io.load_vec(filename).isel(t=0)


def test_showscal():
    """tests showscal"""
    graphics.showscal(_d, flow_property="curl")


def test_plot():
    """tests high-level plot function and accessor"""
    # 1. Zero effort call
    fig, ax = graphics.plot(_d)
    assert fig is not None
    assert ax is not None

    # 2. Accessor call
    fig2, ax2 = _d.piv.plot(background="mag", streamlines=False)
    assert fig2 is not None
    assert ax2 is not None

    # 3. Vector-only call (no background)
    fig3, ax3 = _d.piv.plot(background=None, title="Custom Title")
    assert fig3 is not None
    assert ax3.get_title() == "Custom Title"

    # 4. Scalar dataset call
    d_scalar = _d.piv.vorticity()
    fig4, _ax4 = graphics.plot(d_scalar[["w"]])
    assert fig4 is not None


def test_plot_quiver_respects_chc_mask():
    """quiver arrows (colored or not) must skip points where chc==0"""
    import numpy as np
    from matplotlib.quiver import Quiver

    d = _d.copy()
    chc = np.ones_like(d["chc"].values)
    chc[:, :3] = 0
    d["chc"] = (d["chc"].dims, chc)

    _fig, ax = graphics.plot(
        d, background=None, color_by="mag", streamlines=False, skip=1
    )
    Q = next(c for c in ax.get_children() if isinstance(c, Quiver))
    masked = Q.Umask.reshape(chc.shape[0], chc.shape[1])
    assert masked[:, :3].all()
    assert not masked[:, 3:].any()


def test_plot_colorbar_not_duplicated_when_redundant():
    """background= and color_by= requesting the same quantity (e.g. both
    "mag") used to draw two stacked, redundant colorbars for one field -
    should draw exactly one. Genuinely different quantities (background=
    "vorticity", color_by="mag") still get their own colorbar each."""
    fig, _ax = graphics.plot(_d, background="mag", color_by="mag", streamlines=False)
    assert len(fig.axes) == 2  # 1 plot axes + 1 colorbar, not 2

    fig2, _ax2 = graphics.plot(
        _d, background="vorticity", color_by="mag", streamlines=False
    )
    assert len(fig2.axes) == 3  # 1 plot axes + 2 colorbars - legitimately different


def test_plot_colorbar_matches_axes_height():
    """the colorbar must match the plot's own rendered height regardless of
    a figure/data aspect-ratio mismatch. Previously sized via
    fig.colorbar(..., shrink=...), which is relative to the axes' nominal
    (pre-aspect="equal"-letterboxing) bounding box - on a figure much
    taller/narrower than the data itself, that came out several times too
    tall. See "Getting the colorbar right" in
    docs_mkdocs/pivpy_visualization.md."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(3, 12)
    )  # deliberately mismatched vs the data's own aspect
    graphics.plot(_d, ax=ax, background="mag", color_by=None, streamlines=False)
    cbar_ax = next(a for a in fig.axes if a is not ax)
    plot_h = ax.get_position().height
    cbar_h = cbar_ax.get_position().height
    assert abs(cbar_h - plot_h) / plot_h < 0.05


def test_animate():
    """tests fast FuncAnimation flow field generation"""
    anim = graphics.animate(_d, interval=50)
    assert anim is not None

    anim2 = _d.piv.animate(interval=50)
    assert anim2 is not None


def test_quiver():
    """tests quiver"""
    graphics.quiver(_d)
    _d.piv.quiver()


def test_streamplot():
    """tests streamplot"""
    graphics.streamplot(_d)
    _d.piv.streamplot()


def test_xarray_plot():
    """tests xarray plot use of pcolormesh"""
    d = _d.piv.vec2scal("curl")
    d["w"].plot.pcolormesh()


def test_histogram():
    """tests histogram"""
    graphics.histogram(_d)


def test_quiver_openpiv_vec():
    """tests quiver of openpiv vec file"""
    filename = path / "openpiv_vec" / "exp1_001_b.vec"
    print(filename, filename.exists())
    _d = io.load_vec(filename)
    _d.isel(t=0).piv.quiver()  # notice the warning


def test_showf():
    """tests showf"""
    graphics.showf(_d)


def test_average():
    """tests average"""
    d = io.create_sample_Dataset()
    d = d.piv.average
    d.piv.quiver()


def test_autocorrelation_plot():
    """tests autocorrelation plot"""
    # Test with default variable 'u' and default spatial_average=True
    graphics.autocorrelation_plot(_d)

    # Test with variable 'v'
    graphics.autocorrelation_plot(_d, variable="v")

    # Test with spatial_average=False (flatten all dimensions)
    graphics.autocorrelation_plot(_d, variable="u", spatial_average=False)

    # Test with accessor
    _d.piv.autocorrelation_plot(variable="u")
    _d.piv.autocorrelation_plot(variable="v", spatial_average=False)


def test_histscal_disp():
    """tests histscal_disp"""
    d = io.create_sample_Dataset(n_frames=3, rows=8, cols=8)
    fig, ax = graphics.histscal_disp(d, variable="u", smooth=0, opt="n")
    assert fig is not None
    assert ax is not None

    # log-y option
    _fig2, ax2 = graphics.histscal_disp(d, variable="u", smooth=0, opt="nl")
    assert ax2.get_yscale() == "log"

    # accessor wrapper
    fig3, ax3 = d.piv.histscal_disp(variable="u", smooth=0, opt="n")
    assert fig3 is not None
    assert ax3 is not None


def test_histvec_disp():
    """tests histvec_disp"""
    d = io.create_sample_Dataset(n_frames=3, rows=8, cols=8)
    fig, ax = graphics.histvec_disp(d, smooth=0, opt="n")
    assert fig is not None
    assert ax is not None

    _fig2, ax2 = graphics.histvec_disp(d, smooth=0, opt="nl")
    assert ax2.get_yscale() == "log"

    fig3, ax3 = d.piv.histvec_disp(smooth=0, opt="n")
    assert fig3 is not None
    assert ax3 is not None


def test_streamscal_defaults_clean():
    """bare streamscal(): picture only - no axes, no colorbar, black opaque streamlines"""
    import numpy as np
    from matplotlib.collections import LineCollection

    fig, ax = graphics.streamscal(_d)
    assert not ax.axison
    assert len(fig.axes) == 1  # no colorbar
    lc = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert lc, "streamlines not drawn"
    assert np.allclose(lc[0].get_color()[0][:3], 0.0)
    assert lc[0].get_alpha() in (None, 1.0)
    # figure is sized to the data aspect, filling the canvas edge to edge
    pos = ax.get_position()
    assert (pos.x0, pos.y0, pos.width, pos.height) == (0.0, 0.0, 1.0, 1.0)

    # accessor, other scalars, colorbar, explicit clim
    fig2, ax2 = _d.piv.streamscal(scalar="speed", colorbar=True, clim=(0, 5), density=1)
    assert len(fig2.axes) == 2
    assert ax2._pivpy_mappable.get_clim() == (0.0, 5.0)


def test_streamscal_speed_defaults_inferno_zero_based():
    """bare streamscal(scalar="speed"): inferno, clim starts at physical zero"""
    _fig, ax = graphics.streamscal(_d, scalar="speed", density=1)
    mesh = ax._pivpy_mappable
    assert mesh.cmap.name == "inferno"
    vmin, vmax = mesh.get_clim()
    assert vmin == 0.0 and vmax > 0


def test_plot_quiver_kwargs_forwarded():
    """plot(**kwargs) reaches the quiver layer (headless streaks: headwidth=0)"""
    fig, ax = _d.piv.plot(
        background=None,
        streamlines=False,
        quiver_key=False,
        headwidth=0,
        headlength=0,
        headaxislength=0,
    )
    quivers = [c for c in ax.collections if type(c).__name__ == "Quiver"]
    assert quivers, "no quiver artist drawn"
    assert quivers[0].headwidth == 0
    fig.canvas.draw()  # headless arrows must actually render


def test_streamscal_handles_nan_and_flipped_axes():
    import numpy as np

    d = _d.copy(deep=True)
    chc = np.ones_like(d["chc"].values)
    chc[:3, :3] = 0
    d["chc"] = (d["chc"].dims, chc)
    d = d.isel(y=slice(None, None, -1))  # descending y
    fig, _ax = graphics.streamscal(d, scalar="u")
    assert fig is not None


def test_streamscal_panels_shared_clim_and_gap():
    _fig, axs = graphics.streamscal_panels(
        [_d, _d], scalar="speed", labels=["(a)", "(b)"]
    )
    assert len(axs) == 2
    assert axs[0]._pivpy_mappable.get_clim() == axs[1]._pivpy_mappable.get_clim()
    assert axs[0]._pivpy_mappable.get_clim()[0] == 0.0  # speed shared scale is zero-based
    assert axs[0]._pivpy_mappable.cmap.name == "inferno"
    p0, p1 = axs[0].get_position(), axs[1].get_position()
    assert p1.x0 > p0.x1  # white gap between panels
    assert abs(p1.x1 - 1.0) < 1e-9 and p0.x0 == 0.0  # packed edge to edge


def test_streamscal_does_not_mutate_input():
    d = _d.copy(deep=True)
    before = set(d.data_vars)
    graphics.streamscal(d)
    graphics.streamscal(d, scalar="divergence")
    assert set(d.data_vars) == before
