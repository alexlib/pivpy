"""Reproduce a journal-style 2x3 PIV figure (dense vectors | speed | vorticity).

Layout, mirroring the reference figure this example was checked against:

=====  ============================  =============================  =====================
row    col 1: raw vectors            col 2: speed                   col 3: vorticity
=====  ============================  =============================  =====================
PBS    (a) dense blue streaks        (c) inferno + white lines      (e) RdBu + black lines
PBS+CMC (b)                         (d)                            (f)
=====  ============================  =============================  =====================

Both rows share one colour scale per column (horizontal colourbars below the
bottom row, ``extend=`` arrow ends as in the reference), panel labels (a)-(f),
rotated row labels, and a 1000 um scale bar at the right of each row.

The two fields here are synthetic turbulent stand-ins
(:func:`pivpy.synthetic.multivortex`, coordinates rescaled to a 1000 x 1000 um
field of view). For real data, load the two frames with ``pivpy.io.read_piv``
(or ``loadvec``/``load_vc7`` ...) and pass them as ``fields`` below; everything
else -- clim sharing, colourbars, labels -- is unchanged.

    python examples/publication_panel_figure.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pivpy.pivpy  # noqa: F401  (registers the .piv accessor)
from pivpy import graphics, synthetic

FOV_UM = 1000.0  # square field of view, as in the reference scale bars


def _field(seed):
    """Synthetic turbulent frame on a 1000 x 1000 um grid (u, v in um/frame)."""
    ds = synthetic.multivortex(n_frames=1, n=128, n_vortices=14, two_d=True, seed=seed)
    n = ds.sizes["x"]
    coord = np.linspace(0.0, FOV_UM, n)
    return ds.assign_coords(
        x=("x", coord, {"units": "um"}), y=("y", coord, {"units": "um"})
    )


def _shared_clims(fields):
    """One speed range (0, p99) and one symmetric vorticity range for both rows."""
    speeds, vorts = [], []
    for ds in fields:
        u = np.asarray(ds["u"].values, dtype=float)
        v = np.asarray(ds["v"].values, dtype=float)
        speeds.append(np.hypot(u, v).ravel())
        w = np.asarray(
            ds.copy().piv.vorticity(name="__w_shared")["__w_shared"].values,
            dtype=float,
        )
        vorts.append(w.ravel())
    sp = np.concatenate(speeds)
    sp = sp[np.isfinite(sp)]
    wo = np.concatenate(vorts)
    wo = wo[np.isfinite(wo)]
    speed_clim = (0.0, float(np.percentile(sp, 99)))
    wmax = float(np.percentile(np.abs(wo), 99))
    return speed_clim, (-wmax, wmax)


def make_figure(fields, row_labels=("PBS", "PBS + 100 ppm CMC")):
    fields = list(fields)
    speed_clim, vort_clim = _shared_clims(fields)
    print(f"shared speed clim {speed_clim}, vorticity clim {vort_clim}")

    fig = plt.figure(figsize=(12.0, 8.6), facecolor="white")
    gs = fig.add_gridspec(
        2, 3, left=0.075, right=0.925, top=0.965, bottom=0.175,
        wspace=0.03, hspace=0.03,
    )
    panel_labels = [["(a)", "(c)", "(e)"], ["(b)", "(d)", "(f)"]]
    # label colour per column: white on the dark inferno panels, black elsewhere
    label_colors = ["black", "white", "black"]

    bottom_meshes = []  # (speed, vorticity) mappables of the bottom row
    for r, ds in enumerate(fields):
        for c in range(3):
            ax = fig.add_subplot(gs[r, c])

            if c == 0:
                # (a)/(b) every vector, headless blue streaks, no background
                med = float(
                    np.nanmedian(np.hypot(ds["u"].values, ds["v"].values))
                )
                dx = float(np.median(np.diff(np.asarray(ds["x"].values, dtype=float))))
                ds.piv.plot(
                    background=None,
                    streamlines=False,
                    quiver=True,
                    skip=1,  # every vector
                    # scale_units="xy": median streak ~1 grid spacing long
                    arrow_scale=med / dx if dx > 0 else None,
                    arrow_color="#1577e0",
                    arrow_alpha=0.9,
                    arrow_width=0.0028,
                    quiver_key=False,
                    colorbar=False,
                    headwidth=0,  # forwarded to ax.quiver: streaks, no heads
                    headlength=0,
                    headaxislength=0,
                    ax=ax,
                )
                ax.set_axis_off()
            elif c == 1:
                # (c)/(d) speed on inferno under white streamlines
                graphics.streamscal(
                    ds, ax=ax, scalar="speed", cmap="inferno", clim=speed_clim,
                    streamline_color="white", density=1.7, linewidth=0.7,
                    arrowsize=0.85, arrowstyle="-|>", smooth=1.5,
                )
            else:
                # (e)/(f) vorticity: RdBu puts negative in red, positive in blue
                # (the reference colourbar convention; RdBu_r is the reverse)
                graphics.streamscal(
                    ds, ax=ax, scalar="vorticity", cmap="RdBu", clim=vort_clim,
                    streamline_color="k", density=1.7, linewidth=0.6,
                    arrowsize=0.85, arrowstyle="-|>", smooth=1.5,
                )

            ax.text(
                0.03, 0.97, panel_labels[r][c], transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="top", ha="left",
                color=label_colors[c],
            )
            if r == len(fields) - 1 and c in (1, 2):
                bottom_meshes.append((ax._pivpy_mappable, ax))

        # rotated row label, centred on the row
        pos = ax.get_position()
        fig.text(
            0.02, pos.y0 + pos.height / 2, row_labels[r],
            rotation=90, fontsize=15, va="center", ha="center",
        )
        # 1000 um scale bar: double-headed arrow spanning the row height
        ax.annotate(
            "", xy=(1.045, 0.0), xytext=(1.045, 1.0), xycoords=ax.transAxes,
            arrowprops={"arrowstyle": "<->", "color": "black", "linewidth": 1.0},
        )
        ax.text(
            1.075, 0.5, "1000 µm", transform=ax.transAxes,
            rotation=90, fontsize=13, va="center", ha="center",
        )

    # Horizontal shared colourbars under columns 2 and 3, spanning the panel
    # width, with the quantity label beside the bar (as in the reference:
    # "u [µm]" left of the speed bar, "ωz [1/s]" right of the vorticity bar).
    # fig.colorbar can only attach to one axes, so drive it from the bottom
    # panel's mappable (streamscal stores it as ax._pivpy_mappable).
    cb_specs = [
        (bottom_meshes[0], "max", r"$u$ [µm]", "left"),
        (bottom_meshes[1], "both", r"$\omega_z$ [1/s]", "right"),
    ]
    for (mesh, ax_ref), extend, label, side in cb_specs:
        pos = ax_ref.get_position()
        cax = fig.add_axes([pos.x0, 0.055, pos.width, 0.022])
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend=extend)
        cb.ax.tick_params(labelsize=12)
        cb.outline.set_linewidth(0.4)
        if side == "left":
            fig.text(pos.x0 - 0.008, 0.066, label, fontsize=14,
                     ha="right", va="center")
        else:
            fig.text(pos.x1 + 0.008, 0.066, label, fontsize=14,
                     ha="left", va="center")

    return fig


if __name__ == "__main__":
    fields = [_field(seed=1), _field(seed=7)]  # stand-ins for PBS / PBS+CMC
    fig = make_figure(fields)
    fig.savefig("publication_panel_figure.png", dpi=200)
    print("saved publication_panel_figure.png")
