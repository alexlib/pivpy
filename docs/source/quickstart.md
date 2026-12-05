# PIVPy Quick Start

## 1. Install
```bash
uv venv
uv pip install -e '.[full]'   # full = lvpyio, readim, netcdf4, vortexfitting, h5py, etc.
# or minimal
uv pip install pivpy
```

## 2. Create / load a dataset
```python
import pivpy.pivpy  # registers Dataset.piv accessor
from pivpy import io

# In‑memory synthetic vortex (no real data needed for first figures)
ds = io.create_sample_Dataset(n_frames=1, rows=64, cols=64)   # canonical schema; or io.create_vortex_dataset(n=64)

# Or a raw file (one frame per row):
ds = io.read_piv("sample_file.vec")

# Raw camera frames (LaVision .im7/.vc7):
# buffer = lv.read_buffer("B0001.im7")
# dt = float(np.asarray(buffer.attributes["DevDataTrace5"]).flat[0]) * 1e-6
# u, v = filters.replace_outliers(...)
# ds = xr.Dataset(..., data_vars={"u": (("y","x"), u), ...})
```

## 2b. Read PIVlab results (same as any other source)
```python
# PIVlab (Shrediquette/PIVlab, old + PIVlab>=2.x) -> canonical pivpy schema.
ds = io.read_piv("PIVlab.mat")                 # auto-detect; or "PIVlab_0001.txt"
ds = io.load_pivlab("PIVlab.mat")              # explicit; or format="pivlab"
ds = io.PIVLabReader().read("PIVlab.mat", frame=0)   # keeps length-1 `t`

# Known feature PIVlab provides is IMPORTED verbatim + plotted:
#   typevector->chc (1=valid, 0=masked->chc=0, 2=interpolated/filtered->chc=1),
#   vort/vorticity, calxy+caluv/calu+calv, info/units, PIVlab>=2.x derived fields.
print([k for k in ds.data_vars])               # u,v,chc + imported PIVlab features
# Unknown feature (not provided) -> velocity loaded; CALCULATE + PLOT with pivpy:
ds.piv.vec2scal("gamma1")                       # any pivpy property; or ds.piv.plot(background="gamma1")
```
See `examples/notebooks/PIVlab_demo.py` (marimo) and `tests/test_pivlab_reader.py`.

## 3. Basic plot (zero‑effort)
```python
import matplotlib.pyplot as plt
fig, ax = ds.piv.plot()
plt.show()
```

## 4. Custom plot (one‑call)
```python
fig, ax = ds.piv.plot(
    background="vorticity",
    streamlines=True,
    quiver=True,
    color_by="mag",
    cmap="coolwarm",
    arrow_scale=None,
    arrow_alpha=0.75,
    title="Vorticity flow",
)
ax.axhline(-2.41, color="cyan", linestyle="--", label="camera A")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig("vortex_wake.png", dpi=300)
```

## 5. Panels (dense streamlines + shared colormap)
```python
from pivpy import graphics
fig, axs = graphics.streamscal_panels(
    [ds.isel(t=0), ds.isel(t=23)],
    labels=["(a)", "(b)"],
    figwidth=10,
)
```

## 6. Image overlay (raw camera frame)
```python
fig, ax = ds.piv.plot(
    background="image",
    image=frame_a,
    image_extent=None,   # uses ds x/y range
    image_cmap="gray",
    image_alpha=0.6,
    color_by="v",
    cmap="viridis",
    streamlines=False,
    quiver_key=False,
)
ax.set_title("Raw frame overlay")
```

## 7. Interactive tuning (marimo)
```python
import marimo as mo
from pivpy import graphics
fig, ax = ds.piv.plot(background="mag", cmap="viridis", skip=8)
cmap_dd = mo.ui.dropdown(options=["viridis","plasma"], value="viridis", label="cmap")
bg_dd   = mo.ui.dropdown(options=["mag","vorticity","none"], value="mag", label="background")
skip_sl = mo.ui.slider(1, 20, value=8, step=1, label="arrow skip")
mo.vstack([cmap_dd, bg_dd, skip_sl])
fig.gca()
```

## 8. Animations & movies
```python
# In‑memory animation (ffmpeg/Pillow)
ds.piv.to_movie("flow.mp4", fps=10, show="vector", nthArr=2, scalingFactor=10.0)

# Frame collection without external encoders
frames = ds.piv.to_movie(None, return_frames=True, show="vector")

# Stream many files to a movie (no RAM load)
graphics.imvectomovie("data/*.vc7", "movie.mp4", fps=10, show="vector", nthArr=3)
```

## 9. Out‑of‑core / Zarr streaming (chunked)
```bash
io.stream_directory_to_zarr("data/", "big.zarr", chunks={"t": 1})
ds_lazy = io.read_directory_lazy("big.zarr")
```

## 10. NetCDF export (requires netcdf4)
```python
ds_nc = io.read_piv("file.nc", format="netcdf")
from pivpy.interfacing import pivpyTOvf
vfField = pivpyTOvf(ds_nc, "output.nc")   # VortexFitting object
```

## 11. Quick marimo notebooks
See `docs/source/notebook.py`, `tutorial.py`, `explore.py` for starter cells.

---

*Use `marimo run <file>` or `pivpy.app.py` to launch an interactive real‑time dashboard.*
