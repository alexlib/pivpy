"""Generate PIVLab-format test fixtures for pivpy (one-off script).

Writes, into pivpy/data/pivlab/:
- test_pivlab.mat          single-frame GUI export, calibrated (m, m/s), 10x8
- test_pivlab_frames.mat   commandline-style 1xN cell arrays (px), 2 frames
- test_pivlab_session.mat  GUI session save (v7.3 HDF5, 'app' struct)
- test_pivlab_0001.txt     GUI ASCII export, calibrated (comma delimited)
- test_pivlab_0002.txt     GUI ASCII export, uncalibrated px (comma delimited)

Layouts mirror file_save() in PIVLab/code/PIVlab_GUI.m (Shrediquette/PIVlab).
"""

import pathlib

import h5py
import numpy as np
from scipy.io import savemat

d = pathlib.Path(__file__).resolve().parent / "pivpy" / "data" / "pivlab"
d.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261205)

# 1) single-frame GUI export, calibrated (m, m/s) -------------------------
J, I = 10, 8
step, ia = 4, 16
calxy, caluv = 0.5, 0.25
xc = (ia // 2 + step * np.arange(I)) * calxy
yc = (ia // 2 + step * np.arange(J)) * calxy
x2, y2 = np.meshgrid(xc, yc)
tv = np.ones((J, I))
tv[0, 0] = 0  # masked/invalid
tv[1, 2] = 2  # interpolated
u = rng.normal(1.0, 0.5, (J, I))
v = rng.normal(0.5, 0.5, (J, I))
u[tv == 0] = np.nan
v[tv == 0] = np.nan
vort = rng.normal(0.0, 0.2, (J, I))
savemat(
    d / "test_pivlab.mat",
    {
        "u": u,
        "v": v,
        "x": x2,
        "y": y2,
        "typevector": tv,
        "vort": vort,
        "calxy": calxy,
        "caluv": caluv,
        "info": "units are m respectively m/s",
    },
)

# 2) commandline-style save: u/v/x/y/typevector as 1xN cell arrays (px) ----
J2, I2 = 6, 5
xc2 = (ia // 2 + 4 * np.arange(I2)).astype(float)
yc2 = (ia // 2 + 4 * np.arange(J2)).astype(float)
x2b, y2b = np.meshgrid(xc2, yc2)
cells_u, cells_v, cells_t, cells_x, cells_y = [], [], [], [], []
for n in range(2):
    tvb = np.ones((J2, I2))
    if n == 1:
        tvb[3, 1] = 0
    ub = rng.normal(2.0 + n, 0.4, (J2, I2))
    vb = rng.normal(-1.0 + n, 0.4, (J2, I2))
    ub[tvb == 0] = np.nan
    vb[tvb == 0] = np.nan
    cells_u.append(ub)
    cells_v.append(vb)
    cells_t.append(tvb)
    cells_x.append(x2b.copy())
    cells_y.append(y2b.copy())
savemat(
    d / "test_pivlab_frames.mat",
    {
        "u": cells_u,
        "v": cells_v,
        "x": cells_x,
        "y": cells_y,
        "typevector": cells_t,
        "calxy": 1.0,
        "caluv": 1.0,
        "info": "units are px respectively px/frame",
    },
)

# 3) GUI session save (v7.3 HDF5, -struct app) -----------------------------
sess = d / "test_pivlab_session.mat"
if sess.exists():
    sess.unlink()
with h5py.File(sess, "w") as f:
    g = f.create_group("app")
    g.create_dataset("handles", data=np.arange(4))
    g.create_dataset("settings", data=np.array([16, 4]))


# 4/5) GUI ASCII exports, one file per frame --------------------------------
def write_ascii(frame: int, calibrated: bool) -> None:
    J3, I3 = 6, 5
    step3, ia3 = 4, 16
    calxy3, caluv3 = (0.01, 0.5) if calibrated else (1.0, 1.0)
    xc3 = (ia3 // 2 + step3 * np.arange(I3)) * calxy3
    yc3 = (ia3 // 2 + step3 * np.arange(J3)) * calxy3
    x3, y3 = np.meshgrid(xc3, yc3)
    u3 = rng.normal(1.5 + frame, 0.4, (J3, I3)) * caluv3
    v3 = rng.normal(0.8 + frame, 0.4, (J3, I3)) * caluv3
    w3 = rng.normal(0.0, 0.3, (J3, I3))  # vorticity (1/s or 1/frame)
    tv3 = np.ones((J3, I3))
    tv3[0, 0] = 0
    u3[tv3 == 0] = np.nan
    v3[tv3 == 0] = np.nan
    rows = np.column_stack(
        [
            x3.ravel(order="F"),
            y3.ravel(order="F"),
            u3.ravel(order="F"),
            v3.ravel(order="F"),
            w3.ravel(order="F"),
        ]
    )
    if calibrated:
        header3 = "x [m],y [m],u [m/s],v [m/s],vorticity [1/s]"
    else:
        header3 = "x [px],y [px],u [px/frame],v [px/frame],vorticity [1/frame]"
    lines = [
        "PIVlab by W.Th. & E.J.S., ASCII chart output - 2026-12-05 10:30:00",
        (
            f"FRAME: {frame}, filenames: karman_{frame}_01.bmp & "
            f"karman_{frame}_02.bmp, conversion factor xy (px -> m): {calxy3} , "
            f"conversion factor uv (px/frame -> m/s): {caluv3}"
        ),
        header3,
    ]
    out = d / f"test_pivlab_{frame:04d}.txt"
    with open(out, "w", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")
        f.writelines(",".join(f"{val:.10f}" for val in r) + "\r\n" for r in rows)


write_ascii(1, calibrated=True)
write_ascii(2, calibrated=False)

print("fixtures written to", d)
for p in sorted(d.iterdir()):
    print(f"  {p.name:30s} {p.stat().st_size:>8d} bytes")
