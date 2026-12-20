# Stress and TKE variants

Standard deviations of Reynolds stresses/TKE and line profiles.

```python
from pivpy import io

ds = io.create_sample_Dataset(n_frames=4, rows=12, cols=12)
std = ds.piv.reynolds_stress_std()
lp = ds.piv.stress_line_profile(0, 0, 1, 1, component="uu")
```

```python
from pivpy.graphics import stress_std_disp

fig, axes = stress_std_disp(std)
```

![Stress and TKE variants](stress_tke_variants.png)

## Velocity structure functions

Use the direct moments of velocity increments to see how fluctuations vary
with separation along one grid axis.

```python
moments = ds.piv.structure_function("x", order=2, lags=[1, 2, 4])
moments["longitudinal"].plot(x="separation")
```

The result gives longitudinal and transverse moments, the separation in
coordinate units, and the count of contributing pairs. It omits invalid or
non-finite endpoints and includes valid zero increments. Use `absolute=False`
for signed moments. For a separation along y, the positive transverse
direction is −x. The selected coordinate must be uniformly spaced.
