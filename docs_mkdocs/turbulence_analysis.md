# Turbulence analysis with PIVPy

Explore an idealized shear layer in marimo. The notebook generates a
three-component ensemble for turbulence statistics and a time-resolved planar
sequence for spectra and temporal correlation. [uPrime](https://cmdrryder.github.io/uPrime/)
inspired several of PIVPy’s analysis features.

![Lumley diagram marking the isotropic, two-component isotropic, and one-component limits, with synthetic stress states](_static/turbulence_anisotropy.png)

The diagram shows where synthetic stress states sit relative to the three
limiting distributions of fluctuation energy among the velocity components.
Each point takes its coordinates from the determinant and half the squared norm
of the normalized, trace-free stress tensor.

## Run the notebook

From the root of your [PIVPy checkout](https://github.com/alexlib/pivpy), open the
[marimo notebook](https://github.com/alexlib/pivpy/blob/master/examples/notebooks/Turbulence_Analysis.py).

```bash
uv run python -m marimo edit examples/notebooks/Turbulence_Analysis.py
```

## What to look for

- **Three-component ensemble.** Switch between the six Reynolds stresses and TKE.
  The Lumley diagram includes all three velocity components. The partial TKE budget
  uses derivatives in the measurement plane. Step through snapshots to compare
  instantaneous vortex centers with their ensemble detection frequency.
- **Time-resolved planar sequence.** Compare the spatial FFT in rad/m with the
  temporal spectrum in Hz and look for the prescribed 250 Hz wave. Move the probe
  to compare the velocity trace and autocorrelation across the flow.
