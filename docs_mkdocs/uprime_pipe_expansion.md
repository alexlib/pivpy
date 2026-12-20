# Explore the uPrime pipe-expansion dataset with PIVPy

Use [uPrime](https://cmdrryder.github.io/uPrime/) and PIVPy to explore the same
pipe-expansion PIV measurements. The sample from Jibu Tom Jose and Omri Ram
includes 100 stereo snapshots for ensemble statistics and 200 planar snapshots
recorded at 8 kHz. [Dataset on Zenodo](https://doi.org/10.5281/zenodo.19539711)

![Lumley diagram marking the isotropic, two-component isotropic, and one-component limits, with example synthetic stress states](_static/uprime_anisotropy.png)

The diagram uses synthetic three-component stress states to illustrate how to
read the notebook’s anisotropy plot. Each point takes its coordinates from the
determinant and half the squared norm of the normalized, trace-free stress tensor.
The three limits show how fluctuation energy can be distributed across components.

## Run the notebook

1. Download **Sample Datasets.zip** from the [Zenodo record](https://doi.org/10.5281/zenodo.19539711).
2. From the root of your [PIVPy checkout](https://github.com/alexlib/pivpy), open the
   [marimo notebook](https://github.com/alexlib/pivpy/blob/master/examples/notebooks/UPrime_Pipe_Expansion.py).

   ```bash
   uv run python -m marimo edit examples/notebooks/UPrime_Pipe_Expansion.py
   ```

3. Enter the ZIP path and select **Load archive**. You can also place the ZIP at
   `examples/notebooks/_generated/uprime/Sample Datasets.zip` for automatic loading.
   The notebook reads the Tecplot files directly from the archive.

## What to look for

- **Stereo PIV.** Switch between the six Reynolds stresses and TKE. The Lumley
  diagram uses all three velocity components, while the partial TKE budget uses
  the derivatives available in the measurement plane. Step through snapshots to
  compare instantaneous vortex centers with their ensemble frequency.
- **High-speed planar PIV.** Compare the spatial FFT in rad/m with the temporal
  probe spectrum in Hz. Move the probe to see how the velocity trace and
  autocorrelation change across the flow.

For POD, time-resolved POD, and DMD on these sequences, see the
[uPrime user manual](https://cmdrryder.github.io/uPrime/).
