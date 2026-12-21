# Direct moments of velocity increments

[Issue #35](https://github.com/alexlib/pivpy/issues/35)

## Current behavior

tflow documents velocity structure functions alongside spectra and correlations. PIVPy already provides spectra and correlations and has a PIVMat-style `vsf()` implementation that derives centered moments from histograms. That is useful for compatibility. Direct moments of valid velocity increments would avoid dependence on bin widths and preserve true zero increments. [tflow analysis overview](https://tmatsuzawa.github.io/tflow/build/html/index.html)

## Proposal

Add a native xarray-oriented structure-function method for the measurement plane. For each selected grid lag and separation direction, compute longitudinal and transverse increments separately, return signed and absolute moments as requested, and expose contributing pair counts and separation in physical units. Exclude pairs with an invalid or non-finite endpoint and retain valid equal-velocity pairs. Keep x and y directions separate for unequal grid spacing. Give nonuniform grids an explicit error until the API can represent their separations correctly.

Keep the existing histogram-based PIVMat behavior available. Accumulate sums and pair counts as reductions, and compare eager and Zarr-backed results before documenting performance. Use a constant field for exact zero moments and a linear shear for exact transverse increments. Include a masked pair case and an odd-order signed case. Use original synthetic fixtures and cite tflow as related work.
