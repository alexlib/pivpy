# Animate PIV vectors and scalars

[Issue #29](https://github.com/alexlib/pivpy/issues/29)

## Current behavior

`ds.piv.animate()` already animates velocity vectors and scalar backgrounds with Matplotlib. `ds.piv.to_movie()` already exports vector or scalar frames to GIF or video. The gallery documents the native animation workflow, and `tests/test_movie.py` covers rendered vector and scalar frames.

## Proposal

Add a short animation recipe from a seeded synthetic flow. Use a fixed color range so the same color represents the same value across frames. Show both vorticity with velocity arrows and a scalar-only field. Include the different roles of the frame axis `t`, playback FPS, and the measurement interval.

Offer xmovie as an optional recipe for users who need a custom multi-panel layout. Its plot callback can select a frame via `framedim="t"` and redraw a PIVPy field alongside a probe history. Use a synthetic example and verify a headless GIF plus a first/last-frame visual check. The native renderer should remain the default because it already supports the requested vector and scalar cases. [xmovie custom plotting guide](https://xmovie.readthedocs.io/en/latest/examples/quickstart.html#user-provided)
