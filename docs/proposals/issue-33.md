# Calibrate pixel displacement as SI velocity

[Issue #33](https://github.com/alexlib/pivpy/issues/33)

## Current behavior

`ds.piv.set_scale()` mutates x, y, u, and v using one factor. Coordinates and velocity need different factors when vectors contain displacement measured over an image pair.

## Proposal

Add a non-mutating calibration method for rectilinear pixel grids. Give it explicit `pixels_per_mm` and `pair_dt_s` parameters, and allow axis-specific pixel scales when required. Coordinates in pixels scale by `1 / (1000 * pixels_per_mm)` to metres. Displacement in pixels per pair scales by the same factor divided by `pair_dt_s`, yielding m/s. An origin offset, if needed, should explicitly use metres. Keep the recorded frame axis independent of the image-pair separation.

Validate finite positive factors, pixel-coordinate units, and the displacement convention. Detect already calibrated velocity to prevent double conversion and preserve `chc`. If a stereo component needs its own calibration, require that factor explicitly. Document that derivatives and other quantities should be computed after calibration, so stale derived fields are never silently relabeled.

Verify on a tiny known-answer dataset. For example, at 50 px/mm and a 50 µs pair separation, a 5 px offset is 0.1 mm and a 1 px displacement per pair is 0.4 m/s. Cover unequal axis scales, rejected repeated calibration, and unchanged input coordinates and frame timestamps.
