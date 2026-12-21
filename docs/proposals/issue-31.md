# Standardize metadata on coordinates and variables

[Issue #31](https://github.com/alexlib/pivpy/issues/31)

## Current behavior

The canonical schema already assigns `units` to `x`, `y`, `t`, `u`, and `v`, and assigns domain-specific `standard_name` values to `u`, `v`, and `chc`. Plotting reads coordinate units directly. The schema leaves optional velocity components and descriptive `long_name` values to readers.

## Proposal

Document the existing convention and audit reader output before adding a schema migration. Set descriptive defaults where the meaning is known. For example, an optional out-of-plane velocity can carry its own unit and long name, while a stored displacement should retain the designation and unit of a displacement. Keep dataset-level provenance and timing since those describe the dataset.

If the audit finds older files with only aggregate units that PIVPy can interpret unambiguously, normalize them on read before filling defaults. Explicit variable units take precedence. Avoid inferring physical units from ambiguous metadata or dropping vendor attributes. Verify Zarr and NetCDF round trips and demonstrate correct axis labels with independently specified x/y units.
