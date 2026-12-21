# Parse Insight VEC header sections separately

[Issue #34](https://github.com/alexlib/pivpy/issues/34)

## Current behavior

`io.parse_header()` extracts every quoted substring in an Insight header as a variable candidate. This includes the file title and values under `DATASETAUXDATA`. Since `InsightVECReader.read_metadata()` uses positional entries from that result, unrelated header values can shift the units assigned to coordinates and velocities.

## Proposal

Parse `TITLE`, `VARIABLES`, `DATASETAUXDATA`, and `ZONE` as separate sections. Parse the quoted list only inside `VARIABLES` and retain unknown auxiliary keys as vendor metadata. Use a bounded header reader if supporting multiline headers, and make sure the numeric reader skips the same number of lines. Keep the existing `parse_header()` tuple shape and the established timing value until any unit migration is planned separately. Preserve the native value of `MicrosecondsPerDeltaT` in metadata so a future calibration can convert it explicitly.

Use a synthetic equivalent of the issue header with a Windows-style title, unit-bearing columns, quoted values containing spaces, and a known grid and frame number. Verify both public metadata and the loaded xarray data. Add cases for absent optional keys and malformed required sections.
