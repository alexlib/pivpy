# Read each OpenPIV table once

[Issue #30](https://github.com/alexlib/pivpy/issues/30)

## First improvement

`OpenPIVReader.read()` used to call `read_metadata()` to infer grid dimensions, then call NumPy again to load the same numeric table. It now parses once and derives grid metadata from the same array. Standalone `read_metadata()` remains available. A directory-read regression test counts one numeric parse per file and checks frame order and validity-mask behavior.

On 100 synthetic five-column files of 128 × 96 vectors, reading the full directory produced identical xarray datasets before and after the change. In five warm-cache runs per version on the same machine, median time went from 0.352 s to 0.215 s, about 39% less elapsed time. This measures a local workload and does not predict throughput on network storage.

## Follow-up proposal

Use the single-pass serial path as the baseline. If realistic datasets are still I/O-bound, benchmark a bounded opt-in worker pool on SSD and network storage. Keep serial loading as the default. Workers should return frames in sorted input order with path-specific errors, and concatenation or Zarr writes should happen in one place. Benchmark wall time and peak memory before choosing a thread or process pool. For large runs where memory is the bottleneck, compare the existing `convert_directory_to_zarr()` workflow first.

Keep `loadtxt` for regular numeric tables. Evaluate `genfromtxt` only for a specified format with missing fields, since its role is missing-data handling. [NumPy I/O guide](https://numpy.org/doc/stable/user/how-to-io.html)
