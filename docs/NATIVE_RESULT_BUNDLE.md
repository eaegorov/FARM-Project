# Native result interchange

FARM owns segmentation, lifting and ownership. Native clients consume its exact
result through `farm.studio-result.v1`; they do not carry a second FARM pipeline.

Export an existing catalog using the normal FARM environment:

```bash
farm quality export-studio-result --catalog <catalog.json> --output <new-directory>
```

The exporter verifies the source PLY hash, vertex count, catalog and exclusive
CSR bank before writing a new directory. It preserves catalog bytes, row order,
object IDs, confidence and physical timestamp support. Publication writes
`manifest.json` last. Existing directories are never replaced. Export runs no
models, changes no masks, creates no approval and does not start processing.

The manifest binds the source PLY and catalog by SHA256 and byte count. Five
one-dimensional NPY files carry `object_ids` (`<i4`), `indptr` and `indices`
(`<i8`), `confidence` (`<f4`) and `timestamp_support` (`<u2`). Each array has a
hash, byte count, dtype and element count. Empty catalog candidates and empty
bank slots retain the original catalog contract. Unassigned source rows remain
unknown. They are never inferred to be background.

Indices address the original source PLY. Reordered, filtered, materialized or
retrained scenes require their own bindings. Recorded reconstruction scale is
retained, with `scale_verified=false`; export establishes no physical calibration.
Source paths are hints, so clients can explicitly provide a relocated copy with
the same hash. The PLY is not copied into the bundle.

Processing provenance, when recorded in the catalog, is kept separately from
exporter implementation hashes and Git context. An old result never becomes a
result of new FARM code merely because it was exported again. Missing original
processing provenance is explicitly `not_recorded`.

Spirula's native consumer exposes `read_farm_result` and
`spirula farm inspect <manifest.json> [--source-ply <path>]`. This is a validated
data boundary, not a GUI object panel or a task launcher. It uses no Python
runtime. GUI selection and orchestration are separate integration work.
