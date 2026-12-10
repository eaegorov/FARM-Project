# Immutable region-semantics replay

`farm quality replay-region-semantics` re-evaluates saved region-review answers
with the current routing rule. It performs no VLM inference, segmentation,
association or Gaussian lifting. It does not rewrite the previous run or source
PLY. This is a bounded continuation building block, not a semantic-quality
certificate or an automatic publication into Studio.

The request has exactly four keys:

```json
{
  "schema": "farm.region-semantics-replay-request.v1",
  "catalog": {"path": "/absolute/pre-region/catalog.json", "sha256": "..."},
  "native_bank": {"path": "/absolute/pre-region/object_masks.npz", "sha256": "..."},
  "saved_review": {"path": "/absolute/region/region_review.json", "sha256": "..."}
}
```

References require exact SHA256; optional `bytes` is checked. Relative references
resolve below the request directory and cannot contain `..`. The saved review
must bind that exact pre-region catalog and bank and retain the same prompt,
image-fraction protocol, complete object coverage and non-scene-specific flags.

```bash
python -m farm_runtime.cli quality replay-region-semantics \
  --request /absolute/replay-request.json \
  --output /absolute/new-continuation/region_semantics
```

Observation selection is recomputed using registered original native evidence.
Image IDs, physical timestamps, source images, masks, unioned family membership
and selected crops must match the saved review. Original raw model answers must
agree with their stored parsed values. Invalid model answers remain unresolved;
contrary/invalid observations are not discarded to obtain a routing decision.

The command writes a new `catalog.json`, `object_masks.npz`, `context_masks.npz`
and `region_review.json`. Existing scene-context records remain intact. Every
input membership and its confidence/timestamp attributes belongs exactly once
to either inventory or routed context; source rows are neither deleted nor
assigned to another object. NPZ array declarations are checked before loading.

The report retains `farm.region-semantics-audit.v1` and includes a
`farm.region-semantics-replay.v1` record with request/saved-review/code hashes,
finite evidence references, prior decisions and changed routing IDs.
`model_inference_performed=false` explicitly distinguishes replay from inference.

The new catalog can then pass through the existing `clean-native-support` and
`final-geometry` commands, each writing its own new output. Final-mask evidence
must be generated for the resulting bank SHA; saved pre-final renders must not
be relabelled as final. Studio publication separately validates the whole chain,
preserves prior results and prepares new viewer assets.

Focused regression coverage lives in `tests/test_region_semantics_replay.py`:
exact partition/attributes, old-input immutability, observation and raw-answer
bindings, protocol/coverage rejection, dependency changes, immutable outputs,
foreign inputs and oversized NPY headers.
