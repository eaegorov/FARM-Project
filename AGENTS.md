# Project instructions

## Approved viewer — explicit user instruction required

The user froze the current viewer and right sidebar on 2026-09-15.
Approved version: **ui-51b2f65_v1**; exact files, runtime and reference images:
[docs/VIEWER_BASELINE.json](docs/VIEWER_BASELINE.json).

Do not change layout, styling, language, visible text conventions, controls, defaults, interactions, rendering behavior or viewer dependency versions without a direct user request authorizing that change. A general request to improve FARM, segmentation, performance or cleanup is not authorization to redesign or change the viewer. Do not update baseline hashes to bypass this rule.

Updating scene catalogs, masks, labels and boxes is allowed independently; this must not change UI behavior. Preserve the approved UI during pipeline work. Run the baseline test before publishing/restarting a viewer with changed repository code.

## Results and cleanup

Keep chronological reports and meaningful evaluation evidence. Historical reports are append-only or dated; do not silently replace previous results. Current operational index is `output/farm_pipeline/research/current/CURRENT_RUNS.json` under the 3dgs_work workspace. Processing changes must be general, never based on evaluation object IDs. Before deleting an artifact, check active catalogs, source provenance, evaluation inputs and viewer dependencies. Never edit hard-linked immutable artifacts in place.

## Canonical maintained plan

The user explicitly placed the maintained plan at `output/farm_pipeline/research/current/plan_10_09_2026.md` under the 3dgs_work workspace. Keep it there. Update it together with current statuses, accepted/rejected results, limitations and next steps; preserve prior decisions. Cleanup is not authorization to relocate it or create a duplicate plan in the farm_pipeline root. If paths change elsewhere, repair their links instead.
