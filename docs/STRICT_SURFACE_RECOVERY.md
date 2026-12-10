# Strict surface recovery

`strict-surface-recovery` is an explicit, experimental post-catalog operation. It proposes additional source Gaussian rows from sealed native contributor evidence and writes a new development result. It does not run automatically in profile `34`, replace the parent result, or approve any object for downstream editing.

Use it when an existing mask misses visible surface support despite consistent, strong evidence from several original views. It cannot recover an unseen surface, correct a wrong object label, resolve an incorrect input-mask scope, or remove an existing tail. The original depth gate remains unchanged; additions have a separately recorded admission route, `raw_multiview_contribution`.

## Inputs and execution

```bash
farm quality strict-surface-recovery \
  --catalog /absolute/path/to/parent/catalog.json \
  --evidence /absolute/path/to/sealed-evidence.json \
  --output /absolute/path/to/new/recovery-result
```

The output directory must not already exist. The command runs on CPU and needs the original PLY, the parent catalog and bank, the exact native input/configuration, and the files bound by the sealed evidence index. It validates their hashes and source namespace before exporting.

The evidence index uses schema `farm.native-contributor-evidence.v1`. Its current producer is the separately reviewed research capture used during the October 2026 mask-quality investigation. **This command does not provide a general fresh-scene capture step.** A new scene requires a compatible completed capture and seal before this command can run; do not generate a seal by treating modified input hashes as the previous capture's provenance.

The capture must cover every original native hypothesis, including unpublished hypotheses and all members of physical object families. It includes original positive/negative/visible VJP contributions, original 2D-mask inclusion of each projected Gaussian mean, physical timestamps and camera centers, exact source-row geometry, and a quarantine containing all original strong/ambiguous claims and old owners. Missing required evidence fails closed.

## Admission rules

The version 5 selector requires a complete positive proof from one raw hypothesis: at least two distinct physical timestamps, the existing baseline/angle requirements, a projected mean inside the original mask in each qualifying view, per-view P/(P+N) and P/visible of at least 0.95, and global purity of at least 0.98. It retains the configured minimum weights, opacity threshold, actual source-radius limit and native strong-background threshold.

The negative veto applies across **all captured raw members of the same verified physical family**, before cross-family conflicts, spatial anchoring and budgets. A complete positive proof in one member cannot override strong observed background in another member. This is conservative: complementary or inconsistent source masks can prevent a useful addition. The veto only abstains from new additions; it never deletes an existing membership.

Before the negative veto or any family competition, a proposed row must exist in the original candidate domain of **every observed raw member** of its verified physical family. A missing row has unknown sibling evidence, so recovery abstains. This closes the demonstrated missing-domain loophole without an object-specific exception. It is conservative: disjoint candidate domains for complementary parts can prevent otherwise useful additions. Existing masks remain untouched.

The current research capture still records each raw hypothesis's original candidate domain. A future capture can evaluate the union of family candidate rows against all available family views to reduce these coverage-related abstentions. Complete domain coverage alone does not prove perfect segmentation or eliminate errors in the original 2D masks.

Family mapping uses the SHA-bound geometry namespace and explicit `source_group`/`object_family` lineage. It does not infer identity from labels. A source row keeps one best complete proof; weak single-view observations from different hypotheses are never pooled. Eligible claims from different physical families conflict even if one hypothesis is unpublished or would later exceed its growth budget.

Each addition must connect directly to at least two existing canonical-mask neighbors. Growth is bounded by the existing growth ratio and absolute maximum object fraction. Existing owners, rejected strong claims, and previously removed cleanup rows remain protected. Old membership IDs, confidence values and timestamp support are preserved exactly.

## Outputs and review

The new directory contains:

- `object_masks.npz`: complete bank with preserved old attributes and proposed additions;
- `added_masks.npz`: only the new source rows and their evidence attributes;
- `catalog.json`: preserved identities, labels and scope, with observed boxes refitted only for changed masks;
- `recovery_audit.json`: admission counters, original proof hypotheses, family vetoes and conflicts;
- `manifest.json`: schema `farm.strict-contributor-recovery.v1`, parent/input/result hashes and producer provenance.

The exporter checks the PLY and coordinate-scale binding. Changed boxes reuse the previous orientation and robust fitting parameters; this does not establish a physical measurement or complete object extent. Previous `final_geometry` metadata becomes `prior_final_geometry`. Native capture provenance and the current CPU modules/dependencies/runtime are recorded separately.

`quality_accepted`, `release_eligible` and `closed_test_opened` remain false. High contributor purity is an evidence filter, not semantic ground truth. Review the proposed result against the unchanged parent and original views before any Studio import or downstream approval. Inspect object boundaries and other family views: finite Gaussian support can cross a 2D boundary even when its mean has a strong positive proof. The operation is an opt-in development tool, not a universal quality guarantee.

## Validation contract

Meaningful tests cover contradictory sibling observations, unrelated-family background, incomplete or malformed lineage, protected ambiguous claims, pre-budget conflicts, unpublished competitors, absolute growth caps, empty/no-add cases, file tampering, old-attribute preservation and actual PLY/box export. The October 2026 investigation also compared three different non-Factory datasets in the pinned FARM CPU runtime and host runtime; all bank arrays were bit-identical.

The baseline FARM profile and frozen viewer UI are separate contracts. This quality command does not change either one.
