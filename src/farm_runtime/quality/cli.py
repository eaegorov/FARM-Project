"""Lazy CLI routing: lightweight help does not initialize inference models."""

import argparse
import importlib
import sys

ACTIONS = {
    "export-studio-result": "studio_result",
    "strict-surface-recovery": "strict_surface_recovery",
    "viewer": "viewer",
    "scene-profile": "scene_profile",
    "scene-catalog": "scene_catalog",
    "scene-graph": "scene_graph",
    "query-scene": "query_scene",
    "final-geometry": "final_geometry",
    "clean-native-support": "support_cleanup",
    "audit-region-semantics": "region_semantics",
    "replay-region-semantics": "region_semantics_replay",
    "final-mask-audit": "final_mask_audit",
    "scene-vocabulary": "scene_vocabulary",
    "concept-discovery": "concept_discovery",
    "complementary-discovery": "complementary_discovery",
    "yoloe-discovery": "discovery",
    "discovery-coverage": "discovery_coverage",
    "proposal-geometry": "proposal_geometry",
    "scope-evidence": "scope_evidence",
    "boxer": "boxer",
    "surface-obb": "surface_obb",
    "surface-evidence": "surface_evidence",
    "surface-validation": "surface_validation",
    "surface-tracker": "surface_tracker",
    "surface-confirmation": "surface_confirmation",
    "confirmation-views": "confirmation_views",
    "confirmation-catalog": "confirmation_catalog",
    "scope-review": "scope_review",
    "scope-families": "scope_family_review",
    "crossview-scopes": "crossview_scope",
    "assemble-objects": "scope_assembly",
    "scope-completion": "scope_completion",
    "camera-completion": "camera_completion",
    "registered-frames": "registered_frames",
    "native-observations": "native_observations",
    "native-evidence": "native_evidence",
    "native-association": "native_association",
    "catalog-identities": "catalog_identity",
    "catalog-observations": "catalog_observations",
    "native-review": "native_review",
    "native-evaluation": "native_evaluation",
    "native-refinement": "native_refinement",
    "label-refinement": "label_refinement",
    "label-refinement-catalog": "label_refinement_catalog",
    "refinement-schedule": "refinement_schedule",
    "refinement": "refinement",
    "discovery": "discovery",
    "discovery-review": "discovery_review",
    "export-review": "export_review",
    "camera-refinement": "camera_refinement",
    "lift-ablation": "lift_ablation",
    "lift-review": "lift_review",
    "alignment-review": "alignment_review",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ACTIONS:
        module = importlib.import_module("farm_runtime.quality." + ACTIONS[argv[0]])
        return module.main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="farm quality",
        description="Measured FARM quality development; all commands use new output directories.",
    )
    parser.add_argument("action", choices=sorted(ACTIONS))
    parser.parse_args(argv)
    return 0
