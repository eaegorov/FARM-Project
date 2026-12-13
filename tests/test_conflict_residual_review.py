"""Competition remnant routing must neither infer part-of nor grow a cut."""
from types import SimpleNamespace

import numpy as np
import pytest

from farm_runtime.quality.scope_assembly import (
    conflict_residual_review, defer_conflict_residuals,
)
from tools.farm_shaper_bridge import gaussian_lift as lift


def inputs():
    config = {"build": dict(minimum_gaussian_timestamps=2, minimum_timestamp_margin=1,
        minimum_global_purity=.58, score_log_weight=.08)}
    evidence = {1: lift.ObjectEvidence(SimpleNamespace(object_id=1, category="object"),
        np.arange(100, dtype=np.int64), np.full(100, .01, np.float32), 2,
        np.ones(100, np.float32), np.zeros(100, np.float32), np.ones(100, np.float32),
        np.full(100, 2, np.uint16), np.zeros(100, np.uint16))}
    owner = np.full(120, -1, np.int32)
    owner[:10], owner[10:100] = 1, 2
    relation = dict(inner_group=1, outer_group=2, status="multiview_containment",
        relation="observed_mask_containment", evidence=[dict(timestamp="10"), dict(timestamp="20")])
    return config, evidence, owner, relation


def test_defer_preserves_exact_fragment_and_winner_without_transferring_ownership():
    c, e, owner, r = inputs()
    conf, support = np.full(120, .9, np.float32), np.full(120, 2, np.uint16)
    original = [a.copy() for a in (owner, conf, support)]
    new, confidence, timestamps, review, requests = defer_conflict_residuals(e, owner, conf, support, c, [r])
    np.testing.assert_array_equal(new[:10], -1)
    np.testing.assert_array_equal(new[10:], owner[10:])
    np.testing.assert_array_equal(review["indices"], np.arange(10))
    np.testing.assert_array_equal(review["confidence"], conf[:10])
    np.testing.assert_array_equal(review["timestamp_support"], support[:10])
    assert requests[0]["physical_relation"] == "unresolved"
    assert requests[0]["ownership_transferred"] is False
    for a, b in zip((owner, conf, support), original):
        np.testing.assert_array_equal(a, b)
    assert not confidence[:10].any() and not timestamps[:10].any()


@pytest.mark.parametrize("kind", ["20_percent", "80_percent", "unknown", "single_capture",
                                  "opposite", "wrong_direction", "grown_complete"])
def test_no_deferral_without_all_strict_contract_conditions(kind):
    c, e, owner, r = inputs()
    if kind == "20_percent":
        owner[:20] = 1
    elif kind == "80_percent":
        owner[:10] = 1
        owner[82:100] = 3  # 72/90 = exactly 80% of losses, not >80%.
    elif kind == "unknown":
        owner[20:100] = -1
    elif kind == "single_capture":
        r["evidence"] = [dict(timestamp="10"), dict(timestamp="10")]
    elif kind == "opposite":
        r["status"] = "conflicting_directions"
    elif kind == "wrong_direction":
        r["inner_group"], r["outer_group"] = 2, 1
    elif kind == "grown_complete":
        owner[100:120] = 1  # Connected growth is part of the retained object.
    assert conflict_residual_review(e, owner, c, [r]) == []


def test_missing_relation_and_no_claims_do_not_suppress_anything():
    c, e, owner, r = inputs()
    assert conflict_residual_review(e, owner, c, []) == []
    e[1].positive_timestamps[:] = 0
    assert conflict_residual_review(e, owner, c, [r]) == []
