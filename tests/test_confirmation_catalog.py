"""Catalog export must preserve accepted assemblies and all original evidence."""

import unittest
import numpy as np
from farm_runtime.quality.confirmation_catalog import bind_families
from farm_runtime.quality.scope_assembly import coalesce_owned_memberships


def bank(extra=False):
    indices = [10, 11, 20, 21, 30, 31] if not extra else [10, 11, 20, 21, 22, 30, 31]
    ptr = [0, 2, 4, 6] if not extra else [0, 2, 5, 7]
    return dict(
        object_ids=np.array([2, 5, 6]),
        indptr=np.array(ptr),
        indices=np.array(indices),
        confidence=np.full(len(indices), 0.8, dtype=np.float32),
        timestamp_support=np.full(len(indices), 2, np.uint16),
    )


class ConfirmationCatalogTest(unittest.TestCase):
    def test_additions_to_absorbed_member_stay_in_accepted_whole_object(self):
        original, new = bank(), bank(True)
        catalog = dict(
            objects=[
                dict(object_id=2, object_family=dict(member_ids=[2, 5])),
                dict(object_id=6),
            ]
        )
        old = coalesce_owned_memberships(original, {2: [2, 5]})
        result = bind_families(catalog, original, new, old)
        np.testing.assert_array_equal(result["object_ids"], [2, 6])
        np.testing.assert_array_equal(
            result["indices"][: result["indptr"][1]], [10, 11, 20, 21, 22]
        )
        np.testing.assert_array_equal(
            result["indices"][result["indptr"][1] :], [30, 31]
        )

    def test_silent_membership_or_confidence_change_rejects_catalog(self):
        original = bank()
        catalog = dict(objects=[dict(object_id=g) for g in [2, 5, 6]])
        for field in ["indices", "confidence", "timestamp_support"]:
            altered = {k: v.copy() for k, v in original.items()}
            altered[field][0] += 1
            with self.assertRaises(ValueError):
                bind_families(catalog, original, bank(True), altered)

    def test_unrecorded_merge_cannot_be_inferred_from_geometry_or_labels(self):
        original = bank()
        merged = coalesce_owned_memberships(original, {2: [2, 5]})
        catalog = dict(objects=[dict(object_id=2, label="cabinet"), dict(object_id=6)])
        with self.assertRaises(ValueError):
            bind_families(catalog, original, bank(True), merged)


if __name__ == "__main__":
    unittest.main()
