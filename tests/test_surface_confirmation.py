"""Regression checks for ownership, evidence isolation, connectivity and boxes."""

import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from farm_runtime.quality.surface_confirmation import (
    connected_additions,
    eligible_additions,
    load_bank,
    unstable_expansion,
    verify_extension,
)


def inputs():
    original = dict(
        meters_per_scene_unit=1.0,
        object_id_namespace="frozen",
        source_ply=dict(sha256="ply"),
        source_geometry=dict(sha256="geometry"),
        frames=[dict(image_id=0, depth="original-depth")],
        objects=[
            dict(
                object_id=17,
                geometry={"rotation": "fixed"},
                masks=[dict(physical_timestamp_ns=10, mask="original-mask")],
            )
        ],
        split=dict(build_timestamps=["10"], heldout_timestamps=[]),
    )
    extended = copy.deepcopy(original)
    extended["frames"].append(dict(image_id=1, depth="new-depth"))
    extended["objects"][0]["masks"].append(
        dict(physical_timestamp_ns=20, mask="new-mask")
    )
    extended["split"]["build_timestamps"].append("20")
    return original, extended


class ConfirmationTest(unittest.TestCase):
    def test_another_owner_and_unsupported_candidate_cannot_be_claimed(self):
        keep = eligible_additions(
            np.array([10, 11, 12, 13, 14]),
            np.array([4, 3, 1, 2, 2]),
            np.array([10, 11, 12, 13]),
            np.array([10, 11]),
        )
        np.testing.assert_array_equal(keep, [False, False, False, True, False])

    def test_extended_pool_keeps_ownership_and_independent_support_gates(self):
        ids = np.array([10, 11, 12, 13, 14])
        support = np.array([4, 3, 1, 2, 2])
        weak = np.array([10, 11, 12, 13])
        owned = np.array([10, 11])
        np.testing.assert_array_equal(
            eligible_additions(ids, support, weak, owned, candidate_pool="extended-native"),
            [False, False, False, True, True],
        )
        with self.assertRaises(ValueError):
            eligible_additions(ids, support, weak, owned, candidate_pool="unknown")

    def test_disconnected_original_parts_survive_but_new_island_is_deferred(self):
        xyz = np.array(
            [[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [4, 0, 0], [8, 0, 0], [8.01, 0, 0]]
        )
        keep = connected_additions(
            xyz, np.full(6, 0.05), [True, True, False, True, False, False], 2
        )
        np.testing.assert_array_equal(keep, [True, True, True, True, False, False])

    def test_coarse_radius_cannot_bridge_distant_new_fragment(self):
        xyz = np.array([[0, 0, 0], [0.01, 0, 0], [1, 0, 0]])
        keep = connected_additions(
            xyz, np.array([0.02, 0.02, 2.0]), [True, True, False], 2
        )
        np.testing.assert_array_equal(keep, [True, True, False])

    def test_certified_native_layer_survives_without_anchoring_source_island(self):
        xyz = np.array([[0, 0, 0], [0.01, 0, 0], [4, 0, 0], [4.01, 0, 0]])
        keep = connected_additions(
            xyz, np.full(4, 0.05), [True, True, False, False], 2,
            certified=[False, False, True, False],
        )
        np.testing.assert_array_equal(keep, [True, True, True, False])

    def test_extension_preserves_sources_and_identity(self):
        a, b = inputs()
        verify_extension(a, b)
        for mutate in [
            lambda x: x["frames"][0].update(depth="changed"),
            lambda x: x["objects"][0]["masks"][0].update(mask="changed"),
            lambda x: x["objects"][0].update(object_id=18),
            lambda x: x.update(meters_per_scene_unit=2),
            lambda x: x["source_ply"].update(sha256="other"),
        ]:
            _, b = inputs()
            mutate(b)
            with self.assertRaises(ValueError):
                verify_extension(a, b)

    def test_same_time_and_control_evidence_are_rejected(self):
        a, b = inputs()
        b["objects"][0]["masks"][-1]["physical_timestamp_ns"] = 10
        with self.assertRaises(ValueError):
            verify_extension(a, b)
        for control in [10, "10", 20, "20"]:
            a, b = inputs()
            b["split"]["heldout_timestamps"] = [control]
            with self.assertRaises(ValueError):
                verify_extension(a, b)
        a, b = inputs()
        b["split"]["build_timestamps"] = ["10"]
        with self.assertRaises(ValueError):
            verify_extension(a, b)

    def test_budget_limits_physical_times(self):
        a, b = inputs()
        for t in (30, 40):
            b["objects"][0]["masks"].append(dict(physical_timestamp_ns=t, mask="new"))
            b["split"]["build_timestamps"].append(str(t))
        with self.assertRaises(ValueError):
            verify_extension(a, b)

    def test_tail_unstable_growth_is_deferred_but_stable_large_growth_is_allowed(self):
        before = dict(dimensions_m=[1, 2, 3], extent_stability=dict(sensitive_axes=[1]))
        after = dict(
            dimensions_m=[2, 4, 6], extent_stability=dict(sensitive_axes=[0, 1])
        )
        self.assertEqual(unstable_expansion(before, after), [0])
        after["extent_stability"]["sensitive_axes"] = [1]
        self.assertEqual(unstable_expansion(before, after), [])
        after["extent_stability"]["sensitive_axes"] = [0, 1]
        after["dimensions_m"][0] = 0.9
        self.assertEqual(unstable_expansion(before, after), [])

    def test_bank_cannot_hide_duplicate_ownership_or_bad_row_pointer(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bank.npz"
            for indices, ptr in [
                ([1, 2, 2, 3], [0, 2, 4]),
                ([1, 2, 3, 4], [0, 3, 2]),
                ([2, 1, 3, 4], [0, 2, 4]),
            ]:
                np.savez(
                    p,
                    object_ids=np.array([4, 8]),
                    indptr=np.array(ptr),
                    indices=np.array(indices),
                    confidence=np.ones(4),
                    timestamp_support=np.ones(4),
                )
                with self.assertRaises(ValueError):
                    load_bank(p)


if __name__ == "__main__":
    unittest.main()
