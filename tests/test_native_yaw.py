"""Mathematical contracts for the diagnostic yaw estimator."""

import unittest
import numpy as np
from farm_runtime.native_object_geometry import propose_native_yaw


def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def box_surface():
    rows = []
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        for sign in [-1, 1]:
            x = np.zeros((31 * 31, 3))
            a, b = np.meshgrid(np.linspace(-1, 1, 31), np.linspace(-1, 1, 31))
            x[:, axis] = sign
            x[:, others[0]] = a.ravel()
            x[:, others[1]] = b.ravel()
            rows.append(x)
    return np.concatenate(rows) * [2.5, 0.5, 1.0]


class Contracts(unittest.TestCase):
    def setUp(self):
        self.p = box_surface() @ rotation(np.deg2rad(27.0)).T
        self.w = np.ones(len(self.p))

    def run_fit(self, p=None, w=None, r=None, up=None):
        return propose_native_yaw(
            self.p if p is None else p,
            self.w if w is None else w,
            np.eye(3) if r is None else r,
            [0, 0, 1] if up is None else up,
        )

    def test_supported_rectangular_orientation(self):
        q = self.run_fit()
        self.assertTrue(q["accepted"])
        self.assertAlmostEqual(q["rotation_angle_degrees"], 27.0, places=8)
        np.testing.assert_allclose(
            sorted(q["candidate"]["dimensions_m"]), [1, 2, 5], atol=0.03
        )

    def test_rigid_frame_invariance(self):
        q = self.run_fit()
        a = 0.4
        c, s = np.cos(a), np.sin(a)
        g = rotation(0.7) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        t = np.array([4.0, -2.0, 7.0])
        other = self.run_fit(p=self.p @ g.T + t, r=g, up=g[:, 2])
        self.assertEqual(q["accepted"], other["accepted"])
        np.testing.assert_allclose(
            other["candidate"]["rotation_world_from_box"],
            g @ np.array(q["candidate"]["rotation_world_from_box"]),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            other["candidate"]["center_m"],
            g @ np.array(q["candidate"]["center_m"]) + t,
            atol=1e-10,
        )

    def test_scale_invariance(self):
        q = self.run_fit()
        other = self.run_fit(p=self.p * 100)
        self.assertEqual(q["accepted"], other["accepted"])
        np.testing.assert_allclose(
            np.array(q["candidate"]["dimensions_m"]) * 100,
            other["candidate"]["dimensions_m"],
            rtol=1e-10,
        )

    def test_round_surface_does_not_get_arbitrary_new_yaw(self):
        a = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        p = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1)
        p = np.concatenate([p + [0, 0, z] for z in [-1.0, 1.0]])
        q = self.run_fit(p=p, w=np.ones(len(p)))
        self.assertFalse(q["accepted"])

    def test_tilt_is_not_silently_removed(self):
        a = 0.3
        c, s = np.cos(a), np.sin(a)
        r = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        q = self.run_fit(r=r)
        self.assertFalse(q["accepted"])
        self.assertEqual(q["reason"], "prior_not_gravity_aligned")

    def test_input_arrays_not_modified(self):
        p, w = self.p.copy(), self.w.copy()
        self.run_fit()
        np.testing.assert_array_equal(p, self.p)
        np.testing.assert_array_equal(w, self.w)

    def test_no_invented_thickness(self):
        x, z = np.meshgrid(np.linspace(-2, 2, 64), np.linspace(-1, 1, 32))
        p = (
            np.stack([x.ravel(), np.zeros(x.size), z.ravel()], 1)
            @ rotation(np.deg2rad(27)).T
        )
        q = self.run_fit(p=p, w=np.ones(len(p)))
        self.assertLess(min(q["candidate"]["dimensions_m"]), 1e-10)
        self.assertFalse(q["candidate"]["physical_hidden_extent_known"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
