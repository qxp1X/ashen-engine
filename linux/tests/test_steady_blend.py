"""Poses given every few milliseconds must not shake the body between them."""
import os
import unittest
from unittest import mock

import numpy as np

from test_moves import person

STEP = 1/120


class SteadyBlend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = person()
        s = cls.body
        cls.trunk = s.named[s.mover.trunk]
        cls.feet = [(s.named[leg.name], leg.ankle) for leg in s.mover.walkers]

    def places(self, poses, t, steady):
        """Where the hips and both ankles are, in millimetres."""
        with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": "1" if steady else ""}):
            R, T = self.body.standing(float(t), pose=poses)
        s = self.body
        def at(limb, joint):
            joints = s.limbs[limb].joints
            bone = s.start[limb]+min(joint, max(len(joints)-2, 0))
            return (R[bone] @ joints[joint]+T[bone])*1000
        return np.array([at(self.trunk, 0), *(at(i, ankle) for i, ankle in self.feet)])

    def dense(self, turn):
        return [{"at": i*STEP, "pose": {"head": [0, 0, turn*i]}} for i in range(9)]

    def test_close_poses_hold_the_body_still_between_them(self):
        poses = self.dense(.05)
        times = np.linspace(2*STEP, 5*STEP, 61)
        hips = np.array([self.places(poses, t, True)[0, 2] for t in times])
        self.assertLess(np.ptp(hips), .05)

    def test_without_the_option_nothing_changes(self):
        poses = self.dense(.05)
        hips = np.array([self.places(poses, t, False)[0, 2] for t in np.linspace(2*STEP, 5*STEP, 61)])
        self.assertGreater(np.ptp(hips), .5)

    def test_at_a_pose_both_ways_agree_to_the_last_bit(self):
        poses = self.dense(.05)
        for i in (0, 3, 8):
            np.testing.assert_array_equal(self.places(poses, i*STEP, True), self.places(poses, i*STEP, False))

    def test_the_feet_stay_where_they_were(self):
        poses = self.dense(.05)
        for t in np.linspace(2*STEP, 5*STEP, 13):
            np.testing.assert_allclose(self.places(poses, t, True)[1:], self.places(poses, t, False)[1:], atol=.5)

    def turning(self, gap, steady):
        """The head over one gap between poses that turn it steadily."""
        poses = [{"at": i*gap, "pose": {"head": [0, 0, 10*i]}} for i in range(5)]
        s = self.body; limb = s.named["head"]; out = []
        for u in np.linspace(0, 1, 9):
            with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": "1" if steady else ""}):
                R, T = s.standing(float((2+u)*gap), pose=poses)
            out.append(np.degrees(np.arctan2(R[s.start[limb], 1, 0], R[s.start[limb], 0, 0])))
        return np.array(out)

    def test_close_poses_are_passed_through_evenly(self):
        turned = self.turning(STEP, True)
        np.testing.assert_allclose(turned, np.linspace(turned[0], turned[-1], 9), atol=.1)
        self.assertAlmostEqual(turned[-1]-turned[0], 10, delta=.5)

    def test_poses_far_apart_still_ease(self):
        steady, today = self.turning(.5, True), self.turning(.5, False)
        np.testing.assert_array_equal(steady, today)
        self.assertGreater(np.abs(today-np.linspace(today[0], today[-1], 9)).max(), 1)

    def test_legs_still_reach_between_poses_far_apart(self):
        # One foot goes far out: halfway the body must come down for the legs as it does without the option.
        apart = [{"at": 0., "pose": {}}, {"at": 1., "pose": {"left_leg": [0, -35, 0], "right_leg": [0, 35, 0]}}]
        for t in (.25, .5, .75):
            steady, today = self.places(apart, t, True), self.places(apart, t, False)
            np.testing.assert_allclose(steady[1:], today[1:], atol=.5)
            self.assertLess(steady[0, 2]-today[0, 2], 4)


if __name__ == "__main__":
    unittest.main()
