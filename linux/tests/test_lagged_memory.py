"""Poses that change at every moment must not pile up, and bones stay the same to the last bit."""
import unittest

import numpy as np


def skeleton():
    """A trunk that carries an arm."""
    from studio.bones import Limb, Skeleton
    joints = np.array([[0, 0, 0], [0, 0, 1.], [.1, 0, 1.7], [.1, .1, 2]])
    limbs = [Limb("trunk", {}, joints, [.2, .2, .2, .1]), Limb("arm", {"on": "trunk"}, joints[1:]+[.4, 0, 0], [.1, .08, .05])]
    return Skeleton().string(limbs, 2.)


class Lagged(unittest.TestCase):
    def test_poses_that_change_every_moment_leave_little_behind(self):
        body = skeleton()

        def pose(t):
            return [{"at": t, "pose": {"arm": [30*t, -10, 5]}}]

        def lag(figure, t):
            return [np.asarray(part).tobytes() for part in figure.trailing(t, pose=pose(t), life=.6)]

        kept = [{"at": 0, "pose": {"arm": [1, 2, 3]}}]
        first = [np.asarray(part).tobytes() for part in body.trailing(1., pose=kept, life=.6)]
        for k in range(80):
            t = 1+k/100
            self.assertEqual(lag(body, t), lag(skeleton(), t))
            body.trailing(t, pose=kept, life=.6)
        self.assertLessEqual(len(body._seen), 64)
        self.assertGreaterEqual(len(body._seen[next(k for k in body._seen if '"at": 0' in k[0])]), 90)     # the pose that stays keeps its moments
        self.assertEqual([np.asarray(part).tobytes() for part in body.trailing(1., pose=kept, life=.6)], first)


if __name__ == "__main__":
    unittest.main()
