"""Poses that change at every moment must not pile up, and bones stay the same to the last bit.

Modified 2026-12-31 by qxp1X, unofficial Linux work: walks stay apart by heading, life and placed arms.
"""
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
        self.assertGreaterEqual(len(body._seen[next(k for k in body._seen if '"at": 0' in k[0])][1]), 90)     # the pose that stays keeps its moments
        self.assertEqual([np.asarray(part).tobytes() for part in body.trailing(1., pose=kept, life=.6)], first)

    def test_a_turning_head_looks_back_on_the_same_walk(self):
        from test_moves import person
        body, plain = person(), person()
        plain.mover.again = plain.mover.moved                      # as if nothing were recalled
        asked, at = [], body.mover.moved
        body.mover.moved = lambda *a: asked.append(a) or at(*a)
        heading = lambda s: 30+20*s
        do = [{"move": "walk"}]

        def lag(figure, k):
            return [np.asarray(part).tobytes() for part in figure.trailing(1+k/192, do, {"head": [0, 0, k]}, 1., heading)]

        for k in range(48):
            self.assertEqual(lag(body, k), lag(plain, k))
        self.assertLess(len(asked), 90+48+20)                   # one walk, and the moment of each pose

    def test_bodies_that_go_elsewhere_or_live_more_do_not_share_a_walk(self):
        """One body in turn with two headings, two amounts of life and an arm that is put somewhere, against one that keeps nothing."""
        from test_moves import person
        body, plain = person(), person()
        standing = plain.standing
        plain.standing = lambda t, do=(), pose=None, life=0., heading=None, again=False, **more: standing(t, do, pose, life, heading, **more)
        do, arm = [{"move": "walk"}], body.mover.arms[0]
        ways = [lambda s: 0., lambda s: 60*s]
        placed = {arm: {"at": [.3, -.4, 1.2]}}
        cases = [(way, life, pose) for way in ways for life in (0., 1.) for pose in ({"head": [0, 0, 10]}, placed)]

        def lag(figure, t, way, life, pose):
            return [np.asarray(part).tobytes() for part in figure.trailing(t, do, pose, life, way)]

        for t in (1., 1.03):
            got = [lag(body, t, *case) for case in cases]
            self.assertEqual(got, [lag(plain, t, *case) for case in cases])
            self.assertEqual(len({b"".join(parts) for parts in got}), len(cases))      # each is another motion

    def test_a_dozen_who_set_off_at_different_times_keep_their_walks(self):
        from test_moves import person
        body, asked = person(), []
        at = body.mover.moved
        body.mover.moved = lambda *a: asked.append(a) or at(*a)
        for k in range(3):
            for i in range(12):
                body.trailing(1+k/192, [{"move": "walk", "from": -.1*i}], {"head": [0, 0, k+i]}, 1.)
            if k == 0: first = len(asked)
        self.assertLess(len(asked)-first, first/4)

    def test_all_bodies_share_one_room(self):
        from unittest import mock
        from test_moves import person
        from studio import moves
        crowd = [person() for _ in range(3)]
        size = lambda: sum(w.size for body in crowd for w in body.mover.recalled.values())
        with mock.patch.object(moves, "share", lambda most: 10**6):
            for k in range(60):
                body, do = crowd[k % 3], [{"move": "walk", "from": -.1*k}]
                for i in range(20):
                    body.mover.again(do, i/60, None, 1.)
                self.assertLessEqual(size(), 10**6)
                self.assertEqual(len(next(reversed(body.mover.recalled.values())).known), 20)       # the newest walk is whole
        self.assertGreater(size(), 8*10**5)


if __name__ == "__main__":
    unittest.main()
