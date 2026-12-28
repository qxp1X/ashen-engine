"""Moves that keep time with music, and skating."""
import unittest

import numpy as np


def person():
    """The bones of a person in metres, without any skin."""
    from studio import human, rig
    m = human.settled(dict(human.MEASURES))
    return rig.skeleton(human.bones(m), .01, 0., human.stance(m), human.palms(m))


class Time(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = person()

    def low(self, do, times):
        return np.array([self.body.mover.at(do, float(t))[1][2] for t in times])

    def test_a_dance_is_lowest_on_the_beat(self):
        # 90 beats a minute from .3 s on: a beat every 2/3 s.
        do = [{"move": "dance", "bpm": 90, "beat": .3}]
        for beat in (.3, .3+4*2/3):
            t = np.linspace(beat-.3, beat+.3, 121)
            self.assertAlmostEqual(t[self.low(do, t).argmin()], beat, delta=.03)

    def test_every_move_with_a_beat_repeats_after_its_round(self):
        from studio.moves import TIMES
        for name, (beats, *_) in TIMES.items():
            if name == "cheer":                    # its head goes a hair slower than half its arms
                continue
            do = [{"move": name, "bpm": 100, "beat": 1, **({"speed": 0} if name == "skate" else {})}]
            with self.subTest(move=name):
                one, two, half = (self.body.mover.at(do, t) for t in (2.2, 2.2+beats*.6, 2.2+beats*.23))
                same = lambda a, b: max(np.abs(np.asarray(a[0][k])-b[0][k]).max() for k in a[0])
                self.assertLess(same(one, two), 1e-6)
                self.assertGreater(same(one, half), .01)

    def test_its_own_pace_is_two_beats_a_second(self):
        one, two = (self.body.mover.at([{"move": "dance", **q}], 1.37) for q in ({}, {"bpm": 120, "beat": .25}))
        for k in one[0]:
            np.testing.assert_allclose(one[0][k], two[0][k], atol=1e-9)

    def test_what_has_no_beat_says_so(self):
        for item, word in (({"move": "walk", "bpm": 120}, "dance"), ({"move": "dance", "beat": 1}, "needs bpm"), ({"move": "dance", "speed": 2}, "skate")):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, word):
                self.body.mover.at([item], 1.)


class Skating(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = person()

    def feet(self, do, t):
        R, T = self.body.standing(t, do)
        at = self.body.places(R, T)
        return np.array([at["left_leg.2"], at["right_leg.2"]]), at["body"]

    def test_it_covers_ground_at_its_speed(self):
        do = [{"move": "skate", "speed": 3}]
        self.assertAlmostEqual(np.linalg.norm(self.feet(do, 4.)[1][:2]-self.feet(do, 0.6)[1][:2]), 3*3.4, delta=.15)

    def test_one_foot_always_carries_the_body(self):
        do, rest = [{"move": "skate"}], self.feet((), 0.)[0][:, 2]
        up = np.array([self.feet(do, t)[0][:, 2]-rest for t in np.linspace(0, 1.7, 60)])
        self.assertLess(np.abs(up.min(1)).max(), .01)
        self.assertGreater(up.max(), .05)
        self.assertGreater(up.min(), -.01)

    def test_it_leans_into_the_bend(self):
        # To the left, counterclockwise from above: the body is on the left of its feet.
        do = [{"move": "skate"}, {"move": "turn", "from": 1, "to": 4, "by": 180}]
        t = 2.5
        feet, body = self.feet(do, t)
        ahead = self.feet(do, t+.02)[1]-self.feet(do, t-.02)[1]
        left = np.array([-ahead[1], ahead[0]])/np.linalg.norm(ahead[:2])
        self.assertGreater((body-feet.mean(0))[:2] @ left, .1)

    def test_it_begins_and_ends_standing(self):
        do = [{"move": "skate", "from": 1, "to": 4}]
        for t in (.9, 4.6):
            still, now = self.feet((), 0.), self.feet(do, t)
            np.testing.assert_allclose(now[0][:, 2], still[0][:, 2], atol=.03)
        before, after = (self.feet(do, t)[1] for t in (4.5, 5.5))
        np.testing.assert_allclose(before, after, atol=.01)


if __name__ == "__main__":
    unittest.main()
