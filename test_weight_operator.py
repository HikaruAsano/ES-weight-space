import math
import random
import unittest

from weight_operator import propose


class WeightOperatorTests(unittest.TestCase):
    x = [[1., 2.], [3., 4.]]
    bank = [[[1., 0.], [0., 0.]]]

    def test_center_and_replay(self):
        a = {"axis": 0, "share": .5}
        high, low = propose(self.x, self.bank, a, random.Random(123))
        self.assertEqual((high, low), propose(self.x, self.bank, a, random.Random(123)))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(high[i][j] + low[i][j], 2*self.x[i][j])

    def test_expected_energy_and_alignment(self):
        for fraction in (0., .5):
            rng = random.Random(97)
            action = {"axis": 0 if fraction else None, "share": fraction}
            energy = [0.] * 4
            for _ in range(5000):
                high, _ = propose(self.x, self.bank, action, rng, sigma=1.)
                for j in range(4):
                    energy[j] += (high[j//2][j%2] - (j + 1))**2 / 5000
            self.assertAlmostEqual(sum(energy), 4., delta=.2)
            self.assertAlmostEqual(energy[0], 1.+3*fraction, delta=.16)

    def test_bad_input(self):
        for action in ({"axis": True, "share": .5}, {"axis": 0, "share": 0},
                       {"axis": 0, "share": .8}, {"axis": 1, "share": .75}):
            with self.assertRaises(ValueError):
                propose(self.x, self.bank, action, random.Random(7))
        for bad in ([[0., 0.], [0., 0.]], [[math.inf, 1.], [0., 1.]], [[1., 2.]]):
            with self.assertRaises(ValueError):
                propose(self.x, [bad], {"axis": 0, "share": .5}, random.Random(7))
