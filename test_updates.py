import unittest

from phase_flip import boundaries, minimum_shots, power, ramp
from updates import certify, gain, gain_threshold


class TestUpdates(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(certify(0, 0, 0).weight, 0)
        self.assertEqual(certify(1, -1, 2).weight, 0)
        self.assertEqual(certify(1, 0, 0).weight, 0.5)
        self.assertEqual(certify(1, 1, 2).weight, 1)
        self.assertEqual(gain_threshold(1, 0.25), (0.5, 0))
        self.assertEqual(gain_threshold(1, 2), (1, 2))
        for args in [(-1, 0, 0), (1, 2, 1), (1, 0, float('nan'))]:
            with self.assertRaises(ValueError):
                certify(*args)

    def test_minimax(self):
        for low, high in [(-0.8, 2), (-0.5, 0.5), (0.2, 1.8)]:
            cap, w, floor = certify(1, low, high)
            self.assertLessEqual(w, cap)
            self.assertAlmostEqual(floor, gain(w, low, 1))
            self.assertGreaterEqual(floor, 0)

            def regret(a):
                return max(gain(min(1, (1 + z) / 2), z, 1) - gain(a, z, 1)
                           for z in (low, high))

            self.assertLessEqual(regret(w), min(regret(i * cap / 1000)
                                                 for i in range(1001)) + 1e-12)

    def test_fixed_budget(self):
        for key, n, expected in [('full', 841598, .088), ('half', 6663, .945)]:
            b = boundaries()[key]
            self.assertEqual(minimum_shots(b, .111), n)
            self.assertLess(power(n - 1, b, .111), .9)
            self.assertGreaterEqual(power(n, b, .111), .9)
            self.assertAlmostEqual(power(8192, b, .111), expected, delta=.0005)
            self.assertAlmostEqual(power(8192, b, b), .05)

    def test_first_move(self):
        full, half = (ramp(boundaries()[key]) for key in ('full', 'half'))
        self.assertAlmostEqual(full[-1, 0], .0054, delta=.00005)
        self.assertAlmostEqual(full[-1, 1], .00075, delta=.000005)
        self.assertAlmostEqual(half[-1, 1], .4832, delta=.00005)
        self.assertTrue((half[:, 0] == half[:, 1]).all())
