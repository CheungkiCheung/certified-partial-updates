import unittest
import ocean
import ramsey
import six_qubit


class TestExamples(unittest.TestCase):
    def test_six_qubit(self):
        loss = six_qubit.run()
        self.assertAlmostEqual(loss['B'], .000564861346573467, places=11)
        self.assertAlmostEqual(loss['M'], .000399352649170073, places=11)

    def test_ramsey(self):
        results = ramsey.run()
        for k, score, moves in [('B', .22595, 15), ('M', .22033, 33)]:
            self.assertAlmostEqual(results[k][0], score, places=5)
            self.assertEqual(results[k][1], moves)

    def test_ocean(self):
        mse = ocean.run()
        self.assertAlmostEqual(mse['B'], 1.220565537062473, places=8)
        self.assertAlmostEqual(mse['M'], .964799760264725, places=8)
