
import unittest
import numpy as np

from src.sampling import (
    least_confidence,
    margin_sampling,
    entropy_sampling,
    random_sampling
)


class TestSampling(unittest.TestCase):

    def setUp(self):
        self.probs = np.array([
            [0.90, 0.05, 0.05],
            [0.34, 0.33, 0.33],
            [0.50, 0.45, 0.05]
        ])

    def test_least_confidence(self):
        scores = least_confidence(self.probs)
        self.assertEqual(np.argmax(scores), 1)

    def test_margin(self):
        scores = margin_sampling(self.probs)
        self.assertEqual(np.argmax(scores), 1)

    def test_entropy(self):
        scores = entropy_sampling(self.probs)
        self.assertEqual(np.argmax(scores), 1)

    def test_random_sampling(self):
        pool = np.arange(100)
        selected = random_sampling(pool, 10)

        self.assertEqual(len(selected), 10)
        self.assertEqual(len(np.unique(selected)), 10)
        self.assertTrue(np.isin(selected, pool).all())

    def test_entropy_certain_prediction(self):
        probs = np.array([[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(
            entropy_sampling(probs)[0],
            0.0,
            places=8
        )


if __name__ == "__main__":
    unittest.main()