"""Checks for the post-hoc density analysis of V6.1."""
import unittest

from dense61 import METRICS, buckets, compare, features, means, reduce_cells


def action(start=5000, near=3, mode='sweep'):
    return dict(start_ms=start, near=near, mode=mode, targets=[0], target_points=10,
                helped=[0, 11, 12], target=[0], front=[0, 11, 16], gain=12,
                wrong=[16], held_points=11, clean_gain=1, exit='完成')


class StageAnalysis(unittest.TestCase):
    def test_target_and_other_points(self):
        row = features(action())
        self.assertEqual(len(row), 1+len(METRICS))
        self.assertEqual(row[1:5], (12, 10, 2, 11))
        self.assertEqual(row[5:11], (1, 1, 1, 1, 0, 1))
        self.assertEqual(row[-2:], (11, 1))
        with self.assertRaises(ValueError):
            features(dict(action(), gain=13))

    def test_first_attempt_and_period_boundaries(self):
        seq = [action(mode='spread'), action(39999), action(40000, 2),
               action(80000, 5), action(85000, mode='sipp')]
        teams = [dict(seed=1, actions=seq), dict(seed=1, actions=[action()]),
                 dict(seed=2, actions=[])]
        blocks = buckets(teams, 40)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(set(blocks[0]), {(0, 10, True), (1, 10, False), (2, 10, True)})
        self.assertFalse(blocks[1])
        first = buckets(teams, 40, True)
        self.assertEqual(first[0][0, 10, True][0], 1)

    def test_standardization_and_no_overlap(self):
        cells = {(0, 1, True): [3, 9], (0, 1, False): [1, 2],
                 (1, 1, True): [1, 4], (1, 1, False): [3, 3],
                 (1, 3, False): [2, 16]}
        self.assertEqual(means(cells)[0], (3.5, 1.5))
        self.assertEqual(means(cells, False)[0], (13/4, 21/6))
        self.assertIsNone(means({(0, 1, True): [1, 1], (0, 5, False): [1, 5]}))

    def test_resample_whole_seed(self):
        teams = [dict(seed=s, actions=[action(5000, d)]) for s in (8, 9) for d in (3, 1)]
        blocks = buckets(teams, 40, True)
        pooled = reduce_cells(blocks, [0, 0, 0])
        for side in (True, False):
            self.assertEqual(pooled[0, 10, side][:4], [3, 36, 30, 6])
        self.assertEqual(blocks[0][0, 10, True][0], 1)
        count, stats, _ = compare(blocks)
        self.assertEqual(count, [2, 2, 2, 2])
        self.assertEqual(stats[0][1:], [12, 12, 0, None, None, 0])

    def test_equal_value_different_time_is_not_a_match(self):
        teams = [dict(seed=1, actions=[action(start=0), action(29500), action(42100, 1)])]
        with self.assertRaises(ValueError):
            compare(buckets(teams, 40))
        self.assertEqual(compare(buckets(teams, 60))[0], [1, 1, 1, 1])


if __name__ == '__main__':
    unittest.main()
