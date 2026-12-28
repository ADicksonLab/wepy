"""Regression tests for the per-cycle REVO merge limit."""

import unittest

import numpy as np

from wepy.resampling.decisions.clone_merge import CloneMergeDecisionEnum
from wepy.resampling.distances.distance import XYEuclideanDistance
from wepy.resampling.resamplers.revo import REVOResampler
from wepy.walker import Walker, WalkerState


class TestMergeCap(unittest.TestCase):
    def test_merge_limit(self):
        for algorithm in ("pairs", "greedy"):
            for cap, cutoff, expected in [
                (0, None, 0), (1, None, 1), (5, 16.0, 5), (5, 0.5, 0)
            ]:
                with self.subTest(algorithm=algorithm, cap=cap, cutoff=cutoff):
                    self.check_cycles(algorithm, cap, cutoff, expected)

    def check_cycles(self, algorithm, cap, cutoff, expected):
        walkers = [Walker(WalkerState(x=float(i), y=0.0), 1 / 16) for i in range(16)]
        revo = REVOResampler(
            init_state=walkers[0].state, distance=XYEuclideanDistance(), char_dist=1,
            merge_alg=algorithm, merge_dist=cutoff, n_merge_max=cap, pmax=1, seed=12,
        )
        # Replay the same input in a second cycle to catch an accumulated merge count.
        for cycle in range(2):
            result, records, _ = revo.resample(walkers)
            decisions = [record["decision_id"].item() for record in records]
            assert decisions.count(CloneMergeDecisionEnum.SQUASH.value) == expected
            assert len(result) == len(walkers)
            assert np.isclose(sum(w.weight for w in result), 1.0)
