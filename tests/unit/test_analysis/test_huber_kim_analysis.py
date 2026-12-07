"""Tests for wepy.analysis.huber_kim (lineage and frame lookup for HK runs)."""

import numpy as np
import pytest

from wepy.analysis.huber_kim import (
    Contig,
    FrameIndexer,
    ancestors,
    cycle_net_parents,
    post_resampling_weights,
    steps_from_records,
)
from wepy.resampling.resamplers.huber_kim import HuberKimResampler, RectilinearBinMapper
from wepy.walker import Walker


class _State:
    """Distinct state objects so lineage can be checked by identity."""

    def __init__(self, x):
        self.x = float(x)


def _pcoord(walker):
    return [walker.state.x]


def _run_toy_cycles(n_cycles=25, seed=3):
    """Random-walk 'dynamics' plus real HK resampling; returns per-cycle data."""
    rng = np.random.default_rng(seed)
    resampler = HuberKimResampler(
        _pcoord, RectilinearBinMapper([[-np.inf, 0.5, 1.0, 1.5, np.inf]]), 3, rng=seed
    )
    walkers = [Walker(_State(0.2), 0.25) for _ in range(4)]
    cycles = []
    for _ in range(n_cycles):
        pre = [Walker(_State(w.state.x + rng.normal(0, 0.4)), w.weight) for w in walkers]
        post, resampling_data, _ = resampler.resample(pre)
        cycles.append((pre, post, resampling_data))
        walkers = post
    return cycles


def test_net_parents_point_to_the_walker_whose_state_survived():
    cycles = _run_toy_cycles()
    saw_population_change = saw_multistep = False
    for pre, post, records in cycles:
        steps = steps_from_records(records)
        parents = cycle_net_parents(steps)
        assert len(parents) == len(post)
        for j, p in enumerate(parents):
            # clones share the parent's state; a merge keeps the survivor's state
            assert post[j].state is pre[p].state
        saw_population_change |= len(post) != len(pre)
        saw_multistep |= len(steps) > 1
    assert saw_population_change and saw_multistep


def test_replayed_weights_match_resampled_walkers():
    for pre, post, records in _run_toy_cycles():
        weights = post_resampling_weights([w.weight for w in pre], steps_from_records(records))
        assert np.allclose(weights, [w.weight for w in post], rtol=0, atol=1e-15)


def test_ancestors_trace_follows_states_back_to_cycle_zero():
    cycles = _run_toy_cycles()
    table = [cycle_net_parents(steps_from_records(rec)) for _, _, rec in cycles]
    last = len(cycles) - 1
    trace = ancestors(table, last, 0)
    assert len(trace) == len(cycles)
    # walker w of cycle c+1 started from post-resampling walker w of cycle c
    for (w_prev, c_prev), (w_next, c_next) in zip(trace[:-1], trace[1:]):
        assert c_next == c_prev + 1
        post_c = cycles[c_prev][1]
        pre_c = cycles[c_prev][0]
        assert post_c[w_next].state is pre_c[w_prev].state


def test_frame_indexer_differs_from_cycle_index_when_population_changes():
    n_walkers = [4, 4, 8, 6, 8]
    idx = FrameIndexer(n_walkers)
    assert idx(0, 4) == 4                 # always-occupied slot: frame == cycle
    assert idx(5, 2) == 0                 # slot 5 first exists in cycle 2
    assert idx(5, 3) == 1
    assert idx(6, 4) == 1                 # slot 6 exists in cycles 2 and 4 only
    assert idx.n_frames(6) == 2
    with pytest.raises(IndexError):
        idx(6, 3)                         # slot 6 empty in cycle 3


def test_contig_maps_global_and_local_cycles():
    contig = Contig(parent_table=[[0]] * 7, run_idxs=[0, 1], run_n_cycles=[5, 2])
    assert contig.n_cycles == 7
    assert contig.local(4) == (0, 4)
    assert contig.local(5) == (1, 0)
    assert contig.global_cycle(1, 1) == 6
    with pytest.raises(IndexError):
        contig.local(7)
