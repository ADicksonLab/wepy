"""Fetch the right frames for (walker, cycle) traces of Huber-Kim runs.

In a wepy HDF5 file, trajectory ``k`` holds one frame for every cycle in
which slot ``k`` held a walker. With a fixed walker count (REVO, WExplore)
that is every cycle, so frame index == cycle index, which is what
``WepyHDF5.get_run_trace_fields`` and ``run_trace_to_mdtraj`` assume.

With Huber-Kim the walker count changes, so for slots that are not always
occupied the frame index is *smaller* than the cycle index. The general
functions then silently return frames from the wrong cycle. The functions
here convert (slot, cycle) to the real frame index using the number of
walkers in each cycle.
"""

import numpy as np

from wepy.util.json_top import json_top_atom_count
from wepy.util.mdtraj import traj_fields_to_mdtraj

from wepy.analysis.huber_kim.lineage import (
    Contig,
    resampling_steps,
    walkers_per_cycle_from_steps,
)


class FrameIndexer:
    """Map (trajectory slot, cycle) to the frame index inside that trajectory.

    Parameters
    ----------
    n_walkers : sequence of int
        Number of walkers that ran dynamics in each cycle of one run.
    """

    def __init__(self, n_walkers):
        self.n_walkers = np.asarray(n_walkers, dtype=int)
        self._cumulative = {}

    def n_frames(self, traj_idx):
        """Number of frames trajectory ``traj_idx`` should contain."""
        return int(np.sum(self.n_walkers > traj_idx))

    def __call__(self, traj_idx, cycle_idx):
        traj_idx, cycle_idx = int(traj_idx), int(cycle_idx)
        if not 0 <= cycle_idx < len(self.n_walkers):
            raise IndexError(f"cycle {cycle_idx} outside 0..{len(self.n_walkers) - 1}")
        if self.n_walkers[cycle_idx] <= traj_idx:
            raise IndexError(
                f"slot {traj_idx} held no walker in cycle {cycle_idx} "
                f"({self.n_walkers[cycle_idx]} walkers)"
            )
        cum = self._cumulative.get(traj_idx)
        if cum is None:
            cum = np.cumsum(self.n_walkers > traj_idx)
            self._cumulative[traj_idx] = cum
        return int(cum[cycle_idx] - 1)


def walkers_per_cycle(wepy_h5, run_idx, check=True):
    """Number of walkers that ran dynamics in each cycle of a run.

    Taken from the resampling records (one record per walker in step 0).
    With ``check=True`` it also verifies that every trajectory holds exactly
    the expected number of frames.
    """
    n_walkers = walkers_per_cycle_from_steps(resampling_steps(wepy_h5, run_idx))
    if check:
        indexer = FrameIndexer(n_walkers)
        trajs = wepy_h5.run(run_idx)["trajectories"]
        if len(trajs) != int(n_walkers.max()):
            raise ValueError(
                f"run {run_idx}: {len(trajs)} trajectories but up to {n_walkers.max()} walkers"
            )
        for key in trajs:
            have = trajs[key]["weights"].shape[0]
            want = indexer.n_frames(int(key))
            if have != want:
                raise ValueError(
                    f"run {run_idx} trajectory {key}: {have} frames, expected {want}"
                )
    return n_walkers


def trace_frames(wepy_h5, trace, run_idx=None, contig=None):
    """Convert a trace of (walker, cycle) tuples to (run, trajectory, frame).

    Give either ``run_idx`` (trace cycles are cycles of that run) or a
    :class:`~wepy.analysis.huber_kim.lineage.Contig` (trace cycles are
    global cycles across its runs), e.g. the output of
    ``ancestors(contig.parent_table, ...)``.
    """
    if (run_idx is None) == (contig is None):
        raise ValueError("give exactly one of run_idx or contig")
    run_list = [int(run_idx)] if contig is None else list(contig.run_idxs)
    indexers = {r: FrameIndexer(walkers_per_cycle(wepy_h5, r, check=False)) for r in run_list}

    out = []
    for walker_idx, cycle_idx in trace:
        if contig is None:
            r, local = int(run_idx), int(cycle_idx)
        else:
            r, local = contig.local(int(cycle_idx))
        out.append((r, int(walker_idx), indexers[r](walker_idx, local)))
    return out


def get_trace_fields(wepy_h5, trace, fields, run_idx=None, contig=None):
    """Trajectory field data (e.g. positions, box_vectors) for a trace.

    The Huber-Kim-safe replacement for ``WepyHDF5.get_run_trace_fields``.
    Returns a dict mapping each field to an array with one entry per trace
    point, in trace order.
    """
    frames = trace_frames(wepy_h5, trace, run_idx=run_idx, contig=contig)
    data = {f: [] for f in fields}
    for r, traj_idx, frame_idx in frames:
        for f in fields:
            data[f].append(wepy_h5.get_traj_field(r, traj_idx, f, frames=[frame_idx])[0])
    return {f: np.array(v) for f, v in data.items()}


def _topology_for(wepy_h5, rep_path):
    """JSON topology for a representation.

    When the main representation covers every atom in order, the full
    topology is used directly. This avoids ``WepyHDF5.get_topology``'s
    subsetting step, which raises IndexError on some files (e.g. the KSL19
    runs) even though no atoms are actually removed.
    """
    if rep_path == "positions":
        full = wepy_h5.get_topology(alt_rep=None)
        main = wepy_h5.main_rep_idxs
        n_atoms = json_top_atom_count(full)
        if main is None or (len(main) == n_atoms and np.array_equal(np.asarray(main), np.arange(n_atoms))):
            return full
    return wepy_h5.get_topology(alt_rep=rep_path)


def trace_to_mdtraj(wepy_h5, trace, run_idx=None, contig=None, alt_rep=None):
    """mdtraj.Trajectory for a trace; Huber-Kim-safe ``run_trace_to_mdtraj``."""
    rep_path = wepy_h5._choose_rep_path(alt_rep)
    fields = get_trace_fields(wepy_h5, trace, [rep_path, "box_vectors"],
                              run_idx=run_idx, contig=contig)
    return traj_fields_to_mdtraj(fields, _topology_for(wepy_h5, rep_path), rep_key=rep_path)


__all__ = [
    "Contig",
    "FrameIndexer",
    "walkers_per_cycle",
    "trace_frames",
    "get_trace_fields",
    "trace_to_mdtraj",
]
