"""Lineage (parent tables) for Huber-Kim / variable-population WE runs.

Huber-Kim resampling writes several resampling *steps* per cycle (one per
elementary split or merge) and the number of walkers changes from step to
step and from cycle to cycle. The general functions in
:mod:`wepy.analysis.parents` (``resampling_panel`` and everything built on
it) assume one fixed-width step per cycle and fail on these files.

This module builds the same kind of *net parent table* directly from the
resampling records using the decision class's own ``parents()`` method:

``parent_table[c][j]`` is the index of the walker (trajectory slot) in
cycle ``c`` whose resampling produced walker ``j`` of cycle ``c + 1``.

The table is a ragged list of lists and can be passed unchanged to the
general :func:`wepy.analysis.parents.ancestors`, which is re-exported here.
Frames for the resulting trace must be fetched with
:mod:`wepy.analysis.huber_kim.frames`, not ``WepyHDF5.get_run_trace_fields``.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from wepy.analysis.parents import ancestors  # noqa: F401  (re-exported, unchanged)
from wepy.resampling.decisions.variable_population import (
    VariablePopulationCloneMergeDecision,
)

DEFAULT_DECISION = VariablePopulationCloneMergeDecision


def resampling_steps(wepy_h5, run_idx):
    """Read one run's resampling records grouped as cycle -> step -> walker.

    Parameters
    ----------
    wepy_h5 : wepy.hdf5.WepyHDF5
        An open WepyHDF5 object.
    run_idx : int

    Returns
    -------
    steps : list of list of list of tuple
        ``steps[cycle][step][walker] = (decision_id, target_idxs)`` with
        ``target_idxs`` a tuple of ints. Records are ordered explicitly by
        (cycle, step, walker) -- not by namedtuple field order.
    """
    grp = wepy_h5.run(run_idx)["resampling"]
    cycles = np.asarray(grp["_cycle_idxs"][:]).reshape(-1)
    step_idxs = np.asarray(grp["step_idx"][:]).reshape(-1)
    walker_idxs = np.asarray(grp["walker_idx"][:]).reshape(-1)
    decision_ids = np.asarray(grp["decision_id"][:]).reshape(-1)
    targets = grp["target_idxs"][:]

    nested = defaultdict(lambda: defaultdict(list))
    for i in np.lexsort((walker_idxs, step_idxs, cycles)):
        nested[int(cycles[i])][int(step_idxs[i])].append(
            (int(walker_idxs[i]), int(decision_ids[i]),
             tuple(int(x) for x in np.asarray(targets[i]).reshape(-1)))
        )

    n_cycles = max(nested) + 1 if nested else 0
    steps = []
    for c in range(n_cycles):
        if c not in nested:
            raise ValueError(f"run {run_idx}: no resampling records for cycle {c}")
        cycle_steps = []
        for s in range(max(nested[c]) + 1):
            recs = nested[c].get(s)
            if not recs:
                raise ValueError(f"run {run_idx}: cycle {c} is missing step {s}")
            walker_order = [w for w, _, _ in recs]
            if walker_order != list(range(len(recs))):
                raise ValueError(
                    f"run {run_idx}: cycle {c} step {s} walker indices are not 0..n-1"
                )
            cycle_steps.append([(d, t) for _, d, t in recs])
        steps.append(cycle_steps)
    return steps


def steps_from_records(records):
    """Group one cycle's resampling records into steps.

    ``records`` are the resampling records of a single cycle, as dicts (the
    ``resampling_data`` returned by ``HuberKimResampler.resample``) or as
    objects with ``step_idx``, ``walker_idx``, ``decision_id`` and
    ``target_idxs`` attributes. Returns ``steps[step][walker] =
    (decision_id, target_idxs)`` for :func:`cycle_net_parents`.
    """
    def get(rec, key):
        value = rec[key] if isinstance(rec, dict) else getattr(rec, key)
        return np.asarray(value).reshape(-1)

    by_step = defaultdict(list)
    for rec in records:
        by_step[int(get(rec, "step_idx")[0])].append((
            int(get(rec, "walker_idx")[0]),
            int(get(rec, "decision_id")[0]),
            tuple(int(x) for x in get(rec, "target_idxs")),
        ))
    steps = []
    for s in range(max(by_step) + 1):
        recs = sorted(by_step[s])
        if [w for w, _, _ in recs] != list(range(len(recs))):
            raise ValueError(f"step {s} walker indices are not 0..n-1")
        steps.append([(d, t) for _, d, t in recs])
    return steps


def cycle_net_parents(cycle_steps, decision_class=DEFAULT_DECISION):
    """Net parent of every post-resampling walker for one cycle.

    Composes the per-step parent lists so that entry ``j`` is the index of
    the pre-resampling walker that post-resampling walker ``j`` descends from.
    """
    net = None
    for step in cycle_steps:
        step_parents = decision_class.parents(step)
        net = step_parents if net is None else [net[p] for p in step_parents]
    if net is None:
        raise ValueError("cycle has no resampling steps")
    return [int(p) for p in net]


def parent_table_from_steps(steps, decision_class=DEFAULT_DECISION):
    """Net parent table (ragged list of lists) from grouped resampling steps."""
    return [cycle_net_parents(cycle_steps, decision_class) for cycle_steps in steps]


def walkers_per_cycle_from_steps(steps):
    """Number of walkers that ran dynamics in each cycle (records in step 0)."""
    return np.array([len(cycle_steps[0]) for cycle_steps in steps], dtype=int)


def parent_table(wepy_h5, run_idx, decision_class=DEFAULT_DECISION):
    """Net parent table for one run of a Huber-Kim (variable-population) file.

    The result can be passed to :func:`ancestors`.
    """
    return parent_table_from_steps(resampling_steps(wepy_h5, run_idx), decision_class)


def post_resampling_weights(pre_weights, cycle_steps, decision_class=DEFAULT_DECISION):
    """Replay one cycle's resampling steps on the walker weights.

    CLONE divides a weight equally among its targets; SQUASH and KEEP_MERGE
    add their weights into the merge target; NOTHING carries its weight.
    Returns the weights of the post-resampling walkers in slot order.
    """
    enum = decision_class.ENUM
    weights = [float(w) for w in pre_weights]
    for step in cycle_steps:
        if len(step) != len(weights):
            raise ValueError("step width does not match the number of weights")
        n_out = 1 + max(max(t) for _, t in step)
        new = [0.0] * n_out
        for w, (decision_id, targets) in zip(weights, step):
            if decision_id == enum.CLONE.value:
                for t in targets:
                    new[t] += w / len(targets)
            else:
                new[targets[0]] += w
        weights = new
    return weights


@dataclass
class Contig:
    """A parent table spanning one or more continued runs.

    Attributes
    ----------
    parent_table : list of list of int
        Net parent table over *global* cycle indices (run after run).
    run_idxs : list of int
        Runs in order.
    run_n_cycles : list of int
        Number of cycles in each run.
    joins : list of str
        For each run boundary, how the next run's initial walkers relate to
        the previous run: ``'frames'`` (the last cycle's walkers before
        resampling, which is what WalkerPklReporter saves) or ``'resampled'``
        (the walkers after the last resampling).
    """

    parent_table: list
    run_idxs: list
    run_n_cycles: list
    joins: list = field(default_factory=list)

    @property
    def n_cycles(self):
        return int(sum(self.run_n_cycles))

    def local(self, cycle_idx):
        """Map a global cycle index to (run_idx, cycle index within that run)."""
        if not 0 <= cycle_idx < self.n_cycles:
            raise IndexError(f"cycle {cycle_idx} outside 0..{self.n_cycles - 1}")
        offset = 0
        for run_idx, n in zip(self.run_idxs, self.run_n_cycles):
            if cycle_idx < offset + n:
                return run_idx, cycle_idx - offset
            offset += n
        raise AssertionError("unreachable")

    def global_cycle(self, run_idx, local_cycle_idx):
        """Map (run_idx, cycle within run) to the global cycle index."""
        offset = 0
        for r, n in zip(self.run_idxs, self.run_n_cycles):
            if r == run_idx:
                if not 0 <= local_cycle_idx < n:
                    raise IndexError(f"run {run_idx} has {n} cycles")
                return offset + local_cycle_idx
            offset += n
        raise KeyError(f"run {run_idx} is not part of this contig")


def _frame_weights(wepy_h5, run_idx, cycle_idx, n_walkers):
    """Weights stored in the trajectory frames of one cycle, in slot order."""
    from wepy.analysis.huber_kim.frames import FrameIndexer  # local import: no cycle

    indexer = FrameIndexer(n_walkers)
    trajs = wepy_h5.run(run_idx)["trajectories"]
    return np.array([
        float(np.asarray(trajs[str(slot)]["weights"][indexer(slot, cycle_idx)]).reshape(-1)[0])
        for slot in range(n_walkers[cycle_idx])
    ])


def _init_weights(wepy_h5, run_idx):
    grp = wepy_h5.run(run_idx)["init_walkers"]
    return np.array([
        float(np.asarray(grp[str(i)]["weights"][()]).reshape(-1)[0]) for i in range(len(grp))
    ])


def contig_parent_table(wepy_h5, run_idxs, decision_class=DEFAULT_DECISION,
                        join="auto", atol=1e-14):
    """Net parent table across continued runs (e.g. run 0 followed by run 1).

    Parameters
    ----------
    wepy_h5 : wepy.hdf5.WepyHDF5
        An open WepyHDF5 object.
    run_idxs : list of int
        Runs in continuation order. Each must be recorded in the file as a
        continuation of the one before it.
    join : {'auto', 'frames', 'resampled'}
        How each next run's initial walkers relate to the previous run.
        ``'auto'`` compares stored weights to decide and raises if neither
        interpretation matches.

    Returns
    -------
    Contig
    """
    run_idxs = [int(r) for r in run_idxs]
    continuations = {tuple(int(x) for x in pair) for pair in np.asarray(wepy_h5.continuations)}

    table, n_cycles_list, joins = [], [], []
    prev = None  # (run_idx, steps, n_walkers)
    for run_idx in run_idxs:
        steps = resampling_steps(wepy_h5, run_idx)
        n_walkers = walkers_per_cycle_from_steps(steps)
        run_table = parent_table_from_steps(steps, decision_class)

        if prev is not None:
            p_run, p_steps, p_n = prev
            if (run_idx, p_run) not in continuations:
                raise ValueError(f"run {run_idx} is not recorded as a continuation of run {p_run}")
            init_w = _init_weights(wepy_h5, run_idx)
            frame_w = _frame_weights(wepy_h5, p_run, len(p_steps) - 1, p_n)
            post_w = np.array(post_resampling_weights(frame_w, p_steps[-1], decision_class))
            frames_ok = len(init_w) == len(frame_w) and np.allclose(init_w, frame_w, rtol=0, atol=atol)
            resampled_ok = len(init_w) == len(post_w) and np.allclose(init_w, post_w, rtol=0, atol=atol)
            this_join = join
            if join == "auto":
                if frames_ok:
                    this_join = "frames"
                elif resampled_ok:
                    this_join = "resampled"
                else:
                    raise ValueError(
                        f"cannot tell how run {run_idx} continues run {p_run}: its initial "
                        "weights match neither the last cycle's walkers nor the resampled walkers"
                    )
            elif join == "frames" and not frames_ok:
                raise ValueError(f"run {run_idx} initial walkers do not match run {p_run}'s last frames")
            elif join == "resampled" and not resampled_ok:
                raise ValueError(f"run {run_idx} initial walkers do not match run {p_run}'s resampled walkers")
            if this_join == "frames":
                # the previous run's final resampling was not continued: identity link
                table[-1] = list(range(len(init_w)))
            joins.append(this_join)
            if len(table[-1]) != n_walkers[0]:
                raise ValueError(f"walker count mismatch at the join into run {run_idx}")

        table.extend(run_table)
        n_cycles_list.append(len(steps))
        prev = (run_idx, steps, n_walkers)

    return Contig(parent_table=table, run_idxs=run_idxs,
                  run_n_cycles=n_cycles_list, joins=joins)
