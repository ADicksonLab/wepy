"""Cycle checkpoints for the NTL9 example's fixed set of walker fields."""
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from uuid import uuid4

import h5py
import numpy as np

from wepy.reporter.reporter import Reporter
from wepy.walker import Walker, WalkerState


def checkpoint_path(output):
    return Path(str(output) + ".restart.npz")


class CycleCheckpoint(Reporter):
    """Register after the HDF5 reporter so its cycle is on disk first."""

    def __init__(self, output, settings, completed, run_idx):
        self.output = output
        self.settings = settings
        self.completed = completed
        self.run_idx = run_idx

    def init(self, **kwargs):
        with h5py.File(self.output, "r+") as h5:
            if self.run_idx == 0:
                h5.attrs["ntl9_restart_id"] = uuid4().hex
            self.file_id = h5.attrs["ntl9_restart_id"]

    def report(self, cycle_idx, resampled_walkers, **kwargs):
        meta = dict(version=1, file_id=self.file_id, settings=self.settings,
                    completed=self.completed + cycle_idx + 1, run_idx=self.run_idx,
                    cycle_idx=cycle_idx, random_state=random.getstate())
        path = checkpoint_path(self.output)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.savez(stream, metadata=json.dumps(meta),
                         positions=[w.state["positions"] for w in resampled_walkers],
                         model_time_ns=[w.state["model_time_ns"] for w in resampled_walkers],
                         physicality_passed=[w.state["physicality_passed"] for w in resampled_walkers],
                         weights=[w.weight for w in resampled_walkers])
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        os.replace(tmp, path)


def load_checkpoint(output):
    path = checkpoint_path(output)
    if not path.is_file():
        raise ValueError(f"Missing cycle checkpoint: {path}. Supply a run created with checkpointing.")
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(saved["metadata"].item())
        if meta["version"] != 1:
            raise ValueError("Unsupported NTL9 checkpoint version")
        weights = saved["weights"]
        positions = saved["positions"]
        times = saved["model_time_ns"]
        flags = saved["physicality_passed"]
    n = meta["settings"]["walkers"]
    if (weights.shape != (n,) or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)
            or positions.ndim != 3 or positions.shape[0] != n or positions.shape[2] != 3
            or not np.isfinite(positions).all() or times.shape != (n, 1)
            or not np.allclose(times, meta["completed"] * meta["settings"]["lag_ns"])
            or flags.shape != (n, 1)):
        raise ValueError("Invalid walker data in NTL9 checkpoint")

    with h5py.File(output, "r") as h5:
        runs = h5["runs"]
        if h5.attrs.get("ntl9_restart_id") != meta["file_id"] or len(runs) != meta["run_idx"] + 1:
            raise ValueError("Checkpoint belongs to a different HDF5 file or run")
        completed = 0
        for idx in range(len(runs)):
            run = runs[str(idx)]
            trajs = run["trajectories"]
            cycles = len(run["resampler/_cycle_idxs"])
            if (cycles < 1 or len(trajs) != n or len(run["resampling/_cycle_idxs"]) != n * cycles
                    or any(len(t[field]) != cycles for t in trajs.values()
                           for field in ("positions", "weights", "model_time_ns", "physicality_passed"))
                    or int(run["resampler/_cycle_idxs"][-1]) != cycles - 1):
                raise ValueError(f"Incomplete HDF5 cycle records in run {idx}")
            completed += cycles
        if (completed != meta["completed"] or cycles != meta["cycle_idx"] + 1
                or not np.all(run["resampling/_cycle_idxs"][-n:] == cycles - 1)
                or any(not np.isclose(t["model_time_ns"][-1, 0], times[0, 0])
                       for t in trajs.values())):
            raise ValueError("Checkpoint and HDF5 disagree on the last completed cycle")

    walkers = [Walker(WalkerState(positions=x, model_time_ns=t, physicality_passed=f), float(w))
               for x, t, f, w in zip(positions, times, flags, weights)]
    return meta, walkers
