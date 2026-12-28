#!/usr/bin/env python
"""Run NTL9 BioEmu2 time-lagged propagation with wepy REVO."""

import argparse
import fcntl
import hashlib
import random
from pathlib import Path

import mdtraj as md
import numpy as np

from ntl9_restart import CycleCheckpoint, checkpoint_path, load_checkpoint
from wepy.reporter.hdf5 import WepyHDF5Reporter
from wepy.resampling.distances.distance import Distance
from wepy.resampling.resamplers.revo import REVOResampler
from wepy.sim_manager import Manager
from wepy.util.mdtraj import mdtraj_to_json_topology
from wepy.walker import Walker
from wepy.work_mapper.mapper import WorkerMapper
from wepy.runners.bioemu2 import BioEmu2GPUWorker, BioEmu2Runner


HERE = Path(__file__).resolve().parents[1]
DEFAULT_PDB = HERE / "inputs" / "ntl9_folded_start.pdb"
DEFAULT_SYSTEM = HERE / "inputs" / "system.yaml"


class NativeCADistance(Distance):
    """Squared distance between native C-alpha pair-distance vectors."""

    def __init__(self, topology, reference_xyz, cutoff_nm=0.8, r0_nm=0.8):
        self.topology = topology
        self.r0_nm = r0_nm
        ca = topology.select("name CA")
        residues = np.array([topology.atom(i).residue.index for i in ca])
        left, right = np.triu_indices(len(ca), k=1)
        keep = np.abs(residues[left] - residues[right]) >= 4
        pairs = np.column_stack((ca[left[keep]], ca[right[keep]]))
        traj = md.Trajectory(np.asarray(reference_xyz)[None, ...], topology)
        distances = md.compute_distances(traj, pairs)[0]
        self.pairs = pairs[distances < cutoff_nm]
        if not len(self.pairs):
            raise ValueError("No native C-alpha pairs found; check the NTL9 start structure")

    def image(self, state):
        traj = md.Trajectory(np.asarray(state["positions"])[None, ...], self.topology)
        return md.compute_distances(traj, self.pairs)[0] / self.r0_nm

    def image_distance(self, image_a, image_b):
        return float(np.sum(np.square(image_a - image_b)))


# These settings determine the simulated system, transition law and resampling.
DEFAULTS = dict(start_pdb=str(DEFAULT_PDB), system_yaml=str(DEFAULT_SYSTEM),
                msa=None, checkpoint="bioemu2-preview", checkpoint_path=None,
                walkers=48, lag_ns=1.0, seed=2029, pmax=0.1, char_dist=0.2305,
                merge_dist=0.1687, n_merge_max=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Simulation HDF5 path")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--cycles", type=int, help="New-run cycles (default 100)")
    duration.add_argument("--extend", type=int, help="Additional cycles for an existing run")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--start-pdb", type=Path)
    parser.add_argument("--system-yaml", type=Path)
    parser.add_argument("--msa", type=Path, help="Precomputed A3M file")
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--walkers", type=int)
    parser.add_argument("--lag-ns", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--pmax", type=float)
    parser.add_argument("--char-dist", type=float)
    parser.add_argument("--merge-dist", type=float)
    parser.add_argument("--n-merge-max", type=int, help="Maximum accepted REVO merges per cycle")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(args.out) + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another writer is using {args.out}")
        simulate(args, parser)


def simulate(args, parser):
    extending = args.extend is not None
    if extending:
        meta, walkers = load_checkpoint(args.out)
        settings = dict(meta["settings"])
        completed = meta["completed"]
        run_idx = meta["run_idx"] + 1
        cycles = args.extend
    else:
        if args.out.exists() or checkpoint_path(args.out).exists():
            parser.error(f"Output or checkpoint already exists for {args.out}")
        settings = dict(DEFAULTS)
        completed = run_idx = 0
        cycles = 100 if args.cycles is None else args.cycles

    if args.cache_dir is None:
        args.cache_dir = settings.get("cache_dir")
    settings["cache_dir"] = str(Path(args.cache_dir).absolute()) if args.cache_dir else None
    for key in DEFAULTS:
        value = getattr(args, key)
        if isinstance(value, Path):
            # Checkpoint paths may be symlinks with a sibling config.yaml.
            value = str(value.absolute())
        if value is not None:
            if extending and value != settings[key]:
                parser.error(f"--{key.replace('_', '-')} differs from the saved run settings")
            settings[key] = value
        setattr(args, key, settings[key])

    # Check small source inputs before opening the HDF5 for writing. Treat the
    # selected model checkpoint as immutable for the duration of the study.
    digests = {k: hashlib.sha256(Path(settings[k]).read_bytes()).hexdigest()
               for k in ("start_pdb", "system_yaml", "msa") if settings[k]}
    if extending and digests != settings["input_sha256"]:
        parser.error("A starting structure, system YAML or MSA changed since the checkpoint")
    settings["input_sha256"] = digests
    if args.n_merge_max is not None and args.n_merge_max < 0:
        parser.error("--n-merge-max must be non-negative")

    if args.workers < 1 or args.walkers < 2 or cycles < 1:
        parser.error("workers/cycles must be positive and walkers must be at least 2")
    mapper = WorkerMapper(num_workers=args.workers, worker_type=BioEmu2GPUWorker,
                          device_ids=list(range(args.workers)))

    source = md.load(str(args.start_pdb))
    runner = BioEmu2Runner(args.system_yaml, args.lag_ns, run_seed=args.seed, cycle_offset=completed,
                           msa_path=args.msa, checkpoint=args.checkpoint,
                           checkpoint_path=args.checkpoint_path, cache_dir=args.cache_dir)
    initial_state = runner.initial_state(source)
    from bioemu2 import System

    system = System.from_yaml(str(args.system_yaml))
    distance = NativeCADistance(system.topology, initial_state["positions"])
    if not extending:
        walkers = [Walker(initial_state, 1.0 / args.walkers) for _ in range(args.walkers)]
    resampler = REVOResampler(distance=distance, init_state=initial_state,
                              char_dist=args.char_dist, merge_dist=args.merge_dist,
                              n_merge_max=args.n_merge_max,
                              pmin=1e-12, pmax=args.pmax, dist_exponent=4, seed=args.seed)
    reporter = WepyHDF5Reporter(
        file_path=str(args.out), mode="r+" if extending else "x", topology=mdtraj_to_json_topology(system.topology),
        resampler=resampler, save_fields=("positions", "model_time_ns", "physicality_passed"),
        feature_shapes={"model_time_ns": (1,), "physicality_passed": (1,)},
        feature_dtypes={"model_time_ns": float, "physicality_passed": bool},
        units={"positions": "nm", "model_time_ns": "ns"},
    )
    checkpoint = CycleCheckpoint(args.out, settings, completed, run_idx)
    manager = Manager(walkers, runner=runner, resampler=resampler,
                      work_mapper=mapper, reporters=[reporter, checkpoint])
    if extending:
        # REVO's constructor seeds Python's RNG. Restore its saved stream afterwards.
        version, state, gauss = meta["random_state"]
        random.setstate((version, tuple(state), gauss))
        manager.continue_run_simulation(run_idx - 1, cycles, [1] * cycles)
    else:
        manager.run_simulation(cycles, 1)
    print(f"Wrote {cycles} REVO cycles to {args.out} ({completed + cycles} total)")


if __name__ == "__main__":
    main()
