#!/usr/bin/env python
"""Run NTL9 BioEmu2 time-lagged propagation with wepy REVO."""

import argparse
from pathlib import Path

import mdtraj as md
import numpy as np
from bioemu2 import System

from wepy.reporter.hdf5 import WepyHDF5Reporter
from wepy.resampling.distances.distance import Distance
from wepy.resampling.resamplers.revo import REVOResampler
from wepy.sim_manager import Manager
from wepy.util.mdtraj import mdtraj_to_json_topology
from wepy.walker import Walker
from wepy.work_mapper.mapper import Mapper, WorkerMapper
from wepy.runners.bioemu2 import BioEmu2CPUWorker, BioEmu2GPUWorker, BioEmu2Runner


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-pdb", type=Path, default=DEFAULT_PDB)
    parser.add_argument("--system-yaml", type=Path, default=DEFAULT_SYSTEM)
    parser.add_argument("--out", type=Path, required=True, help="New output HDF5 path")
    parser.add_argument("--msa", type=Path, default=None, help="Optional precomputed A3M file")
    parser.add_argument("--checkpoint", default="bioemu2-preview")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--walkers", type=int, default=48)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--lag-ns", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--pmax", type=float, default=0.1, help="Maximum merged walker weight")
    parser.add_argument("--char-dist", type=float, default=0.2305)
    parser.add_argument("--merge-dist", type=float, default=0.1687)
    args = parser.parse_args()

    if args.workers < 1 or args.walkers < 2 or args.cycles < 1:
        parser.error("workers/cycles must be positive and walkers must be at least 2")
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.workers == 1:
        if args.device == "cpu":
            import torch
            torch.set_num_threads(args.threads)
        mapper = Mapper()
    elif args.device == "cuda":
        mapper = WorkerMapper(num_workers=args.workers, worker_type=BioEmu2GPUWorker,
                              device_ids=list(range(args.workers)))
    else:
        mapper = WorkerMapper(num_workers=args.workers, worker_type=BioEmu2CPUWorker,
                              worker_attributes={"num_threads": args.threads})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    source = md.load(str(args.start_pdb))
    runner = BioEmu2Runner(args.system_yaml, args.lag_ns, run_seed=args.seed,
                           msa_path=args.msa, checkpoint=args.checkpoint,
                           checkpoint_path=args.checkpoint_path, cache_dir=args.cache_dir,
                           device=args.device)
    initial_state = runner.initial_state(source)
    system = System.from_yaml(str(args.system_yaml))
    distance = NativeCADistance(system.topology, initial_state["positions"])
    walkers = [Walker(initial_state, 1.0 / args.walkers) for _ in range(args.walkers)]
    resampler = REVOResampler(distance=distance, init_state=initial_state,
                              char_dist=args.char_dist, merge_dist=args.merge_dist,
                              pmin=1e-12, pmax=args.pmax, dist_exponent=4, seed=args.seed)
    reporter = WepyHDF5Reporter(
        file_path=str(args.out), mode="x", topology=mdtraj_to_json_topology(system.topology),
        resampler=resampler, save_fields=("positions", "model_time_ns", "physicality_passed"),
        feature_shapes={"model_time_ns": (1,), "physicality_passed": (1,)},
        feature_dtypes={"model_time_ns": float, "physicality_passed": bool},
        units={"positions": "nm", "model_time_ns": "ns"},
    )
    manager = Manager(walkers, runner=runner, resampler=resampler,
                      work_mapper=mapper, reporters=[reporter])
    manager.run_simulation(args.cycles, 1)
    print(f"Wrote {args.cycles} REVO cycles to {args.out}")


if __name__ == "__main__":
    main()
