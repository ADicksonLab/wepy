"""BioEmu2 time-lagged propagation as a wepy runner.

One wepy segment advances a walker by one BioEmu2 lag: the runner draws an
endpoint from the learned transition distribution conditioned on the walker's
coordinates. Pass a segment length of 1 to ``Manager.run_simulation``. The
model's internal denoising steps do not advance the walker.

Walker states
    ``positions``          (n_atoms, 3), nm, in ``system.topology`` atom order
    ``model_time_ns``      (1,), sum of lags along the lineage; starts at 0
    ``physicality_passed`` (1,), bool; present when ``record_physicality``
Build initial states with ``BioEmu2Runner.initial_state``. The model has no
periodic box, so states carry no ``box_vectors``. Use distance metrics and
boundary conditions that do not need one, and that ignore rigid-body motion:
each endpoint is superposed on its own parent frame.

Work mappers
    The model, alignment and trunk embeddings are cached once per process. Use
    ``WorkerMapper`` with ``BioEmu2GPUWorker`` (one persistent worker per GPU)
    or ``BioEmu2CPUWorker`` (one persistent worker per CPU process), or the
    serial ``Mapper``. ``TaskMapper`` starts a new process for every
    walker in every cycle and would reload the model for each segment. With
    the default "fork" start method, keep CUDA uninitialized in the parent.

Seeds, replay and restart
    A segment's seed derives from (run_seed, replicate_id, absolute cycle,
    walker slot), so cloned daughters in different slots draw independent
    noise. On CPU a segment replays bit for bit. On GPU, mixed precision and
    fused kernels make a replay statistically equivalent but not necessarily
    bitwise identical. When continuing an earlier run, pass
    ``cycle_offset=<cycles already completed>`` so seeds continue instead of
    repeating. The runner raises if a walker's model time exceeds what the
    absolute cycle allows, which catches a forgotten offset.
"""
import fcntl
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import logging
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from wepy.runners.runner import Runner
from wepy.walker import Walker, WalkerState
from wepy.work_mapper.worker import Worker

logger = logging.getLogger(__name__)

# The CPU fallback below edits a checkpoint config key seen in this release.
TESTED_BIOEMU2_VERSION = "0.1.0rc0"
# Longer covalent bonds in a starting structure indicate a wrong atom mapping
# or coordinates split across a periodic boundary.
MAX_START_BOND_NM = 0.25


def _mdtraj():
    try:
        import mdtraj
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "BioEmu2Runner needs MDTraj to read and propagate molecular coordinates."
        ) from error
    return mdtraj


def model_atom_indices(source, target):
    """Map each target atom to one source index by PDB identity and element."""
    def key(atom):
        r = atom.residue
        return (r.chain.chain_id, r.resSeq, r.name, atom.name, atom.element.symbol)

    wanted = [key(atom) for atom in target.atoms]
    needed = set(wanted)
    if len(needed) != len(wanted):
        raise ValueError("Ambiguous atom identities in model topology")
    matches = {}
    for atom in source.atoms:
        identity = key(atom)
        if identity in needed:
            if identity in matches:
                raise ValueError(f"Multiple source atoms match {identity}")
            matches[identity] = atom.index
    missing = needed.difference(matches)
    if missing:
        raise ValueError(f"Source lacks {len(missing)} required atoms, including {next(iter(missing))}")
    return np.array([matches[k] for k in wanted], dtype=int)


def check_start_bonds(xyz, topology, max_bond_nm=MAX_START_BOND_NM):
    """Reject coordinates whose covalent bonds are implausibly long."""
    bonds = np.array([(a.index, b.index) for a, b in topology.bonds], dtype=int)
    if len(bonds) == 0:
        return
    longest = float(np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1).max())
    if longest > max_bond_nm:
        raise ValueError(f"Longest covalent bond is {longest:.3f} nm (limit {max_bond_nm} nm); "
                         "check the atom mapping and periodic wrapping")


@lru_cache(maxsize=4)
def _system(system_yaml):
    from bioemu2 import System

    return System.from_yaml(system_yaml)


def _warn_untested_version():
    try:
        installed = version("bioemu2")
    except PackageNotFoundError:
        installed = "unknown"
    if installed != TESTED_BIOEMU2_VERSION:
        logger.warning("BioEmu2Runner was tested with bioemu2 %s; found %s.",
                       TESTED_BIOEMU2_VERSION, installed)


def _load_cpu_model(checkpoint, checkpoint_path, cache_dir, device):
    import yaml
    from bioemu2 import load_model
    from bioemu2.checkpoints import get_checkpoint_files, resolve_checkpoint_files

    # The preview config selects fused CUDA triangle multiplication. BioEmu2's
    # native PyTorch implementation uses the identical parameter layout.
    files = (resolve_checkpoint_files(checkpoint_path) if checkpoint_path else
             get_checkpoint_files(checkpoint, cache_dir=cache_dir))
    config = yaml.safe_load(files.config_path.read_text())
    try:
        embedder = config["score_model"]["sequence_embedder"]
        embedder["trimul_variant"]
    except (KeyError, TypeError) as error:
        raise RuntimeError(
            "The checkpoint config has no score_model.sequence_embedder.trimul_variant. "
            f"The CPU fallback was written for bioemu2 {TESTED_BIOEMU2_VERSION} and needs updating."
        ) from error
    embedder["trimul_variant"] = "full"
    with TemporaryDirectory() as tmp:
        local = Path(tmp) / "checkpoint.ckpt"
        local.symlink_to(files.checkpoint_path.resolve())
        local.with_name("config.yaml").write_text(yaml.safe_dump(config))
        return load_model(checkpoint_path=local, device=device, precision="32-true", matmul_precision=None)


def _load_msa(system, system_yaml, msa_path):
    from bioemu2 import get_msa

    if msa_path:
        return get_msa(system, source=Path(msa_path))
    logger.warning("No msa_path given: fetching or reusing a ColabFold alignment. "
                   "Pass a pre-fetched A3M for production runs.")
    # Workers start together; one fetches while the others wait for the disk cache.
    with open(f"{system_yaml}.msa.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return get_msa(system)


# The process ID is part of the cache key so that a forked child never reuses a
# model its parent built, which could hold an inherited CUDA context.
@lru_cache(maxsize=1)
def _session(pid, system_yaml, device, checkpoint, checkpoint_path, cache_dir, msa_path):
    """Keep model objects out of pickled runners and local to a worker process."""
    if mp.current_process().name.startswith("Walker-"):
        logger.warning("Loading BioEmu2 in a TaskMapper walker process. The model is "
                       "reloaded for every segment; use WorkerMapper with BioEmu2GPUWorker.")
    _warn_untested_version()
    start = time.time()
    import torch
    from bioemu2 import EmuSession, load_model

    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8
        model = load_model(checkpoint=None if checkpoint_path else checkpoint,
                           checkpoint_path=checkpoint_path, cache_dir=cache_dir if not checkpoint_path else None,
                           device=device, precision="bf16-mixed" if use_bf16 else "32-true")
    elif device.type == "cpu":
        model = _load_cpu_model(checkpoint, checkpoint_path, cache_dir, device)
    else:
        raise ValueError(f"Unsupported BioEmu2 device: {device}")
    if not model.supports_propagation:
        raise ValueError("BioEmu2 checkpoint does not support time-lagged propagation")
    system = _system(system_yaml)
    session = EmuSession(system, model=model, msa=_load_msa(system, system_yaml, msa_path),
                         mode="equilibrium")
    logger.info("Loaded BioEmu2 on %s in %.1f s (PID %d)", device, time.time() - start, pid)
    return session, system


def _physicality(trajectory, system):
    from bioemu2.sampling import check_physicality

    report = check_physicality(trajectory, system=system)
    return bool(report.passed[0]), report.reasons[0]


class BioEmu2Runner(Runner):
    """One seeded BioEmu2 transition per segment on the assigned device.

    cycle_offset is the number of cycles completed by earlier runs whose
    walkers this run continues. Keep inputs immutable throughout a run.
    """
    def __init__(self, system_yaml, lag_time_ns, *, run_seed, replicate_id=0,
                 cycle_offset=0, checkpoint="bioemu2-preview", checkpoint_path=None,
                 cache_dir=None, msa_path=None, device="cuda", record_physicality=True):
        if isinstance(lag_time_ns, bool) or not np.isfinite(lag_time_ns) or lag_time_ns <= 0:
            raise ValueError("lag_time_ns must be finite and positive")
        for n in (run_seed, replicate_id, cycle_offset):
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
                raise ValueError("Seed, replicate ID and cycle offset must be nonnegative integers")
        self.system_yaml = Path(system_yaml).resolve()
        self.lag_time_ns = float(lag_time_ns)
        self.run_seed, self.replicate_id, self.cycle_offset = map(int, (run_seed, replicate_id, cycle_offset))
        self.checkpoint = checkpoint
        # absolute(), not resolve(): resolving a Hugging Face cache symlink
        # leads to a blob without the config.yaml beside it.
        self.checkpoint_path = Path(checkpoint_path).absolute() if checkpoint_path else None
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.msa_path = Path(msa_path).resolve() if msa_path else None
        self.device = str(device)
        self.record_physicality = bool(record_physicality)

    def initial_state(self, structure, frame=0):
        """Return a time-zero WalkerState from one frame of an MDTraj trajectory.

        Atoms are matched to the model topology by chain, residue number and
        name, atom name and element. Extra atoms such as hydrogens, solvent or
        a terminal OXT are dropped; a missing model atom raises.
        """
        md = _mdtraj()
        system = _system(str(self.system_yaml))
        topology = system.topology
        xyz = np.array(structure.xyz[frame, model_atom_indices(structure.topology, topology)])
        if not np.isfinite(xyz).all():
            raise ValueError("Starting coordinates must be finite")
        check_start_bonds(xyz, topology)
        fields = dict(positions=xyz, model_time_ns=np.zeros(1))
        if self.record_physicality:
            passed, reason = _physicality(md.Trajectory(xyz[None], topology), system)
            if not passed:
                logger.warning("Starting structure fails BioEmu2 physicality checks: %s", reason)
            fields["physicality_passed"] = np.array([passed])
        return WalkerState(**fields)

    def segment_seed(self, cycle_idx, walker_idx):
        # Slot IDs are assigned after the preceding cycle's resampling.
        sequence = np.random.SeedSequence(
            [self.run_seed, self.replicate_id, self.cycle_offset + cycle_idx, walker_idx]
        )
        return int(sequence.generate_state(1, dtype=np.uint64)[0])

    def _device(self, platform_kwargs):
        import torch

        device = torch.device(self.device)
        if device.type == "cuda":
            index = (platform_kwargs or {}).get("DeviceIndex", device.index)
            device = torch.device("cuda", int(index) if index is not None else torch.cuda.current_device())
        return device

    def run_segment(self, walker, segment_length, *, cycle_idx, walker_idx,
                    platform_kwargs=None, **kwargs):
        if segment_length != 1:
            raise ValueError("Set wepy segment length to 1 for one BioEmu2 transition")
        md = _mdtraj()
        session, system = _session(os.getpid(), str(self.system_yaml), str(self._device(platform_kwargs)),
                                   self.checkpoint, self.checkpoint_path, self.cache_dir, self.msa_path)
        topology = system.topology
        xyz = np.asarray(walker.state["positions"])
        if xyz.shape != (topology.n_atoms, 3) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite coordinates in canonical model order (atoms, 3), nm")
        old_time = np.asarray(walker.state["model_time_ns"], dtype=float)
        if old_time.size != 1 or not np.isfinite(old_time).all():
            raise ValueError("Expected one finite model time in ns")
        absolute_cycle = self.cycle_offset + cycle_idx
        if old_time.item() > absolute_cycle * self.lag_time_ns * (1 + 1e-9) + 1e-9:
            raise ValueError(
                f"Walker {walker_idx} has model time {old_time.item()} ns at absolute cycle "
                f"{absolute_cycle}, more than {absolute_cycle} lags of {self.lag_time_ns} ns. "
                "When continuing a run, pass cycle_offset=<cycles already completed> so "
                "segment seeds are not reused.")
        endpoint = session.propagate(x0=md.Trajectory(xyz[None], topology), lag_time_ns=self.lag_time_ns,
                                     sampler="edm", seed=self.segment_seed(cycle_idx, walker_idx),
                                     progress=False)
        if (endpoint.xyz.shape != (1, topology.n_atoms, 3) or endpoint.topology != topology
                or not np.isfinite(endpoint.xyz).all()):
            raise ValueError("BioEmu2 returned an invalid endpoint")
        fields = walker.state.dict()
        fields.update(positions=endpoint.xyz[0].copy(),
                      model_time_ns=old_time.reshape(1) + self.lag_time_ns)
        if self.record_physicality:
            # A diagnostic only: every endpoint is kept, since replacing or
            # repairing flagged ones would change the transition rule.
            passed, reason = _physicality(endpoint, system)
            if not passed:
                logger.warning("Cycle %d walker %d endpoint fails physicality checks: %s",
                               absolute_cycle, walker_idx, reason)
            fields["physicality_passed"] = np.array([passed])
        return Walker(WalkerState(**fields), walker.weight)


class BioEmu2GPUWorker(Worker):
    """Persistent WorkerMapper worker that runs every segment on one GPU.

    WorkerMapper(num_workers=len(ids), worker_type=BioEmu2GPUWorker, device_ids=ids)
    gives worker i the CUDA device ids[i]. Each worker loads the model once.
    """
    NAME_TEMPLATE = "BioEmu2GPUWorker-{}"

    def run_task(self, task):
        device_id = self.mapper_attributes["device_ids"][self._worker_idx]
        return task(platform_kwargs={"DeviceIndex": str(device_id)})


class BioEmu2CPUWorker(Worker):
    """Persistent WorkerMapper process for CPU BioEmu2 inference."""

    NAME_TEMPLATE = "BioEmu2CPUWorker-{}"

    def run(self):
        import torch

        torch.set_num_threads(int(self.attributes.get("num_threads", 1)))
        super().run()
