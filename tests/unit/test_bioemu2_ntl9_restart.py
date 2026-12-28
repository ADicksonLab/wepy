"""Exercise the NTL9 command, REVO and both reporters with simulated endpoints."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import importlib
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

try:
    import mdtraj as md
except ImportError:
    md = None

from wepy.work_mapper.mapper import Mapper


@unittest.skipIf(md is None, "requires MDTraj")
class TestNTL9Restart(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source = Path(__file__).resolve().parents[2] / "info/examples/BioEmu2_NTL9/source"
        with patch.object(sys, "path", [str(source), *sys.path]):
            self.example = importlib.import_module("run_ntl9_revo")

        system = SimpleNamespace(topology=md.load(str(self.example.DEFAULT_PDB)).topology)

        def propagate(x0, seed, **kwargs):
            noise = np.random.default_rng(seed).normal(0, 0.025, x0.xyz.shape)
            return md.Trajectory(x0.xyz + noise, system.topology)

        for mock in (
            patch.dict(sys.modules, {"bioemu2": SimpleNamespace(
                System=SimpleNamespace(from_yaml=lambda _: system))}),
            patch("wepy.runners.bioemu2._system", return_value=system),
            patch("wepy.runners.bioemu2._session", return_value=(SimpleNamespace(propagate=propagate), system)),
            patch("wepy.runners.bioemu2._physicality", return_value=(True, None)),
            patch("wepy.runners.bioemu2.BioEmu2Runner._device", return_value="cuda:0"),
            patch.object(self.example, "WorkerMapper", side_effect=lambda **kwargs: Mapper()),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def new(self, name, cycles):
        path = self.root / name
        self.example.main(["--out", str(path), "--cycles", str(cycles), "--walkers", "6",
                           "--lag-ns", "2.5", "--pmax", "1", "--merge-dist", "inf",
                           "--n-merge-max", "2", "--seed", "17"])
        return path

    def test_extension_matches_uninterrupted(self):
        full = self.new("full.h5", 5)
        split = self.new("split.h5", 2)
        self.example.main(["--out", str(split), "--extend", "3"])
        with h5py.File(full) as a, h5py.File(split) as b:
            left = a["runs/0"]
            parts = [b["runs/0"], b["runs/1"]]
            self.assertTrue(np.any(left["resampling/decision_id"][:] == 2))  # CLONE
            for slot in range(6):
                for field in ("positions", "weights", "model_time_ns", "physicality_passed"):
                    key = f"trajectories/{slot}/{field}"
                    np.testing.assert_array_equal(left[key][:], np.concatenate([r[key][:] for r in parts]))
            for key in ("resampling/decision_id", "resampling/walker_idx",
                        "resampling/target_idxs", "resampler/variation"):
                actual = np.concatenate([r[key][:] for r in parts])
                self.assertEqual(len(actual), len(left[key]))
                for expected, observed in zip(left[key][:], actual):
                    np.testing.assert_array_equal(expected, observed)
        full_meta, full_walkers = self.example.load_checkpoint(full)
        split_meta, split_walkers = self.example.load_checkpoint(split)
        self.assertEqual(full_meta["random_state"], split_meta["random_state"])
        for a, b in zip(full_walkers, split_walkers):
            self.assertEqual(a.weight, b.weight)
            np.testing.assert_array_equal(a.state["positions"], b.state["positions"])

    def test_rejects_mismatched_checkpoint_and_settings(self):
        path = self.new("partial.h5", 1)
        sidecar = self.example.checkpoint_path(path)
        old = sidecar.read_bytes()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.example.main(["--out", str(path), "--extend", "1", "--lag-ns", "9"])
        self.assertEqual(old, sidecar.read_bytes())
        self.example.main(["--out", str(path), "--extend", "1"])
        sidecar.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "different HDF5 file or run"):
            self.example.main(["--out", str(path), "--extend", "1"])

    def test_partial_hdf5_cycle_fails_before_append(self):
        path = self.new("truncated.h5", 2)
        with h5py.File(path, "r+") as h5:
            weights = h5["runs/0/trajectories/0/weights"]
            weights.resize(1, axis=0)
        with self.assertRaisesRegex(ValueError, "Incomplete HDF5 cycle"):
            self.example.main(["--out", str(path), "--extend", "1"])
        with h5py.File(path, "r") as h5:
            self.assertEqual(list(h5["runs"]), ["0"])
