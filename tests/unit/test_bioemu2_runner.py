"""Contracts for the packaged runner, with model propagation mocked."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

try:
    import mdtraj as md
except ImportError:
    md = None
import numpy as np
from wepy.walker import Walker, WalkerState

from wepy.runners.bioemu2 import _load_msa, _session, BioEmu2GPUWorker, BioEmu2Runner, model_atom_indices


@unittest.skipIf(md is None, "requires MDTraj")
class RunnerContract(TestCase):
    def setUp(self):
        self.runner = BioEmu2Runner("unused.yaml", 2.5, run_seed=99, device="cuda",
                                    record_physicality=False)
        device_mock = patch.object(BioEmu2Runner, "_device", return_value="cuda:0")
        device_mock.start()
        self.addCleanup(device_mock.stop)
        self.top = md.Topology()
        residue = self.top.add_residue("GLY", self.top.add_chain("A"), resSeq=1)
        n = self.top.add_atom("N", md.element.nitrogen, residue)
        ca = self.top.add_atom("CA", md.element.carbon, residue)
        self.top.add_bond(n, ca)
        self.system = SimpleNamespace(topology=self.top)
        state = WalkerState(positions=np.zeros((2, 3)), model_time_ns=np.zeros(1))
        self.parent = Walker(state, 0.4)

    def mock_session(self, get_session):
        session = Mock()
        get_session.return_value = (session, self.system)
        def propagate(*, x0, lag_time_ns, sampler, seed, progress):
            self.assertEqual(lag_time_ns, 2.5)
            return md.Trajectory(x0.xyz + np.random.default_rng(seed).normal(size=x0.xyz.shape), self.top)
        session.propagate.side_effect = propagate
        return session

    def test_mapping_reordered_atoms_and_missing_atom(self):
        t = md.Topology()
        residue = t.add_residue("GLY", t.add_chain("A"), resSeq=1)
        t.add_atom("CA", md.element.carbon, residue)
        with self.assertRaisesRegex(ValueError, "lacks"):
            model_atom_indices(t, self.top)
        t.add_atom("H", md.element.hydrogen, residue)
        t.add_atom("N", md.element.nitrogen, residue)
        np.testing.assert_array_equal(model_atom_indices(t, self.top), [2, 0])
        t.add_atom("CA", md.element.carbon, residue)
        with self.assertRaisesRegex(ValueError, "Multiple"):
            model_atom_indices(t, self.top)

    def test_rejects_bool_arguments(self):
        with self.assertRaisesRegex(ValueError, "nonnegative integers"):
            BioEmu2Runner("unused.yaml", 1.0, run_seed=True)

    @patch("wepy.runners.bioemu2._session")
    def test_ancestry_independent_clones_and_replay(self, get_session):
        session = self.mock_session(get_session)
        one = self.runner.run_segment(self.parent, 1, cycle_idx=0, walker_idx=0)
        self.assertIs(type(one.state), WalkerState)
        daughters = one.clone(1)
        a, b = [self.runner.run_segment(w, 1, cycle_idx=1, walker_idx=i) for i, w in enumerate(daughters)]
        for call in session.propagate.call_args_list[1:]:
            np.testing.assert_array_equal(call.kwargs["x0"].xyz[0], one.state["positions"])
        self.assertFalse(np.array_equal(a.state["positions"], b.state["positions"]))
        self.assertAlmostEqual(a.weight + b.weight, self.parent.weight)
        np.testing.assert_array_equal(a.state["model_time_ns"], [5.0])
        np.testing.assert_array_equal(self.parent.state["positions"], np.zeros((2, 3)))
        restarted = BioEmu2Runner("unused.yaml", 2.5, run_seed=99, device="cuda", cycle_offset=1,
                                  record_physicality=False)
        replay = restarted.run_segment(daughters[0], 1, cycle_idx=0, walker_idx=0)
        np.testing.assert_array_equal(a.state["positions"], replay.state["positions"])
        with self.assertRaisesRegex(ValueError, "length"):
            self.runner.run_segment(self.parent, 3, cycle_idx=0, walker_idx=0)

    @patch("wepy.runners.bioemu2._session")
    def test_restart_without_cycle_offset_raises(self, get_session):
        self.mock_session(get_session)
        one = self.runner.run_segment(self.parent, 1, cycle_idx=0, walker_idx=0)
        with self.assertRaisesRegex(ValueError, "cycle_offset"):
            self.runner.run_segment(one, 1, cycle_idx=0, walker_idx=0)
        self.runner.run_segment(one, 1, cycle_idx=1, walker_idx=0)

    @patch("wepy.runners.bioemu2._session")
    def test_invalid_endpoint(self, get_session):
        session = Mock()
        get_session.return_value = (session, self.system)
        session.propagate.return_value = md.Trajectory(np.full((1, 2, 3), np.nan), self.top)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.runner.run_segment(self.parent, 1, cycle_idx=0, walker_idx=0)

    @patch("wepy.runners.bioemu2._physicality", return_value=(False, "clash"))
    @patch("wepy.runners.bioemu2._session")
    def test_physicality_recorded_and_endpoint_kept(self, get_session, physicality):
        self.mock_session(get_session)
        self.runner.record_physicality = True
        with self.assertLogs("wepy.runners.bioemu2", "WARNING") as logs:
            one = self.runner.run_segment(self.parent, 1, cycle_idx=0, walker_idx=0)
        np.testing.assert_array_equal(one.state["physicality_passed"], [False])
        self.assertFalse(np.array_equal(one.state["positions"], self.parent.state["positions"]))
        self.assertIn("clash", logs.output[0])

    @patch("wepy.runners.bioemu2._physicality", return_value=(True, None))
    @patch("wepy.runners.bioemu2._system")
    def test_initial_state_maps_and_checks_bonds(self, get_system, physicality):
        get_system.return_value = self.system
        source = md.Topology()
        residue = source.add_residue("GLY", source.add_chain("A"), resSeq=1)
        for name, element in (("CA", md.element.carbon), ("H", md.element.hydrogen), ("N", md.element.nitrogen)):
            source.add_atom(name, element, residue)
        xyz = np.array([[[0.15, 0, 0], [9, 9, 9], [0, 0, 0]]], dtype=np.float32)
        self.runner.record_physicality = True
        state = self.runner.initial_state(md.Trajectory(xyz, source))
        np.testing.assert_array_equal(state["positions"], xyz[0, [2, 0]])
        np.testing.assert_array_equal(state["model_time_ns"], [0.0])
        np.testing.assert_array_equal(state["physicality_passed"], [True])
        xyz[0, 0, 0] = 0.4
        with self.assertRaisesRegex(ValueError, "covalent bond"):
            self.runner.initial_state(md.Trajectory(xyz, source))

    def test_gpu_worker_passes_device_index(self):
        worker = BioEmu2GPUWorker.__new__(BioEmu2GPUWorker)
        worker._worker_idx = 1
        worker._mapper_attributes = {"device_ids": [3, 5]}
        task = Mock(return_value="done")
        self.assertEqual(worker.run_task(task), "done")
        task.assert_called_once_with(platform_kwargs={"DeviceIndex": "5"})

    def test_seed_width_and_replicate(self):
        expected = np.random.SeedSequence([99, 0, 3, 4]).generate_state(1, dtype=np.uint64)[0]
        self.assertGreater(int(expected), 2**32)
        self.assertEqual(self.runner.segment_seed(3, 4), int(expected))
        other = BioEmu2Runner("unused.yaml", 2.5, run_seed=99, replicate_id=1)
        self.assertNotEqual(other.segment_seed(3, 4), int(expected))

    @patch("wepy.runners.bioemu2._session")
    def test_disabled_physicality_drops_inherited_flag(self, get_session):
        self.mock_session(get_session)
        fields = self.parent.state.dict()
        fields["physicality_passed"] = np.array([True])
        parent = Walker(WalkerState(**fields), 0.4)
        child = self.runner.run_segment(parent, 1, cycle_idx=0, walker_idx=0)
        self.assertNotIn("physicality_passed", child.state.dict())
        self.assertIn("physicality_passed", parent.state.dict())


class WorkerSetup(TestCase):
    def test_device_outside_worker_visibility(self):
        torch = Mock()
        torch.device.return_value.index = 2
        torch.cuda.device_count.return_value = 2
        with patch.dict(sys.modules, {"torch": torch}), self.assertRaisesRegex(ValueError, "sees 2 CUDA"):
            _session(1, "unused", "cuda:2", None, None, None, None)
        torch.cuda.set_device.assert_not_called()

    def test_msa_lock_in_shared_cache(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            colabfold = Mock()
            colabfold.msa_cache_dir.return_value = cache
            package = Mock()
            with patch.dict(sys.modules, {"bioemu2": package, "bioemu2.msa.colabfold": colabfold}):
                _load_msa("system", None)
            self.assertTrue((cache / ".wepy-msa.lock").is_file())
            package.get_msa.assert_called_once_with("system")
