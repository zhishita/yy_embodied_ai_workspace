import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import run_xvla_smoke as smoke


GPU_UUID = "GPU-00000000-0000-0000-0000-000000000001"


class InferenceSmokeTest(unittest.TestCase):
    def test_requires_full_uuid_and_preserves_inherited_mask(self):
        for selection in ("0", "GPU-1234", "GPU-00000000-0000-0000-0000-000000000002", ""):
            with self.subTest(inherited=selection):
                with self.assertRaises(ValueError):
                    smoke.authorized_gpu(GPU_UUID, selection)
        self.assertEqual(smoke.authorized_gpu(GPU_UUID, GPU_UUID), GPU_UUID)
        self.assertEqual(smoke.authorized_gpu(GPU_UUID, None), GPU_UUID)
        with self.assertRaises(ValueError):
            smoke.authorized_gpu("0", None)

    def test_busy_gpu_and_insufficient_vram_are_rejected(self):
        stats = {"uuid": GPU_UUID, "name": "NVIDIA GeForce RTX 4090", "free_mib": 19000, "utilization_pct": 0}
        smoke.require_idle_gpu(stats, {}, 8192)
        with self.assertRaisesRegex(RuntimeError, "occupied"):
            smoke.require_idle_gpu(stats, {43: 1000}, 8192)
        with self.assertRaisesRegex(RuntimeError, "free"):
            smoke.require_idle_gpu(dict(stats, free_mib=6000), {}, 8192)

    def test_loading_diagnostics_fail_before_device_transfer(self):
        loader = Mock()
        model = Mock()
        expected = {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [], "error_msgs": []}
        for field, problem in (("missing_keys", "weight"), ("unexpected_keys", "extra"),
                               ("mismatched_keys", ("weight", [3], [4])), ("error_msgs", "failure")):
            with self.subTest(field=field):
                loader.from_pretrained.return_value = (model, dict(expected, **{field: [problem]}))
                report = {}
                with self.assertRaisesRegex(RuntimeError, "loading diagnostics"):
                    smoke.load_model(loader, Path("model"), Mock(), "cuda:0", report)
                self.assertEqual(report["loading_diagnostics"][field], [problem])
        model.to.assert_not_called()
        call = loader.from_pretrained.call_args.kwargs
        self.assertTrue(call["local_files_only"])
        self.assertFalse(call["trust_remote_code"])
        self.assertTrue(call["use_safetensors"])
        self.assertTrue(call["output_loading_info"])

    def test_proprio_rotation_rejects_zero_or_collinear_vectors(self):
        proprio = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0.5] * 2, dtype=np.float32)
        smoke.check_proprio(proprio, np)
        for invalid in (np.zeros(6), np.ones(6)):
            bad = proprio.copy()
            bad[3:9] = invalid
            with self.assertRaisesRegex(RuntimeError, "rotation"):
                smoke.check_proprio(bad, np)

    def test_action_shape_finiteness_range_and_adapter_conversion(self):
        raw = np.zeros((1, 30, 20), dtype=np.float32)
        raw[0, :, 9] = 0.25
        raw[0, :, 19] = 0.75
        actions = [{
            "left_ee_pose": [0, 0, 0, 1, 0, 0, 0], "right_ee_pose": [0, 0, 0, 1, 0, 0, 0],
            "left_ee_joint_state": [0.25], "right_ee_joint_state": [0.75],
        } for _ in range(30)]
        convert = Mock(return_value=actions)
        _, stats = smoke.check_actions(raw, convert, np)
        self.assertEqual(stats["gripper_channels"]["19"], {"min": 0.75, "max": 0.75})
        with self.assertRaisesRegex(RuntimeError, "shape"):
            smoke.check_actions(raw[0], convert, np)
        raw[0, 0, 9] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            smoke.check_actions(raw, convert, np)
        raw[0, 0, 9] = 1.01
        with self.assertRaisesRegex(RuntimeError, "gripper"):
            smoke.check_actions(raw, convert, np)
        raw[0, 0, 9] = 0.25
        actions[0]["right_ee_joint_state"] = [1]
        with self.assertRaisesRegex(RuntimeError, "conversion"):
            smoke.check_actions(raw, convert, np)

    def test_phase_synchronizes_and_resets_peak_before_execution(self):
        order = Mock()
        torch = Mock()
        order.attach_mock(torch.cuda, "cuda")
        torch.cuda.max_memory_allocated.return_value = 100
        torch.cuda.max_memory_reserved.return_value = 200
        with patch.object(smoke, "rss_bytes", return_value=300), patch.object(
            smoke, "compute_processes", return_value={smoke.os.getpid(): 55}
        ):
            output, metrics = smoke.measure_phase(torch, "cuda:0", GPU_UUID, order.operation)
        self.assertIs(output, order.operation.return_value)
        self.assertEqual([call[0] for call in order.mock_calls[:4]],
                         ["cuda.synchronize", "cuda.reset_peak_memory_stats", "operation", "cuda.synchronize"])
        self.assertEqual(metrics["gpu_process_memory_mib"], 55)
        self.assertEqual(metrics["cpu_peak_rss_bytes"], 300)

    def test_dry_run_hashes_local_files_without_creating_artifacts_or_using_gpu(self):
        scratch = smoke.CODE_ROOT / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            workspace = Path(tmp).resolve()
            model = workspace / "models" / "X-VLA-Pt"
            model.mkdir(parents=True)
            payload = b"synthetic checkpoint"
            (model / "model.safetensors").write_bytes(payload)
            manifest = workspace / "manifest.json"
            config = json.loads(smoke.CONFIG_PATH.read_text(encoding="utf-8"))
            manifest.write_text(json.dumps({
                "repo_id": "owner/model", "revision": config["model_revision"],
                "files": [{"name": "model.safetensors", "size": len(payload),
                           "sha256": hashlib.sha256(payload).hexdigest()}],
                "config_checks": {},
            }), encoding="utf-8")
            before = sorted(workspace.rglob("*"))
            with patch.object(smoke, "CODE_ROOT", workspace / "code"), patch.object(smoke, "MANIFEST_PATH", manifest), \
                    patch.object(smoke, "check_environment"), patch.object(smoke, "verify_source"), \
                    patch.object(smoke, "run_experiment") as gpu_run, patch("builtins.print"):
                self.assertEqual(smoke.main(["--workspace", str(workspace), "--dry-run"]), 0)
                gpu_run.assert_not_called()
            self.assertEqual(sorted(workspace.rglob("*")), before)
