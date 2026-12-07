import os
from pathlib import Path
import pickle
import random
import signal
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import check_xvla_policy_ws as entry
from scripts import eval_xvla_policy as policy
from scripts import run_xvla_smoke as smoke


class RealPolicyEntryTest(unittest.TestCase):
    def setUp(self):
        scratch = entry.CODE_ROOT / "tmp"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()

    def test_shared_deploy_input_and_raw_rgb(self):
        _, config = entry.read_configs()
        observation = policy.make_observation(config, np)
        color = observation["vision"]["cam_high"]["color"]
        np.testing.assert_array_equal(color, smoke.synthetic_rgb(224, np))
        self.assertEqual(observation["instruction"], config["instruction"])
        self.assertEqual(observation["env_idx"], 0)
        for key, values in config["state"].items():
            np.testing.assert_array_equal(observation["state"][key], np.asarray(values, dtype=np.float32))

    def test_offline_processor_loader(self):
        cls = Mock()
        smoke.load_processor(cls, Path("models/X-VLA-Pt"))
        self.assertEqual(cls.from_pretrained.call_args.kwargs, {
            "local_files_only": True, "trust_remote_code": False, "use_fast": True,
        })

    def test_network_audit_allows_only_numeric_ipv4_loopback(self):
        conn = Mock(family=socket.AF_INET)
        entry.loopback_audit("socket.bind", (conn, ("127.0.0.1", 0)))
        with self.assertRaises(PermissionError):
            entry.loopback_audit("socket.connect", (conn, ("0.0.0.0", 80)))
        with self.assertRaises(PermissionError):
            entry.loopback_audit("socket.getaddrinfo", ("example.invalid", 443))

    def test_only_one_preprocessed_environment_and_one_action_chunk(self):
        raw = np.zeros((30, 20), dtype=np.float32)
        raw[:, 9] = 0.3
        raw[:, 19] = 0.8
        actions = [{
            "left_ee_pose": np.asarray([0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
            "right_ee_pose": np.asarray([0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
            "left_ee_joint_state": raw[i, 9:10].copy(),
            "right_ee_joint_state": raw[i, 19:20].copy(),
        } for i in range(30)]
        arrays = policy.action_arrays(actions, np)
        self.assertEqual(arrays["left_ee_pose"].shape, (30, 7))
        self.assertEqual(policy.check_parity(raw, raw.copy(), arrays, arrays, np)["raw_max_abs_error"], 0.0)
        altered = raw.copy()
        altered[0, 0] = 0.1
        with self.assertRaisesRegex(RuntimeError, "raw"):
            policy.check_parity(raw, altered, arrays, arrays, np)
        action = actions[0]
        action["right_ee_joint_state"] = np.asarray([1.5], dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, "gripper"):
            policy.action_arrays(actions, np)

    def test_worker_gpu_is_not_inherited_by_client_and_cannot_widen_mask(self):
        gpu = "GPU-00000000-0000-0000-0000-000000000001"
        with self.assertRaises(ValueError):
            entry.worker_env("server", Path("cache"), Path("tmp"), gpu, {"CUDA_VISIBLE_DEVICES": ""})
        client = entry.worker_env("client", Path("cache"), Path("tmp"), gpu, {"CUDA_VISIBLE_DEVICES": gpu})
        server = entry.worker_env("server", Path("cache"), Path("tmp"), gpu, {"CUDA_VISIBLE_DEVICES": gpu})
        self.assertEqual(client["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(server["CUDA_VISIBLE_DEVICES"], gpu)
        self.assertEqual(server["HF_HUB_OFFLINE"], "1")
        self.assertEqual(server["TRITON_CACHE_DIR"], str(Path("cache/triton")))
        self.assertEqual(server["OMP_NUM_THREADS"], "2")

    def test_run_requires_explicit_uuid_before_checking_workspace(self):
        with patch.object(entry, "workspace_paths") as paths, patch.object(entry.sys, "stderr"):
            self.assertEqual(entry.main(["--run", "--workspace", "unused"]), 1)
        paths.assert_not_called()

    def test_workspace_paths_reject_alias_and_runtime_inside_code(self):
        code = self.directory / "code"
        code.mkdir()
        with patch.object(entry, "CODE_ROOT", code):
            paths = entry.workspace_paths(self.directory)
            self.assertEqual(paths["source"], self.directory / "repos" / "XPolicyLab")
            self.assertEqual(paths["model"], self.directory / "models" / "X-VLA-Pt")
            with self.assertRaisesRegex(ValueError, "separate"):
                entry.workspace_paths(code)
            with self.assertRaisesRegex(RuntimeError, "link"):
                entry.workspace_paths(code / "..")

    def test_dry_run_checks_fixed_sources_and_weights_without_workers_or_gpu(self):
        code = self.directory / "code"
        with (patch.object(entry, "CODE_ROOT", code), patch.object(smoke, "check_environment") as environment,
              patch.object(entry.ws, "verify_source") as source, patch.object(entry, "verify_files") as weights,
              patch.object(smoke, "gpu_status") as gpu, patch.object(entry.ws, "launch") as launch,
              patch("builtins.print")):
            self.assertEqual(entry.main(["--dry-run", "--workspace", str(self.directory)]), 0)
        environment.assert_called_once_with(self.directory / "envs" / "xvla")
        self.assertEqual(source.call_args.args[:2], (self.directory / "repos" / "XPolicyLab", entry.XPOLICYLAB))
        self.assertIn(f"{smoke.MODELS}/modeling_xvla.py", source.call_args.kwargs["additional_files"])
        self.assertEqual(weights.call_args.args[1], self.directory / "models" / "X-VLA-Pt")
        gpu.assert_not_called()
        launch.assert_not_called()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_adapter_delegates_to_official_entry_points_with_offline_loaders_and_fixed_rng(self):
        _, config = entry.read_configs()
        observation = policy.make_observation(config, np)
        processor_calls = []

        def tensor(value):
            result = Mock(device="fixture", dtype=value.dtype, shape=value.shape)
            result.detach.return_value = result.cpu.return_value = result
            result.numpy.return_value = value
            return result

        def fake_processor(*, images, language_instruction):
            processor_calls.append((images[0].shape, language_instruction))
            return {key: tensor(value) for key, value in {
                "input_ids": np.zeros((1, 50), dtype=np.int64),
                "image_input": np.zeros((1, 3, 3, 224, 224), dtype=np.float32),
                "image_mask": np.asarray([[True, False, False]]),
            }.items()}

        class FakeOfficialAdapter:
            def __init__(self, cfg):
                self.cfg = cfg
                self.processor = self._load_processor(cfg)
                self.model = self._load_model(cfg)

            def update_obs_batch(self, items):
                self.encoded = {"prompt": items[0]["instruction"], "images": [items[0]["vision"]["cam_high"]["color"]],
                                "proprio": np.tile(np.asarray([0, 0, 0, 1, 0, 0, 1, 0, 0, 0.5], dtype=np.float32), 2)}

            def infer(self, item, steps):
                inputs = self.processor(images=item["images"], language_instruction=item["prompt"])
                result = self.model.generate_actions(steps=steps, **inputs, proprio=tensor(item["proprio"][None, :]),
                                                     domain_id=tensor(np.asarray([0], dtype=np.int64)))
                return result.numpy()[0].astype(np.float32)

            def get_action_batch(self, _ids):
                return self.infer(self.encoded, 10)

        fake_model = Mock()
        fake_cls = Mock()
        fake_cls.from_pretrained.return_value = (fake_model, {key: [] for key in smoke.LOADING_FIELDS})
        fake_processor_cls = Mock()
        fake_processor_cls.from_pretrained.return_value = fake_processor
        fake_weights = Mock(dtype="torch.float32", device="fixture", _version=0, **{"numel.return_value": 1})
        fake_model.to.return_value = fake_model.eval.return_value = fake_model
        fake_model.parameters.return_value = [fake_weights]
        fake_model.named_parameters.return_value = [("weight", fake_weights)]
        fake_model.named_buffers.return_value = []
        fake_model.modules.return_value = [SimpleNamespace(training=False)]
        fake_model.generate_actions.side_effect = lambda **_: tensor(np.full(
            (1, 30, 20), (random.random() + np.random.random()) / 2, dtype=np.float32,
        ))
        torch = Mock(float32=np.dtype("float32"))
        torch.get_rng_state.return_value = tensor(np.asarray([1, 2], dtype=np.uint8))
        torch.cuda.get_rng_state.return_value = tensor(np.asarray([3, 4], dtype=np.uint8))
        adapter = SimpleNamespace(Model=FakeOfficialAdapter, XVLA=fake_cls, XVLAProcessor=fake_processor_cls)
        report = {"inference": {}}
        with patch.object(smoke, "measure_phase", side_effect=lambda *args: (args[-1](), {})):
            model = policy.build_policy(adapter, self.directory, config, torch, np, "fixture", "unused",
                                        self.directory, report, pickle.dumps)
            model.update_obs_batch([observation])
            direct = model.get_action_batch([0])
            with self.assertRaisesRegex(RuntimeError, "two fixed stages"):
                model.get_action_batch([0])
            with self.assertRaisesRegex(ValueError, "environment 0"):
                model.get_action_batch([1])
            with self.assertRaisesRegex(ValueError, "environment 0"):
                model.update_obs_batch([observation, observation])
            model.phase = "websocket"
            model.update_obs_batch([observation])
            fake_weights._version = 1
            with self.assertRaisesRegex(RuntimeError, "original model state"):
                model.get_action_batch([0])
            fake_weights._version = 0
            network = model.get_action_batch([0])
            fake_model.generate_actions = Mock(return_value=tensor(np.zeros((1, 30, 20), dtype=np.float16)))
            altered = policy.build_policy(adapter, self.directory, config, torch, np, "fixture", "unused",
                                          self.directory, {"inference": {}}, pickle.dumps)
            altered.update_obs_batch([observation])
            with self.assertRaisesRegex(RuntimeError, "in FP32 before conversion"):
                altered.get_action_batch([0])
        self.assertEqual(model.cfg, {"device": "cuda:0", "action_type": "ee", "domain_id": 0, "steps": 10})
        self.assertEqual(fake_cls.from_pretrained.call_args.args, (str(self.directory),))
        for option, value in {"local_files_only": True, "trust_remote_code": False, "use_safetensors": True,
                              "torch_dtype": np.dtype("float32"), "output_loading_info": True}.items():
            self.assertEqual(fake_cls.from_pretrained.call_args.kwargs[option], value)
        self.assertEqual(fake_processor_cls.from_pretrained.call_count, 2)
        self.assertEqual(processor_calls, [((224, 224, 3), config["instruction"])] * 3)
        self.assertEqual([call.args for call in torch.manual_seed.call_args_list], [(2026,)] * 3)
        np.testing.assert_array_equal(direct, network)
        np.testing.assert_array_equal(np.load(self.directory / "websocket-raw.npy"), network[np.newaxis])
        self.assertEqual(report["inference"]["direct"]["preprocessing_sha256"],
                         report["inference"]["websocket"]["preprocessing_sha256"])
        self.assertEqual(report["inference"]["direct"]["rng_sha256"], report["inference"]["websocket"]["rng_sha256"])

    def test_protocol_sequence_rejects_duplicate_or_out_of_order_calls(self):
        class FixtureServer:
            async def process_frame(self, _frame):
                return SimpleNamespace(payload={"result": "fixture", "latency_ms": 10})

        def frame(kind, call=None):
            return SimpleNamespace(message_type=SimpleNamespace(value=kind), payload={"func_name": call},
                                   evaluation_id="probe")

        async def check():
            accepted = entry.bounded_server(FixtureServer, "probe")()
            for kind, call in entry.SEQUENCE:
                self.assertIsNotNone(await accepted.process_frame(frame(kind, call)))
            self.assertEqual(accepted.actions, "fixture")
            self.assertEqual(accepted.model_call_seconds, 0.01)
            self.assertIsNone(await accepted.process_frame(frame("call", "get_action")))
            self.assertTrue(accepted.rejected)
            wrong_order = entry.bounded_server(FixtureServer, "probe")()
            self.assertIsNone(await wrong_order.process_frame(frame("call", "get_action")))
            self.assertTrue(wrong_order.rejected)
            self.assertEqual(wrong_order.frames, ())

        with self.assertRaises(StopIteration):
            check().send(None)  # The fixture awaits no I/O and completes in one step.

    def test_mismatched_receipts_are_rejected(self):
        server = {"protocol_frames": 5,
                  "inference": {"websocket": {"action_sha256": "action", "observation_sha256": "input"}}}
        client = {"client_closed": True, "observation_sha256": "input", "action_sha256": "action"}
        entry.compare_receipts(server, client)
        with self.assertRaisesRegex(RuntimeError, "receipts differ"):
            entry.compare_receipts(server, client | {"action_sha256": "altered"})

    def test_host_memory_preflight_records_actual_value_and_enforces_12_gib(self):
        path = self.directory / "meminfo"
        minimum = 12 * 1024**3
        path.write_text(f"MemFree: 500 kB\nMemAvailable: {minimum // 1024} kB\n")
        report = {}
        entry.check_host_memory(report, path)
        self.assertEqual(report["host_memory_preflight"], {
            "available_bytes": minimum, "minimum_bytes": minimum, "status": "passed",
        })
        path.write_text(f"MemFree: {minimum // 1024} kB\nMemAvailable: {minimum // 1024 - 1} kB\n")
        with self.assertRaisesRegex(RuntimeError, "12 GiB"):
            entry.check_host_memory(report, path)
        self.assertEqual(report["host_memory_preflight"], {
            "available_bytes": minimum - 1024, "minimum_bytes": minimum, "status": "insufficient",
        })

    def test_host_memory_preflight_fails_closed_on_missing_or_invalid_data(self):
        path = self.directory / "meminfo"
        report = {}
        for content in (None, "MemFree: 123 kB\n", "MemAvailable: 543 MB\n", "MemAvailable: -1 kB\n"):
            with self.subTest(content=content):
                if content is not None:
                    path.write_text(content)
                with self.assertRaisesRegex(RuntimeError, "MemAvailable"):
                    entry.check_host_memory(report, path)
                self.assertIsNone(report["host_memory_preflight"]["available_bytes"])
                self.assertEqual(report["host_memory_preflight"]["status"], "unavailable")

    def test_policy_worker_records_memory_rejection_before_gpu_preflight(self):
        settings, config = entry.read_configs()
        path = self.directory / "meminfo"
        path.write_text("MemAvailable: 100 kB\n")
        gpu = "GPU-00000000-0000-0000-0000-000000000001"
        check_memory = entry.check_host_memory
        with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": gpu}), patch.object(entry, "preflight", return_value={}),
              patch.object(entry, "check_host_memory", side_effect=lambda report: check_memory(report, path)),
              patch.object(smoke, "check_gpu_preflight") as gpu_preflight):
            with self.assertRaisesRegex(RuntimeError, "12 GiB"):
                entry.serve_policy(self.directory, {}, settings, config, {"gpu_uuid": gpu}).send(None)
        gpu_preflight.assert_not_called()
        report = entry.read_json(self.directory / "server.json")
        self.assertEqual(report["phase"], "host_memory_preflight")
        self.assertEqual(report["host_memory_preflight"]["available_bytes"], 100 * 1024)
        self.assertEqual(report["host_memory_preflight"]["status"], "insufficient")

    def test_cleanup_escalates_only_via_the_owned_process_handle(self):
        expired = subprocess.TimeoutExpired("fixture", 1)
        worker = Mock(pid=17)
        worker.poll.return_value = None
        worker.wait.side_effect = [expired, expired, -9]
        info = entry.ws.stop_worker(worker, 1)
        self.assertEqual(info, {"pid": 17, "return_code": -9, "cleanup": "kill"})
        worker.terminate.assert_called_once_with()
        worker.kill.assert_called_once_with()
        self.assertEqual(worker.wait.call_count, 3)

    def test_group_cleanup_does_not_claim_release_if_helpers_are_unconfirmed(self):
        worker = Mock(pid=17, returncode=None)
        report = {}
        with (patch.object(entry.ws.os, "killpg", create=True) as kill,
              patch.object(entry.ws.signal, "SIGKILL", 9, create=True),
              patch.object(entry.ws.os, "getpgid", return_value=17, create=True),
              patch.object(entry.ws.os, "getsid", return_value=17, create=True),
              patch.object(entry.ws, "worker_exit_code", return_value=0),
              patch.object(entry.ws, "session_has_live_helpers", return_value=True)):
            entry.ws.cleanup_workers(self.directory, None, worker, None, 0, report, own_groups=True)
        self.assertFalse(report["owned_processes_exited"])
        self.assertFalse(report["server_process"]["group_exited"])
        self.assertEqual(report["server_process"]["cleanup"], "deadline_exceeded")
        self.assertEqual([call.args for call in kill.call_args_list], [(17, signal.SIGTERM), (17, 9)])
        worker.terminate.assert_not_called()

    def test_helper_with_exited_main_thread_still_counts_if_other_threads_are_alive(self):
        helper = self.directory / "23"
        helper.mkdir()
        fields = ["Z", "1", "17", "17", *(["0"] * 13), "2"]
        stat = helper / "stat"
        with (patch.object(entry.ws, "Path", return_value=self.directory),
              patch.object(entry.ws.os, "getsid", return_value=17, create=True)):
            stat.write_text("23 (helper) " + " ".join(fields))
            self.assertTrue(entry.ws.session_has_live_helpers(17))
            fields[-1] = "1"
            stat.write_text("23 (helper) " + " ".join(fields))
            self.assertFalse(entry.ws.session_has_live_helpers(17))

    def test_startup_timeout_cleans_only_the_owned_worker_and_preserves_failure_report(self):
        output = self.directory / "output"
        output.mkdir()
        settings, _ = entry.read_configs()
        gpu = "GPU-00000000-0000-0000-0000-000000000001"
        child_code = ("from pathlib import Path\nimport sys, time\n"
                      "deadline = time.monotonic() + 10\n"
                      "while not Path(sys.argv[1]).exists() and time.monotonic() < deadline: time.sleep(.03)\n")
        code = [sys.executable, "-I", "-B", "-c", child_code]
        child = subprocess.Popen([*code, str(output / "stop.request")], start_new_session=sys.platform == "linux")
        unrelated = subprocess.Popen([*code, str(self.directory / "unrelated")])
        try:
            with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": gpu}), patch.object(entry.ws, "launch", return_value=child) as launch,
                  patch.object(entry.ws, "wait_ready", side_effect=TimeoutError("fixture timeout")), patch("builtins.print")):
                code = entry.supervise(self.directory, output, {"cache": self.directory / "cache", "temporary": self.directory / "tmp"},
                                       settings, gpu)
            self.assertEqual(code, 1)
            launch.assert_called_once()
            result = entry.read_json(output / "report.json")
            self.assertEqual(result["error"]["type"], "TimeoutError")
            self.assertEqual(result["status"], "failed")
            self.assertTrue(result["owned_processes_exited"])
            self.assertEqual(child.poll(), 0)
            self.assertIsNone(unrelated.poll())
        finally:
            for process in (child, unrelated):
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=5)
