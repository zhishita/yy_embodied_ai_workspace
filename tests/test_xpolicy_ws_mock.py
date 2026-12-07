import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import xpolicy_ws_mock as mock
from scripts import check_xpolicylab_ws as check


class MockPolicyTest(unittest.TestCase):
    def test_raw_ee6d_positions_rotations_and_grippers(self):
        raw = mock.raw_actions(7, np)
        self.assertEqual(raw.shape, (30, 20))
        self.assertEqual(raw.dtype, np.float32)
        np.testing.assert_array_equal(raw[0, 3:9], [1, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(raw[0, 13:19], [0, -1, 1, 0, 0, 0])
        self.assertTrue(np.all(np.diff(raw[:, 0]) > 0))

    def test_mock_preserves_batch_index_order_and_clears_on_reset(self):
        convert = Mock(side_effect=lambda raw: float(raw[0, 0]))
        policy = mock.MockPolicy(np, convert, repr)
        policy.prepare_case({"action_case_id": "batch"})
        policy.reset()
        policy.update_obs_batch([mock.make_observation(i, np) for i in (7, 2)])
        result = policy.get_action_batch([7, 2])
        self.assertEqual(result, [convert.side_effect(mock.raw_actions(i, np)) for i in (7, 2)])
        self.assertEqual(policy.emissions[-1]["env_indices"], [7, 2])
        policy.reset()
        with self.assertRaisesRegex(ValueError, "observed"):
            policy.get_action_batch([2])

    def test_observation_verifies_rgb_and_robot_fields(self):
        policy = mock.MockPolicy(np, Mock(), repr)
        obs = mock.make_observation(1, np)
        policy.update_obs(obs)
        self.assertEqual(policy.observations[-1]["rgb_max_abs_error"], 0)
        obs["vision"]["cam_high"]["color"] = obs["vision"]["cam_high"]["color"][..., ::-1]
        with self.assertRaisesRegex(ValueError, "RGB"):
            policy.update_obs(obs)

    def test_endpoint_rejects_non_loopback_or_public_port_specifications(self):
        for url in ("ws://0.0.0.0:18", "ws://localhost:18", "ws://127.0.0.1:0",
                    "https://127.0.0.1:18", "ws://127.0.0.1:18/path"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                check.loopback_port(url)
        self.assertEqual(check.loopback_port("ws://127.0.0.1:49302"), 49302)

    def test_child_environment_has_no_gpu_or_proxy(self):
        env = check.worker_environment(Path("/cache"), Path("/tmp"), {
            "HTTPS_PROXY": "dummy", "http_proxy": "dummy", "HF_TOKEN": "dummy",
            "CUDA_VISIBLE_DEVICES": "0", "GIT_DIR": "dummy",
        })
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["no_proxy"], "127.0.0.1")
        self.assertNotIn("HTTPS_PROXY", env)
        self.assertNotIn("http_proxy", env)
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("GIT_DIR", env)

    def test_worker_identity_accepts_only_a_direct_worker_or_windows_launcher_child(self):
        ready = {"pid": 200, "parent_pid": 100, "url": "ws://127.0.0.1:49302"}
        with patch.object(check.os, "name", "posix"):
            self.assertTrue(check.owned_worker(ready, 200))
            self.assertFalse(check.owned_worker(ready, 100))
        with patch.object(check.os, "name", "nt"):
            self.assertTrue(check.owned_worker(ready, 100))
            self.assertFalse(check.owned_worker(ready, 300))

    def run_timeout_probe(self, cause):
        def factory(*_args, **_kwargs):
            raise ConnectionError("opening connection failed") from cause

        with patch.object(mock.socket, "socket") as socket_factory, patch.object(
            mock, "listener_closed", return_value=True
        ):
            socket_factory.return_value.__enter__.return_value.getsockname.return_value = (mock.HOST, 49302)
            return mock.check_client_timeout(factory)

    def test_opening_timeout_records_the_actual_exception_on_supported_pythons(self):
        asyncio_type = asyncio.TimeoutError
        if sys.version_info[:2] == (3, 10):
            self.assertIsNot(asyncio_type, TimeoutError)
        else:
            self.assertIs(asyncio_type, TimeoutError)
        for origin, timeout in (("socket", TimeoutError()), ("asyncio", asyncio_type())):
            with self.subTest(origin=origin):
                result = self.run_timeout_probe(timeout)
                self.assertEqual(result["cause"], type(timeout).__qualname__)
                self.assertEqual(result["cause_module"], type(timeout).__module__)
                self.assertTrue(result["listener_closed"])
                self.assertTrue(result["client_thread_released"])

    def test_non_timeout_remains_a_failure_with_qualified_exception_diagnostics(self):
        for cause, expected in (
            (ConnectionRefusedError("TimeoutError"), "builtins.ConnectionRefusedError"),
            (None, "no explicit cause"),
        ):
            with self.subTest(cause=cause):
                with self.assertRaisesRegex(RuntimeError, "other than an opening timeout") as raised:
                    self.run_timeout_probe(cause)
                self.assertIn("builtins.ConnectionError", str(raised.exception))
                self.assertIn(expected, str(raised.exception))
                self.assertIs(raised.exception.__cause__.__cause__, cause)
