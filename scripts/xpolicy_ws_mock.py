"""Deterministic CPU fixtures and probes for the pinned policy protocol."""

import ast
import asyncio
import hashlib
from pathlib import Path
import socket
import threading
import time


HOST = "127.0.0.1"
ACTION_STEPS = 30
IMAGE_SIZE = 16
STATE_KEYS = {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"}
REPLAY_ID = "eval-01b-fixed-replay"
NO_MODEL_MODULES = ("torch", "isaacsim", "isaaclab", "curobo", "warp")


def official_action_converter(source: Path, np):
    """Load only the two verified pure NumPy functions from the fixed adapter."""
    path = source / "policy" / "X_VLA" / "model.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    names = {"action_chunk_to_ee_dict_list", "rotate6d_to_quat"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(functions) != len(names) or {node.name for node in functions} != names:
        raise RuntimeError("The pinned adapter action conversion functions are missing")
    namespace = {"np": np}
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["action_chunk_to_ee_dict_list"]


def raw_actions(env_idx: int, np):
    raw = np.zeros((ACTION_STEPS, 20), dtype=np.float32)
    offset = np.arange(ACTION_STEPS, dtype=np.float32) * np.float32(0.001)
    raw[:, :3] = (0.30 + 0.01 * env_idx, 0.25, 0.45)
    raw[:, 0] += offset
    raw[:, 3:9] = (1, 0, 0, 1, 0, 0)
    raw[:, 9] = 0.25
    raw[:, 10:13] = (0.40 + 0.01 * env_idx, -0.25, 0.45)
    raw[:, 10] += offset
    raw[:, 13:19] = (0, -1, 1, 0, 0, 0)
    raw[:, 19] = 0.75
    return raw


def make_observation(env_idx: int, np, encode_image=None):
    rgb = np.empty((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    rgb[:] = (200 - env_idx, 32 + env_idx, 18)
    right_rotation = [2**-0.5, 0, 0, 2**-0.5]
    state = {
        "left_ee_pose": np.array([0.30 + 0.01 * env_idx, 0.25, 0.45, 1, 0, 0, 0], dtype=np.float32),
        "right_ee_pose": np.array([0.40 + 0.01 * env_idx, -0.25, 0.45, *right_rotation], dtype=np.float32),
        "left_arm_joint_state": np.zeros(6, dtype=np.float32),
        "right_arm_joint_state": np.zeros(6, dtype=np.float32),
        "left_ee_joint_state": np.array([0.25], dtype=np.float32),
        "right_ee_joint_state": np.array([0.75], dtype=np.float32),
    }
    color = rgb if encode_image is None else encode_image(rgb, quality=100)
    return {
        "env_idx": env_idx, "data_format_version": "v1.0",
        "vision": {"cam_high": {"color": color, "shape": list(rgb.shape)}},
        "state": state, "action": {k: v.copy() for k, v in state.items() if k.endswith("joint_state")},
        "instruction": f"Move both grippers toward the center for sample {env_idx}.",
        "extra_info": {"detailed_instruction": "Keep both grippers level throughout the mock trial."},
        "additional_info": {"frequency": 30},
    }


class MockPolicy:
    def __init__(self, np, converter, digest):
        self._np = np
        self._converter = converter
        self._digest = digest
        self._indices = []
        self.calls = []
        self.observations = []
        self.emissions = []

    def prepare_case(self, case_meta):
        self.calls.append("prepare_case")
        return {"action_case_id": case_meta["action_case_id"], "label": case_meta.get("label")}

    def reset(self):
        self.calls.append("reset")
        self._indices = []

    def _read_observation(self, obs):
        env_idx = obs["env_idx"]
        if type(env_idx) is not int or env_idx not in {0, 1, 2, 7}:
            raise ValueError("Unexpected synthetic environment index")
        expected = make_observation(env_idx, self._np)
        for name in ("instruction", "extra_info", "data_format_version", "additional_info"):
            if obs.get(name) != expected[name]:
                raise ValueError(f"Observation lost or altered {name}")
        for section in ("state", "action"):
            received = obs[section]
            if set(received) != set(expected[section]):
                raise ValueError(f"Observation changed the {section} fields")
            for key, value in received.items():
                if (not isinstance(value, self._np.ndarray) or value.dtype != self._np.float32
                        or not self._np.array_equal(value, expected[section][key])):
                    raise ValueError(f"Observation changed {section}.{key}")
        camera = obs["vision"]["cam_high"]
        rgb = camera["color"]
        original = expected["vision"]["cam_high"]["color"]
        if (not isinstance(rgb, self._np.ndarray) or rgb.dtype != self._np.uint8 or rgb.shape != original.shape
                or camera["shape"] != list(original.shape)):
            raise ValueError("Observation changed RGB shape or dtype")
        error = int(self._np.max(self._np.abs(rgb.astype(self._np.int16) - original)))
        if error > 4:
            raise ValueError(f"Observation RGB channels or pixel values changed (max error {error})")
        self.observations.append({"env_idx": env_idx, "rgb_max_abs_error": error})
        return env_idx

    def update_obs(self, obs):
        self.calls.append("update_obs")
        self._indices = [self._read_observation(obs)]
        return {"env_indices": self._indices}

    def update_obs_batch(self, obs_list):
        self.calls.append("update_obs_batch")
        if not isinstance(obs_list, list) or not 1 <= len(obs_list) <= 2:
            raise ValueError("Expected one or two synthetic observations")
        self._indices = [self._read_observation(obs) for obs in obs_list]
        return {"env_indices": self._indices}

    def get_action(self):
        self.calls.append("get_action")
        if len(self._indices) != 1:
            raise ValueError("Expected one observed environment")
        result = self._converter(raw_actions(self._indices[0], self._np))
        self.emissions.append({"method": "get_action", "env_indices": self._indices, "sha256": self._digest(result)})
        return result

    def get_action_batch(self, env_idx_list):
        self.calls.append("get_action_batch")
        if (not isinstance(env_idx_list, list) or not 1 <= len(env_idx_list) <= 2
                or len(set(env_idx_list)) != len(env_idx_list) or any(i not in self._indices for i in env_idx_list)):
            raise ValueError("Batch contains an unobserved or duplicate environment")
        result = [self._converter(raw_actions(i, self._np)) for i in env_idx_list]
        self.emissions.append({"method": "get_action_batch", "env_indices": env_idx_list, "sha256": self._digest(result)})
        return result

    def on_trial_end(self, result):
        self.calls.append("trial_end")
        return {"trial_id": result["trial_id"], "mock_complete": result.get("mock_complete")}


def action_digest(payload, encode_frame) -> str:
    return hashlib.sha256(encode_frame({"result": payload})).hexdigest()


def validate_chunk(chunk, env_idx: int, np) -> None:
    if not isinstance(chunk, list) or len(chunk) != ACTION_STEPS:
        raise RuntimeError("Expected 30 official end-effector action dictionaries")
    raw = raw_actions(env_idx, np)
    for index, action in enumerate(chunk):
        if not isinstance(action, dict) or set(action) != STATE_KEYS:
            raise RuntimeError("Unexpected left/right end-effector action fields")
        for side, offset, quaternion in (("left", 0, [1, 0, 0, 0]),
                                         ("right", 10, [2**-0.5, 0, 0, 2**-0.5])):
            pose = action[f"{side}_ee_pose"]
            grip = action[f"{side}_ee_joint_state"]
            if (not isinstance(pose, np.ndarray) or pose.shape != (7,) or pose.dtype != np.float32
                    or not isinstance(grip, np.ndarray) or grip.shape != (1,) or grip.dtype != np.float32
                    or not np.isfinite(pose).all() or not np.isfinite(grip).all()):
                raise RuntimeError("Unexpected pose or gripper array shape, type or value")
            np.testing.assert_array_equal(pose[:3], raw[index, offset:offset + 3])
            np.testing.assert_allclose(pose[3:], quaternion, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(grip, raw[index, offset + 9:offset + 10])


def check_client_timeout(factory) -> dict:
    # This test owns an ephemeral loopback listener that never answers the
    # opening handshake. No policy service, public endpoint or occupied port is used.
    before = {t.ident for t in threading.enumerate() if t.name == "ws-model-client"}
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as stalled:
        stalled.bind((HOST, 0))
        stalled.listen(1)
        port = stalled.getsockname()[1]
        start = time.monotonic()
        try:
            client = factory(f"ws://{HOST}:{port}", timeout=0.35, attempts=1)
        except ConnectionError as exc:
            cause = exc.__cause__
            cause_type = type(cause)
            # asyncio.TimeoutError is distinct from the builtin on Python 3.10.
            if not isinstance(cause, (TimeoutError, asyncio.TimeoutError)):
                wrapper = type(exc)
                chain = f"{wrapper.__module__}.{wrapper.__qualname__}"
                if cause is None:
                    chain += " with no explicit cause"
                else:
                    chain += f" from {cause_type.__module__}.{cause_type.__qualname__}"
                raise RuntimeError(
                    f"Official client failed for a reason other than an opening timeout ({chain})"
                ) from exc
        else:
            client.close()
            raise RuntimeError("Stalled listener unexpectedly completed a WebSocket handshake")
        elapsed = time.monotonic() - start
    after = {t.ident for t in threading.enumerate() if t.name == "ws-model-client"}
    if after != before or elapsed > 5 or not listener_closed(port):
        raise RuntimeError("Timeout probe did not clean up its listener or client thread")
    return {
        "elapsed_seconds": elapsed, "cause": cause_type.__qualname__, "cause_module": cause_type.__module__,
        "listener_closed": True, "client_thread_released": True,
    }


def listener_closed(port: int) -> bool:
    # Rebind without listening. Windows can silently drop a connect probe
    # even after release, while exclusive binding detects a live listener.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        option = getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR)
        probe.setsockopt(socket.SOL_SOCKET, option, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            return False
    return True


async def abort_connection(protocol) -> int:
    ws, recv_task = protocol._ws, protocol._recv_task
    if ws is None or recv_task is None:
        raise RuntimeError("Cannot abort a disconnected test client")
    ws.transport.abort()
    await asyncio.wait_for(ws.wait_closed(), timeout=2)
    await asyncio.wait_for(asyncio.shield(recv_task), timeout=2)
    if protocol._ws is not None or ws.close_code != 1006:
        raise RuntimeError("Client did not observe the expected abnormal disconnect")
    return ws.close_code


def run_client_suite(url: str) -> dict:
    import numpy as np
    from client_server.ws.model_client import WsModelClient
    from client_server.ws.protocol.codec import encode_frame
    from client_server.ws.protocol.exceptions import ErrorCode, WsError
    from client_server.ws.protocol.messages import MessageType
    from XPolicyLab.utils.process_data import encode_image_bit

    def factory(endpoint, timeout=1.5, attempts=3):
        return WsModelClient(
            url=endpoint, evaluation_id="eval-01b", trial_id="single-trial", action_case_id="single",
            repeat_index=0, ws_ping_interval_s=None, ws_ping_timeout_s=None, connect_timeout_s=timeout,
            handshake_timeout_s=1.5, request_timeout_s=2, max_connect_attempts=attempts,
            connect_retry_delay_s=0.05, max_connect_seconds=3, close_timeout_s=0.8,
        )

    timeout_result = check_client_timeout(factory)
    receipts = []

    def record(method, env_ids, result):
        chunks = [result] if method == "get_action" else result
        if not isinstance(chunks, list) or len(chunks) != len(env_ids):
            raise RuntimeError("Batch response length differs from requested active indices")
        for env_idx, chunk in zip(env_ids, chunks):
            validate_chunk(chunk, env_idx, np)
        value = action_digest(result, encode_frame)
        receipts.append({"method": method, "env_indices": env_ids, "sha256": value})
        return value

    def expect_invalid(operation):
        try:
            operation()
        except WsError as exc:
            if exc.code is ErrorCode.INVALID_FRAME:
                return exc.code.value
            raise
        raise RuntimeError("An invalid request unexpectedly succeeded")

    with factory(url) as client:
        instance = client._client._server_instance_id
        if not instance:
            raise RuntimeError("Official HELLO did not bind a server instance")
        if client.call("prepare_case", obs={"label": "single fixture"}) != {
            "action_case_id": "single", "label": "single fixture",
        }:
            raise RuntimeError("Single prepare_case acknowledgment changed")
        client.call("reset")
        client.call("reset")
        if client.call("update_obs", obs=make_observation(0, np)) != {"env_indices": [0]}:
            raise RuntimeError("Single observation acknowledgment changed")
        record("get_action", [0], client.call("get_action"))
        client.call("update_obs", obs=make_observation(0, np, encode_image_bit))
        if client.call("trial_end", obs={"mock_complete": True}) != {"trial_id": "single-trial", "mock_complete": True}:
            raise RuntimeError("Single trial_end acknowledgment changed")

        client.trial_id, client.action_case_id, client.repeat_index = "batch-trial", "batch", 1
        if client.call("prepare_case", obs={"label": "batch fixture"}) != {
            "action_case_id": "batch", "label": "batch fixture",
        }:
            raise RuntimeError("Batch prepare_case acknowledgment changed")
        client.call("reset")
        client.call("reset")
        initial = [make_observation(7, np), make_observation(2, np, encode_image_bit)]
        if client.call("update_obs_batch", obs=initial) != {"env_indices": [7, 2]}:
            raise RuntimeError("Batched observations changed order")
        record("get_action_batch", [7, 2], client.call("get_action_batch", obs=[7, 2]))
        client.call("update_obs_batch", obs=[make_observation(2, np)])
        record("get_action_batch", [2], client.call("get_action_batch", obs=[2]))
        missing_observation = expect_invalid(lambda: client.call("update_obs"))

        def replay(indices):
            return client._run(client._client.request(
                MessageType.CALL, {"func_name": "get_action_batch", "obs": indices},
                action_case_id=client.action_case_id, trial_id=client.trial_id, repeat_index=client.repeat_index,
                step=7, _request_id=REPLAY_ID,
            ))

        first = replay([2])
        replay_hash = record("get_action_batch", [2], first.payload["result"])
        duplicate = replay([2])
        conflict = expect_invalid(lambda: replay([7]))
        close_code = client._run(abort_connection(client._client))
        reconnected = replay([2])
        for reply in (duplicate, reconnected):
            if reply.request_id != REPLAY_ID or encode_frame(reply.payload) != encode_frame(first.payload):
                raise RuntimeError("Official replay did not return the same action payload")
        if client._client._server_instance_id != instance:
            raise RuntimeError("Reconnect did not retain the original server instance")
        if client.call("trial_end", obs={"mock_complete": True}) != {"trial_id": "batch-trial", "mock_complete": True}:
            raise RuntimeError("Batch trial_end acknowledgment changed")
    if client._loop_thread.is_alive():
        raise RuntimeError("Official client retained a loop thread after close")

    return {
        "action_receipts": receipts, "connection_timeout": timeout_result,
        "missing_obs_error": missing_observation, "conflicting_request_id_error": conflict,
        "abnormal_disconnect_code": close_code, "same_server_reconnect": True,
        "duplicate_payload_sha256": replay_hash, "client_closed": True,
    }
