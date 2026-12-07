"""Compare the pinned adapter's direct and WebSocket actions without changing their meaning."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import random
import time

from scripts import run_xvla_smoke as smoke


PHASES = ("direct", "websocket")
ATOL = 1e-5
RTOL = 1e-5
FIELDS = {"left_ee_pose": 7, "right_ee_pose": 7, "left_ee_joint_state": 1, "right_ee_joint_state": 1}


def make_observation(config: dict, np) -> dict:
    image = smoke.synthetic_rgb(config["image_size"], np)
    return {
        "env_idx": 0, "data_format_version": "v1.0", "instruction": config["instruction"],
        "state": {key: np.asarray(values, dtype=np.float32) for key, values in config["state"].items()},
        "vision": {"cam_high": {"color": image, "shape": list(image.shape)}},
    }


def digest(value, encode_frame) -> str:
    return sha256(encode_frame({"value": value})).hexdigest()


def action_arrays(actions, np) -> dict:
    if not isinstance(actions, list) or len(actions) != 30:
        raise RuntimeError("Expected 30 official action dictionaries")
    if any(not isinstance(step, dict) or set(step) != FIELDS.keys() for step in actions):
        raise RuntimeError("Unexpected official action fields")
    arrays = {}
    for name, width in FIELDS.items():
        values = [step[name] for step in actions]
        if any(not isinstance(value, np.ndarray) or value.dtype != np.float32 or value.shape != (width,)
               or not np.isfinite(value).all() for value in values):
            raise RuntimeError(f"Unexpected FP32 action tensor {name}")
        array = np.stack(values)
        if width == 1 and np.any((array < 0) | (array > 1)):
            raise RuntimeError("Official action gripper value is outside [0, 1]")
        if width == 7 and not np.allclose(np.linalg.norm(array[:, 3:], axis=1), 1, atol=ATOL, rtol=0):
            raise RuntimeError("Official action quaternion is not unit length")
        arrays[name] = array
    return arrays


def check_parity(direct_raw, ws_raw, direct_actions: dict, ws_actions: dict, np) -> dict:
    def compare(label, left, right):
        if left.shape != right.shape or not np.allclose(left, right, atol=ATOL, rtol=RTOL):
            raise RuntimeError(f"Direct and WebSocket {label} differ outside tolerance")
        return float(np.max(np.abs(left - right)))

    return {
        "atol": ATOL, "rtol": RTOL, "raw_max_abs_error": compare("raw actions", direct_raw, ws_raw),
        "converted_max_abs_error": {
            name: compare(name, direct_actions[name], ws_actions[name]) for name in FIELDS
        },
    }


def module_state(model) -> dict:
    if any(module.training for module in model.modules()):
        raise RuntimeError("Expected all model modules in evaluation mode")
    return {name: (id(tensor), tensor._version)
            for name, tensor in (*model.named_parameters(), *model.named_buffers())}


def build_policy(adapter, directory: Path, config: dict, torch, np, device, gpu: str, out: Path,
                 report: dict, encode_frame):
    expected_obs = digest(make_observation(config, np), encode_frame)

    class LocalPolicy(adapter.Model):
        def __init__(self):
            self.phase = "direct"
            self.raw_actions = {}
            self.converted_actions = {}
            self.observation_sha256 = None
            super().__init__({"device": "cuda:0", "action_type": "ee", "domain_id": 0, "steps": 10})
            self.model_state = module_state(self.model)

        def _load_processor(self, _model_cfg):
            report["phase"] = "processor_load"
            start = time.perf_counter()
            processor = smoke.load_processor(adapter.XVLAProcessor, directory)
            report["processor_load_seconds"] = time.perf_counter() - start
            return processor

        def _load_model(self, _model_cfg):
            report["phase"] = "model_load"
            model, metrics = smoke.measure_phase(
                torch, device, gpu, lambda: smoke.load_model(adapter.XVLA, directory, torch, device, report),
            )
            report["load"] = metrics
            smoke.check_parameters(model, device, report)
            generate_actions = model.generate_actions

            def capture_generation(*, steps, **inputs):
                if self.raw_actions.get(self.phase) is not None:
                    raise RuntimeError("Unexpected repeated generation in one phase")
                if any(tensor.device != device for tensor in inputs.values()):
                    raise RuntimeError("Generation inputs are outside the approved device")
                arrays = {name: tensor.detach().cpu().numpy().copy() for name, tensor in sorted(inputs.items())}
                expected_shape = (1, 3, 3, config["image_size"], config["image_size"])
                if (set(arrays) != {"input_ids", "image_input", "image_mask", "proprio", "domain_id"}
                        or arrays["image_input"].shape != expected_shape or arrays["image_input"].dtype != np.float32
                        or not np.isfinite(arrays["image_input"]).all()
                        or arrays["input_ids"].shape != (1, 50) or arrays["input_ids"].dtype != np.int64
                        or arrays["image_mask"].dtype != np.bool_ or arrays["image_mask"].tolist() != [[True, False, False]]
                        or arrays["proprio"].shape != (1, 20) or arrays["domain_id"].dtype != np.int64
                        or arrays["domain_id"].tolist() != [0] or steps != 10):
                    raise RuntimeError("Unexpected generation tensors or settings for the fixed RGB fixture")
                smoke.check_proprio(arrays["proprio"][0], np)
                evidence = report["inference"][self.phase]
                try:
                    result = generate_actions(steps=steps, **inputs)
                except Exception as exc:
                    evidence["generation_error"] = {
                        "type": type(exc).__name__, "module": type(exc).__module__, "message": str(exc),
                    }
                    raise
                evidence["raw_tensor"] = {"shape": list(result.shape), "dtype": str(result.dtype), "device": str(result.device)}
                if result.dtype != torch.float32 or result.device != device:
                    raise RuntimeError("Generation output must be on the approved device in FP32 before conversion")
                raw = result.detach().cpu().numpy().copy()
                self.raw_actions[self.phase] = raw
                if raw.shape != (1, 30, 20) or not np.isfinite(raw).all():
                    raise RuntimeError("Expected a finite raw (1, 30, 20) model action chunk")
                evidence.update(preprocessing_sha256=digest({"inputs": arrays, "steps": steps}, encode_frame),
                                raw_sha256=digest(raw, encode_frame), image_mask=arrays["image_mask"].tolist())
                return result

            model.generate_actions = capture_generation
            return model

        def reset(self):
            self.observation_sha256 = None
            return super().reset()

        def update_obs_batch(self, obs_list):
            if not isinstance(obs_list, list) or len(obs_list) != 1:
                raise ValueError("Expected exactly the fixed observation for environment 0")
            observed = digest(obs_list[0], encode_frame)
            if observed != expected_obs:
                raise ValueError("Expected exactly the fixed observation for environment 0")
            result = super().update_obs_batch(obs_list)
            self.observation_sha256 = observed
            return result

        def get_action(self, **kwargs):
            actions = super().get_action(**kwargs)
            self.converted_actions[self.phase] = deepcopy(actions)
            return actions

        def get_action_batch(self, env_idx_list=None, **kwargs):
            if kwargs or (env_idx_list is not None and (not isinstance(env_idx_list, list)
                                                       or len(env_idx_list) != 1
                                                       or type(env_idx_list[0]) is not int or env_idx_list[0] != 0)):
                raise ValueError("Only environment 0 is permitted")
            return super().get_action_batch(env_idx_list)

        def infer(self, observation, steps=None):
            if self.phase not in PHASES or self.phase in self.raw_actions or steps not in (None, 10):
                raise RuntimeError("Unexpected inference outside the two fixed stages")
            if self.observation_sha256 is None or module_state(self.model) != self.model_state:
                raise RuntimeError("Inference requires a fresh accepted observation and the original model state")
            smoke.check_proprio(observation["proprio"], np)
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            report["inference"][self.phase] = {
                "observation_sha256": self.observation_sha256,
                "rng_sha256": digest({"cpu": torch.get_rng_state().numpy(),
                                      "cuda": torch.cuda.get_rng_state(device).numpy()}, encode_frame),
            }
            official_infer = super().infer

            def operation():
                return official_infer(observation, steps=10)

            try:
                raw, metrics = smoke.measure_phase(torch, device, gpu, operation)
            finally:
                if self.phase in self.raw_actions:
                    np.save(out / f"{self.phase}-raw.npy", self.raw_actions[self.phase], allow_pickle=False)
            report["inference"][self.phase].update(metrics)
            if (self.phase not in self.raw_actions or raw.dtype != np.float32
                    or not np.array_equal(raw, self.raw_actions[self.phase][0])):
                raise RuntimeError("Official adapter modified the generation output before action conversion")
            if module_state(self.model) != self.model_state:
                raise RuntimeError("Inference modified the model parameters, buffers, or evaluation mode")
            return raw

    return LocalPolicy()


def record_actions(phase: str, actions, model, out: Path, report: dict, np, encode_frame) -> dict:
    raw = model.raw_actions[phase]
    arrays = action_arrays(actions, np)
    serialized, checks = smoke.check_actions(raw, lambda _: actions, np)
    smoke.write_json(out / f"{phase}-actions.json", serialized)
    report["inference"][phase].update(action_sha256=digest(actions, encode_frame), validation=checks)
    return arrays
