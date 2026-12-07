#!/usr/bin/env python3
"""Run the approved, single-GPU X-VLA direct/loopback comparison."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from uuid import uuid4


CODE_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(CODE_ROOT))

from scripts import check_xpolicylab_ws as ws
from scripts import eval_xvla_policy as probe
from scripts import run_xvla_smoke as smoke
from scripts.download_xvla_model import MANIFEST_PATH, check_download_tree, check_path, read_manifest, verify_files


CONFIG_PATH = CODE_ROOT / "configs" / "xvla" / "eval-01c-01.json"
REVISION = "c1c4a64a7e03ac5b95c468bf1578f3d03651b53b"
XPOLICYLAB = "e17e8b0934d193374a1aa16d90c9f0c64ca46d2e"
SEQUENCE = (("hello", None), ("reset", None), ("call", "update_obs"), ("call", "get_action"), ("close", None))
MINIMUM_HOST_MEMORY_BYTES = 12 * 1024**3


def read_json(path: Path) -> dict:
    check_path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_configs() -> tuple[dict, dict]:
    bounds = read_json(CONFIG_PATH)
    config = read_json(smoke.CONFIG_PATH)
    maxima = {
        "startup_timeout_seconds": 180, "request_timeout_seconds": 25, "client_timeout_seconds": 45,
        "overall_timeout_seconds": 240, "shutdown_timeout_seconds": 5,
    }
    if bounds.keys() != maxima.keys() or any(type(bounds[k]) is not int or not 1 <= bounds[k] <= v
                                           for k, v in maxima.items()):
        raise ValueError("Invalid communication time limits")
    fixed = {"xpolicylab_commit": XPOLICYLAB, "model_revision": REVISION, "dtype": "float32",
             "batch_size": 1, "domain_id": 0, "steps": 10, "seed": 2026, "image_size": 224,
             "minimum_free_gpu_mib": 8192, "cpu_threads": 2}
    if any(config[key] != value for key, value in fixed.items()):
        raise ValueError("The DEPLOY-01B fixture or resource constraints differ from the accepted baseline")
    return bounds, config


def workspace_paths(workspace: Path) -> dict:
    if not workspace.is_absolute() or workspace == Path(workspace.anchor) or not workspace.is_dir():
        raise ValueError("Supply the approved absolute workspace directory")
    check_path(workspace)
    relative = {
        "prefix": "envs/xvla", "source": "repos/XPolicyLab", "model": "models/X-VLA-Pt",
        "experiments": "experiments/EVAL-01C", "cache": "cache/xvla/eval-01c",
        "temporary": "tmp/xvla/eval-01c", "lock": "cache/xvla/smoke-inference",
    }
    paths = {name: workspace / value for name, value in relative.items()}
    for path in paths.values():
        check_path(path)
        if path.is_relative_to(CODE_ROOT) or CODE_ROOT.is_relative_to(path):
            raise ValueError("Keep code and workspace runtime directories separate")
    return paths


def preflight(paths: dict, report=print) -> dict[str, str]:
    versions = smoke.check_environment(paths["prefix"])
    ws.verify_source(paths["source"], XPOLICYLAB, time.monotonic() + 30,
                     additional_roots=("policy/X_VLA", "utils"),
                     additional_files=(*smoke.SOURCE_FILES, "model_template.py", "utils/checkpoint_resolver.py"),
                     reject_untracked_code=True)
    check_path(MANIFEST_PATH)
    manifest = read_manifest(MANIFEST_PATH)
    if manifest["repo_id"] != "2toINF/X-VLA-Pt" or manifest["revision"] != REVISION:
        raise RuntimeError("Unexpected model identity")
    verify_files(manifest, paths["model"], report)
    return versions


def check_host_memory(report: dict, meminfo: Path = Path("/proc/meminfo")) -> None:
    report["phase"] = "host_memory_preflight"
    result = {"available_bytes": None, "minimum_bytes": MINIMUM_HOST_MEMORY_BYTES, "status": "unavailable"}
    report["host_memory_preflight"] = result
    try:
        with meminfo.open(encoding="ascii") as lines:
            value, unit = next(line.partition(":")[2].split() for line in lines if line.startswith("MemAvailable:"))
        if unit != "kB" or not value.isdecimal():
            raise ValueError("Invalid MemAvailable field")
        available = int(value) * 1024
    except (OSError, ValueError, StopIteration) as exc:
        raise RuntimeError("Could not verify Linux MemAvailable before loading the model") from exc
    result["available_bytes"] = available
    result["status"] = "passed" if available >= MINIMUM_HOST_MEMORY_BYTES else "insufficient"
    if available < MINIMUM_HOST_MEMORY_BYTES:
        raise RuntimeError("Host MemAvailable is below the 12 GiB startup minimum")


def worker_env(role: str, cache: Path, tmp: Path, gpu: str, inherited) -> dict:
    env = ws.worker_environment(cache, tmp, {
        key: value for key, value in inherited.items() if not key.startswith(("CUDA_", "TRITON_"))
    })
    if role == "server":
        gpu = smoke.authorized_gpu(gpu, inherited.get("CUDA_VISIBLE_DEVICES"))
        threads = "2"
        env.update(dict.fromkeys(("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"), threads))
        env.update(CUDA_VISIBLE_DEVICES=gpu, NVIDIA_VISIBLE_DEVICES=gpu, NVIDIA_TF32_OVERRIDE="0",
                   HF_HUB_DISABLE_XET="1", HF_MODULES_CACHE=str(cache / "hf" / "modules"),
                   TRITON_CACHE_DIR=str(cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
                   TOKENIZERS_PARALLELISM="false")
    return env


def loopback_audit(event: str, args) -> None:
    if event in {"socket.connect", "socket.bind", "socket.sendto"}:
        sock, address = args
        if sock.family != socket.AF_INET or not isinstance(address, tuple) or address[0] != ws.HOST:
            raise PermissionError("Only the numeric IPv4 loopback is permitted by this experiment")
    if event in {"socket.getaddrinfo", "socket.gethostbyname"} and args[0] != ws.HOST:
        raise PermissionError("Network name resolution outside numeric IPv4 loopback is disabled")


def bounded_server(base, evaluation_id: str):
    class BoundedServer(base):
        frames = ()
        rejected = False
        actions = None

        async def process_frame(self, frame):
            call = frame.payload.get("func_name") if frame.message_type.value == "call" else None
            current = (frame.message_type.value, call)
            index = len(self.frames)
            if (frame.evaluation_id != evaluation_id or index >= len(SEQUENCE) or current != SEQUENCE[index]):
                self.rejected = True
                return None  # Close this connection in the official host.
            self.frames += (current,)
            response = await super().process_frame(frame)
            if current == ("call", "get_action") and response is not None:
                self.actions = response.payload.get("result")
                if self.actions is not None:
                    self.model_call_seconds = response.payload["latency_ms"] / 1000
            return response

    return BoundedServer


async def serve_policy(out: Path, paths: dict, settings: dict, config: dict, session: dict) -> None:
    report = {"inference": {}, "phase": "preflight", "inference_settings": {
        key: config[key] for key in ("dtype", "batch_size", "domain_id", "steps", "seed", "image_size", "cpu_threads")
    }}
    try:
        gpu = smoke.authorized_gpu(session["gpu_uuid"], os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu:
            raise RuntimeError("The policy worker must expose exactly the authorized GPU")
        report["dependencies"] = preflight(paths, lambda message: print(message, flush=True))
        check_host_memory(report)
        smoke.check_gpu_preflight(config, gpu, report)

        import numpy as np
        from PIL import Image
        import torch

        ws.import_protocol(paths["source"])
        from client_server.ws.model_server import PolicyServer, PolicyServerConfig
        from client_server.ws.protocol.codec import encode_frame

        adapter = smoke.load_adapter(paths["source"])
        device = smoke.configure_cuda(torch, gpu, config, report)
        model = probe.build_policy(adapter, paths["model"], config, torch, np, device, gpu, out, report, encode_frame)
        observation = probe.make_observation(config, np)
        Image.fromarray(observation["vision"]["cam_high"]["color"]).save(out / "rgb.png")
        smoke.write_json(out / "input.json", {"rgb": "rgb.png", "state": config["state"],
                                              "instruction": config["instruction"], "seed": config["seed"]})
        report["phase"] = "direct"
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))

        def direct_action():
            model.reset()
            model.update_obs(observation)
            return model.get_action()

        direct = probe.record_actions("direct", await asyncio.to_thread(direct_action), model, out, report, np, encode_frame)
        model.phase = "websocket"
        report["phase"] = "websocket"

        server_class = bounded_server(PolicyServer, session["evaluation_id"])
        server = server_class(model, PolicyServerConfig(host=ws.HOST, port=0, ws_ping_interval_s=None, ws_ping_timeout_s=None))
        await server.start()
        try:
            ws.loopback_port(server.url)
            smoke.write_json(out / "ready.json", {"url": server.url, "pid": os.getpid(), "parent_pid": os.getppid()})
            deadline = time.monotonic() + settings["overall_timeout_seconds"]
            while not (out / "stop.request").is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Policy worker reached its standalone deadline")
                await asyncio.sleep(0.03)
        finally:
            await asyncio.wait_for(server.stop(), timeout=settings["shutdown_timeout_seconds"])
        if server.rejected or server.frames != SEQUENCE or server.actions is None:
            raise RuntimeError("The approved single-environment WebSocket sequence did not complete")
        report["protocol_frames"] = len(server.frames)
        report["websocket_model_call_seconds"] = server.model_call_seconds
        converted = probe.record_actions("websocket", model.converted_actions["websocket"], model, out, report, np, encode_frame)
        first, second = (report["inference"][phase] for phase in probe.PHASES)
        second["server_codec_action_sha256"] = probe.digest(server.actions, encode_frame)
        if second["action_sha256"] != second["server_codec_action_sha256"]:
            raise RuntimeError("The official server codec snapshot differs from the adapter output")
        for key in ("observation_sha256", "preprocessing_sha256", "rng_sha256"):
            if first[key] != second[key]:
                raise RuntimeError(f"Direct and WebSocket evidence differs: {key}")
        report["parity"] = probe.check_parity(model.raw_actions["direct"], model.raw_actions["websocket"],
                                             direct, converted, np)
        if any(not stage["gpu_process_memory_mib"] for stage in (report["load"], first, second)):
            raise RuntimeError("A required GPU process memory measurement is missing or zero")
        report["phase"] = "completed"
    finally:
        smoke.write_json(out / "server.json", report)


def probe_client(out: Path, source: Path, settings: dict, config: dict, session: dict) -> None:
    ws.verify_source(source, XPOLICYLAB, time.monotonic() + 10, reject_untracked_code=True)
    ws.load_protocol(source)
    import numpy as np
    from client_server.ws.model_client import WsModelClient
    from client_server.ws.protocol.codec import encode_frame

    url = read_json(out / "ready.json")["url"]
    ws.loopback_port(url)
    observation = probe.make_observation(config, np)
    started = time.perf_counter()
    with WsModelClient(
        url=url, evaluation_id=session["evaluation_id"], trial_id="single-env",
        ws_ping_interval_s=None, ws_ping_timeout_s=None, connect_timeout_s=3, handshake_timeout_s=5,
        request_timeout_s=settings["request_timeout_seconds"], max_connect_attempts=1,
        max_connect_seconds=8, close_timeout_s=2,
    ) as client:
        client.call("reset")
        before_observation = time.perf_counter()
        client.call("update_obs", obs=observation)
        before_action = time.perf_counter()
        actions = client.call("get_action")
        after_action = time.perf_counter()
    if client._loop_thread.is_alive():
        raise RuntimeError("The official client retained its loop thread")
    (out / "client-actions.msgpack").write_bytes(encode_frame({"value": actions}))
    probe.action_arrays(actions, np)
    ws.ensure_cpu_only()
    smoke.write_json(out / "client-actions.json", [
        {name: value.tolist() for name, value in action.items()} for action in actions
    ])
    smoke.write_json(out / "client.json", {
        "client_closed": True, "observation_sha256": probe.digest(observation, encode_frame),
        "action_sha256": probe.digest(actions, encode_frame),
        "observation_roundtrip_seconds": before_action - before_observation,
        "action_roundtrip_seconds": after_action - before_action,
        "observation_to_action_seconds": after_action - before_observation,
        "session_seconds": time.perf_counter() - started,
        "cpu_peak_rss_bytes": smoke.rss_bytes() if sys.platform == "linux" else None,
    })


def compare_receipts(server: dict, client: dict) -> None:
    websocket = server["inference"]["websocket"]
    if (not client["client_closed"] or server["protocol_frames"] != len(SEQUENCE)
            or websocket["observation_sha256"] != client["observation_sha256"]
            or websocket["action_sha256"] != client["action_sha256"]):
        raise RuntimeError("Server and client action or input receipts differ")


def supervise(workspace: Path, out: Path, paths: dict, settings: dict, gpu: str, project_commit: str | None = None) -> int:
    start = time.monotonic()
    deadline = start + settings["overall_timeout_seconds"]
    session = {"evaluation_id": uuid4().hex, "gpu_uuid": gpu, "supervisor_pid": os.getpid()}
    smoke.write_json(out / "session.json", session)
    report = {"protocol": "EVAL-01C-02", "status": "failed", "bounds": settings,
              "model_revision": REVISION, "xpolicylab_commit": XPOLICYLAB, "project_commit": project_commit}
    server = client = port = None
    own_groups = sys.platform == "linux"

    def start_worker(role):
        cache = paths["cache"] / out.name / role
        tmp = paths["temporary"] / out.name / role
        for folder in (cache, tmp):
            check_path(folder)
            folder.mkdir(parents=True)
        return ws.launch(role, workspace, out, tmp, worker_env(role, cache, tmp, gpu, os.environ),
                         entrypoint=Path(__file__).resolve(), own_group=own_groups)

    try:
        server = start_worker("server")
        timeout = min(settings["startup_timeout_seconds"], max(0, deadline - time.monotonic()))
        port = ws.wait_ready(server, out, timeout, own_group=own_groups)
        report["binding"] = {"host": ws.HOST, "requested_port": 0, "assigned_port": port}
        client = start_worker("client")
        timeout = min(settings["client_timeout_seconds"], max(0, deadline - time.monotonic()))
        if ws.wait_worker(client, timeout, own_group=own_groups) != 0:
            raise RuntimeError("Policy client failed. See the private client log")
    except (Exception, KeyboardInterrupt) as exc:
        report["error"] = exception_details(exc)
    finally:
        try:
            ws.cleanup_workers(out, client, server, port, settings["shutdown_timeout_seconds"], report,
                               own_groups=own_groups)
            for role in ws.WORKERS:
                for suffix in ("", "-error"):
                    result = out / f"{role}{suffix}.json"
                    if result.is_file():
                        report[f"{role}{suffix}"] = read_json(result)
            if "error" not in report:
                if (not report["listener_closed"] or not report["owned_processes_exited"]
                        or any(report[f"{role}_process"]["cleanup"] != "natural_exit"
                               or report[f"{role}_process"]["return_code"] != 0 for role in ws.WORKERS)):
                    raise RuntimeError("Owned workers or the temporary listener did not exit cleanly")
                compare_receipts(report["server"], report["client"])
                report["status"] = "passed"
        except (Exception, KeyboardInterrupt) as exc:
            report["finalization_error"] = exception_details(exc)
        report["elapsed_seconds"] = time.monotonic() - start
        smoke.write_json(out / "report.json", report)
    print(f"EVAL-01C-02 {report['status']}. See {out / 'report.json'}")
    return 0 if report["status"] == "passed" else 1


def exception_details(exc: BaseException) -> dict:
    info = {"type": type(exc).__name__, "module": type(exc).__module__, "message": str(exc)}
    if exc.__cause__ is not None:
        cause = type(exc.__cause__)
        info.update(cause_type=cause.__name__, cause_module=cause.__module__)
    return info


def run_experiment(workspace: Path, paths: dict, settings: dict, gpu: str) -> int:
    import fcntl

    project_commit = smoke.git(CODE_ROOT, "rev-parse", "--verify", "HEAD")
    if smoke.git(CODE_ROOT, "diff", "--name-only", "--no-ext-diff", "--no-textconv", "HEAD", "--"):
        raise RuntimeError("Synchronize the approved code commit before running the policy experiment")
    os.umask(0o077)
    paths["lock"].mkdir(parents=True, exist_ok=True)
    lock = os.open(paths["lock"], os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths["experiments"].mkdir(parents=True, exist_ok=True)
        prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
        out = Path(tempfile.mkdtemp(prefix=prefix, dir=paths["experiments"]))
        return supervise(workspace, out, paths, settings, gpu, project_commit)
    finally:
        os.close(lock)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--gpu-uuid", help="explicitly authorized full NVIDIA GPU UUID")
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="verify installed environment, sources, and weights without GPU")
    mode.add_argument("--run", action="store_true", help="run the real-model experiment after separate approval")
    mode.add_argument("--worker", choices=ws.WORKERS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.run and not args.gpu_uuid:
            raise ValueError("--run requires the authorized --gpu-uuid")
        gpu = smoke.authorized_gpu(args.gpu_uuid, os.environ.get("CUDA_VISIBLE_DEVICES")) if args.gpu_uuid else None
        paths = workspace_paths(args.workspace)
        settings, config = read_configs()
        if args.worker:
            if (args.run_dir is None or args.run_dir.parent != paths["experiments"]
                    or not args.run_dir.is_dir() or args.gpu_uuid):
                raise ValueError("Invalid managed policy worker directory or options")
            check_path(args.run_dir)
            check_download_tree(args.run_dir)
            session = read_json(args.run_dir / "session.json")
            cache = paths["cache"] / args.run_dir.name / args.worker
            temporary = paths["temporary"] / args.run_dir.name / args.worker
            check_path(cache)
            check_path(temporary)
            expected_env = worker_env(args.worker, cache, temporary, session["gpu_uuid"], {})
            if (session["supervisor_pid"] != os.getppid() or Path.cwd() != temporary
                    or any(os.environ.get(key) != value for key, value in expected_env.items())):
                raise RuntimeError("Run workers through the supervisor with an isolated environment")
            sys.addaudithook(loopback_audit)
            try:
                if args.worker == "server":
                    asyncio.run(serve_policy(args.run_dir, paths, settings, config, session))
                else:
                    probe_client(args.run_dir, paths["source"], settings, config, session)
            except Exception as exc:
                smoke.write_json(args.run_dir / f"{args.worker}-error.json", exception_details(exc))
                raise
            return 0
        if args.run_dir is not None:
            raise ValueError("--run-dir is reserved for managed workers")
        if args.dry_run:
            preflight(paths)
            print("EVAL-01C dry run passed. The GPU and WebSocket workers were unused.")
            return 0
        smoke.check_environment(paths["prefix"])
        return run_experiment(args.workspace, paths, settings, gpu)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"EVAL-01C stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
