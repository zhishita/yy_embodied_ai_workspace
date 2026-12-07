#!/usr/bin/env python3
"""Verify the fixed XPolicyLab WebSocket protocol over local, CPU-only fixtures."""

import argparse
import asyncio
from contextlib import suppress
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


CODE_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(CODE_ROOT))

from scripts.download_xvla_model import check_path
from scripts.run_xvla_smoke import write_json
from scripts.xpolicy_ws_mock import (
    ACTION_STEPS, HOST, IMAGE_SIZE, NO_MODEL_MODULES, REPLAY_ID, MockPolicy, action_digest, listener_closed,
    official_action_converter, run_client_suite,
)


CONFIG_PATH = CODE_ROOT / "configs" / "xvla" / "eval-01b-ws.json"
WORKERS = ("server", "client")
PROTOCOL_MODULES = (
    "client_server.ws.model_server", "client_server.ws.model_client", "client_server.ws.protocol.codec",
    "XPolicyLab.utils.process_data",
)


def loopback_port(url: str) -> int:
    parsed = urlsplit(url)
    port = parsed.port
    if (parsed.scheme != "ws" or parsed.netloc != f"{HOST}:{port}" or not port
            or parsed.path or parsed.query or parsed.fragment):
        raise ValueError("Expected the assigned loopback WebSocket URL")
    return port


def worker_environment(cache: Path, tmp: Path, inherited) -> dict:
    env = {
        k: value for k, value in inherited.items()
        if not k.lower().endswith("_proxy") and not k.startswith(
            ("GIT_", "PYTHON", "HF_", "HUGGINGFACE_", "HUGGING_FACE_", "XET_", "TORCH_", "TRANSFORMERS_", "PIP_")
        )
    }
    home = str(cache / "home")
    env.update(
        HOME=home, USERPROFILE=home,
        APPDATA=str(cache / "config"), LOCALAPPDATA=str(cache / "xdg-cache"),
        XDG_CACHE_HOME=str(cache / "xdg-cache"), XDG_CONFIG_HOME=str(cache / "config"),
        XDG_DATA_HOME=str(cache / "data"), XDG_STATE_HOME=str(cache / "state"),
        TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp), NETRC=os.devnull,
        CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HOME=str(cache / "hf"), HF_XET_CACHE=str(cache / "hf" / "xet"),
        TORCH_HOME=str(cache / "torch"), CUDA_CACHE_PATH=str(cache / "cuda"),
        no_proxy=HOST, NO_PROXY=HOST,
    )
    return env


def read_config() -> dict:
    check_path(CONFIG_PATH)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if (config["image_size"], config["action_steps"]) != (IMAGE_SIZE, ACTION_STEPS):
        raise ValueError("The protocol fixture dimensions are fixed")
    bounds = {
        "max_protocol_frames": (23, 32), "startup_timeout_seconds": (1, 12),
        "client_timeout_seconds": (1, 15), "shutdown_timeout_seconds": (1, 3),
        "overall_timeout_seconds": (1, 32),
    }
    for key, (low, high) in bounds.items():
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError(f"Invalid fixed experiment bound {key}")
    return config


def verify_source(
    source: Path, expected: str, deadline: float, *, additional_roots: tuple[str, ...] = (),
    additional_files: tuple[str, ...] = (), reject_untracked_code: bool = False,
) -> None:
    metadata = source / ".git"
    for path in (source, metadata, metadata / "commondir", metadata / "objects" / "info" / "alternates"):
        check_path(path)
    if (not metadata.is_dir() or (metadata / "commondir").exists()
            or (metadata / "objects" / "info" / "alternates").exists()):
        raise RuntimeError("Use the workspace-owned XPolicyLab Git checkout")
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0",
               GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")

    def git(*args: str) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Source verification exhausted the overall deadline")
        return subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "-C", str(source), *args],
            env=env, check=True, capture_output=True, text=True, timeout=remaining,
        ).stdout.strip()

    if git("rev-parse", "--verify", "HEAD") != expected:
        raise RuntimeError("The XPolicyLab checkout is not at the fixed revision")
    if git("diff", "--name-only", "--no-ext-diff", "--no-textconv", "HEAD", "--"):
        raise RuntimeError("The XPolicyLab checkout has modified tracked files")
    if reject_untracked_code and any(Path(name).suffix.lower() in {".py", ".pyc", ".pyd", ".so"}
                                     for name in git("ls-files", "--others", "-z").split("\0")):
        raise RuntimeError("The XPolicyLab checkout has untracked Python code or bytecode")
    roots = ("XPolicyLab.py", "client_server", "utils/__init__.py", "utils/process_data.py", "utils/load_file.py",
             "policy/X_VLA/model.py", *additional_roots, *additional_files)
    tracked = {}
    for line in git("ls-tree", "-r", "HEAD", "--", *roots).splitlines():
        descriptor, name = line.split("\t", 1)
        mode, kind, blob = descriptor.split()
        if name.endswith(".py") and kind == "blob" and mode in {"100644", "100755"}:
            tracked[name] = blob
    required = {"XPolicyLab.py", "policy/X_VLA/model.py", "utils/process_data.py",
                "client_server/ws/model_server.py", "client_server/ws/model_client.py",
                "client_server/ws/protocol/codec.py", "client_server/ws/protocol/client.py", *additional_files}
    if not required <= tracked.keys():
        raise RuntimeError("The pinned protocol or adapter files are absent from the Git tree")
    names = sorted(tracked)
    for name in names:
        file = source / name
        check_path(file)
        if not file.is_file():
            raise RuntimeError(f"Missing pinned source {name}")
    actual = git("hash-object", "--no-filters", "--", *names).splitlines()
    if actual != [tracked[name] for name in names]:
        raise RuntimeError("The protocol or adapter source differs from the pinned Git tree")


def ensure_cpu_only() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(name in sys.modules for name in NO_MODEL_MODULES):
        raise RuntimeError("The protocol worker must stay CPU-only without importing model or simulator runtimes")


def import_protocol(source: Path) -> None:
    sys.path.insert(0, str(source))
    for name in PROTOCOL_MODULES:
        module = importlib.import_module(name)
        relative = name.removeprefix("XPolicyLab.").replace(".", "/")
        if Path(module.__file__).resolve() != source / (relative + ".py"):
            raise RuntimeError(f"Protocol dependency {name} did not load from the pinned checkout")


def load_protocol(source: Path) -> None:
    ensure_cpu_only()
    import_protocol(source)
    ensure_cpu_only()


async def run_server(out: Path, source: Path, config: dict) -> None:
    import numpy as np
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from client_server.ws.protocol.codec import encode_frame

    policy = MockPolicy(np, official_action_converter(source, np), lambda data: action_digest(data, encode_frame))
    frames = []
    jpeg_frames = 0
    capped = False

    class BoundedPolicyServer(PolicyServer):
        async def process_frame(self, frame):
            nonlocal jpeg_frames, capped
            if len(frames) >= config["max_protocol_frames"]:
                capped = True
                return None  # The official connection handler closes this socket.
            name = frame.payload.get("func_name")
            frames.append({"type": frame.message_type.value, "call": name, "request_id": frame.request_id})
            if name in {"update_obs", "update_obs_batch"} and "obs" in frame.payload:
                items = frame.payload["obs"]
                for observation in items if isinstance(items, list) else [items]:
                    try:
                        color = observation["vision"]["cam_high"]["color"]
                    except (KeyError, TypeError):
                        continue  # Let the official handler process invalid observations.
                    if isinstance(color, bytes):
                        jpeg_frames += 1
            return await super().process_frame(frame)

    server = BoundedPolicyServer(policy, PolicyServerConfig(
        host=HOST, port=0, ws_ping_interval_s=None, ws_ping_timeout_s=None,
    ))
    deadline = asyncio.get_running_loop().time() + config["overall_timeout_seconds"]
    await server.start()
    try:
        loopback_port(server.url)
        write_json(out / "ready.json", {"pid": os.getpid(), "parent_pid": os.getppid(), "url": server.url})
        while not (out / "stop.request").is_file():
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Server reached its standalone deadline")
            await asyncio.sleep(0.03)
    finally:
        await asyncio.wait_for(server.stop(), timeout=config["shutdown_timeout_seconds"])
        ensure_cpu_only()
        write_json(out / "server.json", {
            "frames": frames, "request_cap_reached": capped, "jpeg_observations": jpeg_frames,
            "calls": policy.calls, "emissions": policy.emissions, "observations": policy.observations, "stopped": True,
        })


def run_worker(role: str, out: Path, source: Path, config: dict) -> int:
    try:
        load_protocol(source)
        if role == "server":
            asyncio.run(run_server(out, source, config))
        else:
            ready = json.loads((out / "ready.json").read_text(encoding="utf-8"))
            loopback_port(ready["url"])
            report = run_client_suite(ready["url"])
            ensure_cpu_only()
            write_json(out / "client.json", report)
        return 0
    except Exception as exc:
        write_json(out / f"{role}-error.json", {"type": type(exc).__name__, "message": str(exc)})
        raise


def launch(role: str, workspace: Path, out: Path, tmp: Path, env: dict, *, entrypoint: Path | None = None,
           own_group: bool = False):
    with (out / f"{role}.log").open("wb") as log:
        return subprocess.Popen(
            [sys.executable, "-I", "-B", str(entrypoint or Path(__file__).resolve()), "--workspace", str(workspace),
             "--worker", role, "--run-dir", str(out)],
            env=env, cwd=tmp, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=own_group,
        )


def owned_worker(ready: dict, launched_pid: int) -> bool:
    # CPython's Windows venv launcher stays alive as the worker's immediate
    # parent and places its Python child in a kill-on-close job.
    return ready["pid"] == launched_pid or (os.name == "nt" and ready.get("parent_pid") == launched_pid)


def worker_exit_code(process, *, own_group: bool) -> int | None:
    if not own_group:
        return process.poll()
    if process.returncode is not None:
        raise ChildProcessError("The process group leader was already reaped")
    # Retain the exit status and the leader PID until group cleanup is verified.
    status = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if status is None:
        return None
    return status.si_status if status.si_code == os.CLD_EXITED else -status.si_status


def wait_worker(process, seconds: float, *, own_group: bool) -> int:
    if not own_group:
        return process.wait(timeout=seconds)
    deadline = time.monotonic() + seconds
    while True:
        status = worker_exit_code(process, own_group=True)
        if status is not None:
            return status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, seconds)
        time.sleep(min(0.03, remaining))


def wait_ready(server, out: Path, seconds: float, *, own_group: bool = False) -> int:
    deadline = time.monotonic() + seconds
    ready_file = out / "ready.json"
    while time.monotonic() < deadline:
        if worker_exit_code(server, own_group=own_group) is not None:
            raise RuntimeError("Policy worker exited before readiness")
        if ready_file.is_file():
            ready = json.loads(ready_file.read_text(encoding="utf-8"))
            if not owned_worker(ready, server.pid):
                raise RuntimeError("Unexpected policy worker identity in the readiness file")
            return loopback_port(ready["url"])
        time.sleep(0.03)
    raise TimeoutError("Policy worker did not become ready")


def session_has_live_helpers(leader_pid: int) -> bool:
    for entry in Path("/proc").iterdir():
        if not entry.name.isascii() or not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        if pid == leader_pid:
            continue
        try:
            if os.getsid(pid) != leader_pid:
                continue
            fields = (entry / "stat").read_bytes().rpartition(b")")[2].split()
        except (FileNotFoundError, ProcessLookupError):
            continue  # The process disappeared during inspection.
        # Fields 3, 6 and 20 of proc_pid_stat are state, session and thread count.
        # A helper's main thread can be a zombie while other threads still run.
        if int(fields[3]) == leader_pid and (fields[0] not in (b"Z", b"X", b"x") or int(fields[17]) > 1):
            return True
    return False


def stop_owned_group(process, grace: float) -> dict:
    pid = process.pid
    status = process.returncode
    try:
        status = worker_exit_code(process, own_group=True)
        if os.getpgid(pid) != pid or os.getsid(pid) != pid:
            raise RuntimeError("The worker does not lead its own process group and session")
        for action, sig in (("natural_exit", None), ("terminate", signal.SIGTERM), ("kill", signal.SIGKILL)):
            if sig is not None:
                with suppress(ProcessLookupError):
                    os.killpg(pid, sig)
            deadline = time.monotonic() + grace
            while True:
                status = worker_exit_code(process, own_group=True)
                if status is not None and not session_has_live_helpers(pid):
                    return {"pid": pid, "return_code": process.wait(timeout=0), "cleanup": action, "group_exited": True}
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.03, remaining))
        if status is not None:
            process.wait(timeout=0)
        return {"pid": pid, "return_code": status, "cleanup": "deadline_exceeded", "group_exited": False}
    except (OSError, ValueError, IndexError, RuntimeError, subprocess.SubprocessError) as exc:
        return {"pid": pid, "return_code": status, "cleanup": "verification_failed", "group_exited": False,
                "error": str(exc)}


def stop_worker(process, grace: float, *, own_group: bool = False) -> dict | None:
    if process is None:
        return None
    if own_group:
        return stop_owned_group(process, grace)
    for action in ("natural_exit", "terminate", "kill"):
        try:
            if process.poll() is None:
                if action == "terminate":
                    process.terminate()
                elif action == "kill":
                    process.kill()
            status = process.wait(timeout=grace)
            return {"pid": process.pid, "return_code": status, "cleanup": action}
        except (subprocess.TimeoutExpired, ProcessLookupError):
            continue
    return {"pid": process.pid, "return_code": process.poll(), "cleanup": "deadline_exceeded"}


def cleanup_workers(out: Path, client, server, port: int | None, grace: float, report: dict,
                    *, own_groups: bool = False) -> None:
    # Popen handles refer only to the two children created for this run.
    try:
        report["client_process"] = stop_worker(client, grace, own_group=own_groups)
    finally:
        try:
            if server is not None:
                (out / "stop.request").touch()
        finally:
            report["server_process"] = stop_worker(server, grace, own_group=own_groups)
    try:
        if port is None and server is not None and (out / "ready.json").is_file():
            ready = json.loads((out / "ready.json").read_text(encoding="utf-8"))
            if owned_worker(ready, server.pid):
                port = loopback_port(ready["url"])
        report["listener_closed"] = port is not None and listener_closed(port)
    except (OSError, ValueError, KeyError) as exc:
        report.setdefault("error", {"type": type(exc).__name__, "message": "Could not verify listener cleanup"})
    if own_groups:
        report["owned_processes_exited"] = all(info is None or info["group_exited"]
                                               for info in (report["client_process"], report["server_process"]))
    else:
        report["owned_processes_exited"] = all(p is None or p.poll() is not None for p in (client, server))


def compare_workers(server: dict, client: dict, cap: int) -> None:
    trace = server["frames"]
    types = [entry["type"] for entry in trace]
    expected_calls = [
        "prepare_case", "reset", "reset", "update_obs", "get_action", "update_obs", "trial_end",
        "prepare_case", "reset", "reset", "update_obs_batch", "get_action_batch", "update_obs_batch",
        "get_action_batch", "get_action_batch", "trial_end",
    ]
    if (not server["stopped"] or not client["client_closed"] or server["request_cap_reached"]
            or len(trace) > cap or types.count("hello") != 2 or types[-1:] != ["close"]):
        raise RuntimeError("Connection lifecycle or frame budget was not verified")
    if (server["calls"] != expected_calls or len(server["observations"]) != 5
            or server["jpeg_observations"] != 2 or server["emissions"] != client["action_receipts"]
            or sum(entry["request_id"] == REPLAY_ID for entry in trace) != 4):
        raise RuntimeError("Server/client reports disagree on observations, actions or replay execution count")
    if any(server["observations"][index]["rgb_max_abs_error"] != 0 for index in (0, 2, 4)):
        raise RuntimeError("Raw RGB observations changed during round-trip")


def run_experiment(workspace: Path, experiments: Path, config: dict) -> int:
    os.umask(0o077)
    experiments.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    utc = datetime.now(timezone.utc)
    out = Path(tempfile.mkdtemp(prefix=utc.strftime("%Y%m%dT%H%M%SZ-"), dir=experiments))
    cache = workspace / "cache" / "xvla" / "eval-01b" / out.name
    tmp = workspace / "tmp" / "xvla" / "eval-01b" / out.name
    for path in (cache, tmp):
        check_path(path)
        path.mkdir(parents=True)
    env = worker_environment(cache, tmp, os.environ)
    print(f"Mock protocol run artifacts {out}", flush=True)
    server = client = port = None
    report = {"protocol": "EVAL-01B", "status": "failed", "started_utc": utc.isoformat(), "config": config,
              "cpu_only": True, "fixture": "synthetic RGB and bilateral ee6d without model or simulator"}
    deadline = started + config["overall_timeout_seconds"]
    try:
        source = workspace / "repos" / "XPolicyLab"
        verify_source(source, config["xpolicylab_commit"], deadline)
        if time.monotonic() >= deadline:
            raise TimeoutError("Source verification exhausted the overall deadline")
        server = launch("server", workspace, out, tmp, env)
        port = wait_ready(server, out, min(config["startup_timeout_seconds"], max(0, deadline - time.monotonic())))
        report["binding"] = {"host": HOST, "requested_port": 0, "assigned_port": port}
        client = launch("client", workspace, out, tmp, env)
        if client.wait(timeout=min(config["client_timeout_seconds"], max(0, deadline - time.monotonic()))) != 0:
            raise RuntimeError("The official client probe failed. See client.log and client-error.json")
    except KeyboardInterrupt:
        report["error"] = {"type": "KeyboardInterrupt", "message": "Interrupted by operator"}
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        cleanup_workers(out, client, server, port, config["shutdown_timeout_seconds"], report)
        if "error" not in report:
            try:
                if (not report["listener_closed"] or not report["owned_processes_exited"]
                        or any(report[f"{role}_process"]["cleanup"] != "natural_exit"
                               or report[f"{role}_process"]["return_code"] != 0 for role in WORKERS)):
                    raise RuntimeError("Child process shutdown or loopback cleanup was not verified")
                server_report = json.loads((out / "server.json").read_text(encoding="utf-8"))
                client_report = json.loads((out / "client.json").read_text(encoding="utf-8"))
                compare_workers(server_report, client_report, config["max_protocol_frames"])
                report["checks"] = client_report
                report["observations"] = server_report["observations"]
                report["protocol_frames"] = len(server_report["frames"])
                report["status"] = "passed"
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(out / "report.json", report)
    print(f"EVAL-01B {report['status']}. See {out / 'report.json'}")
    return 0 if report["status"] == "passed" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="approved absolute research workspace")
    parser.add_argument("--worker", choices=WORKERS, help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        workspace = args.workspace
        if not workspace.is_absolute() or workspace == Path(workspace.anchor) or not workspace.is_dir():
            raise ValueError("Supply the approved absolute workspace directory")
        check_path(workspace)
        prefix = workspace / "envs" / "xvla"
        experiments = workspace / "experiments" / "EVAL-01B"
        check_path(prefix)
        check_path(experiments)
        if any(path.is_relative_to(CODE_ROOT) or CODE_ROOT.is_relative_to(path) for path in (prefix, experiments)):
            raise ValueError("Keep the Git code directory separate from the workspace runtime")
        if not sys.flags.isolated or not sys.dont_write_bytecode or Path(sys.prefix).resolve() != prefix:
            raise ValueError("Use the workspace's envs/xvla interpreter with -I -B")
        config = read_config()
        if args.worker:
            if args.run_dir is None or args.run_dir.parent != experiments or not args.run_dir.is_dir():
                raise ValueError("Worker must use an existing experiment directory")
            check_path(args.run_dir)
            return run_worker(args.worker, args.run_dir, workspace / "repos" / "XPolicyLab", config)
        if args.run_dir is not None:
            raise ValueError("--run-dir is reserved for managed workers")
        return run_experiment(workspace, experiments, config)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"EVAL-01B stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
