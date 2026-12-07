#!/usr/bin/env python3
"""Run the pinned X-VLA-Pt smoke test on one explicitly authorized GPU."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import inspect
import json
import logging
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time


CODE_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(CODE_ROOT))

from scripts.check_xvla_env import check_versions, check_xpolicylab_editable
from scripts.download_xvla_model import MANIFEST_PATH, check_download_tree, check_path, read_manifest, verify_files


CONFIG_PATH = CODE_ROOT / "configs" / "xvla" / "smoke-inference.json"
ADAPTER = "policy/X_VLA/model.py"
MODELS = "policy/X_VLA/xvla/models"
SOURCE_FILES = (
    "XPolicyLab.py", ADAPTER, *(f"{MODELS}/{name}.py" for name in (
        "configuration_florence2", "configuration_xvla", "modeling_florence2", "modeling_xvla",
        "processing_xvla", "action_hub", "transformer",
    )),
)
GPU_PATTERN = re.compile(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.IGNORECASE)
LOADING_FIELDS = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
LOG = logging.getLogger("xvla-smoke")


def authorized_gpu(value: str, inherited: str | None) -> str:
    if not GPU_PATTERN.fullmatch(value):
        raise ValueError("Supply one full authorized GPU UUID in GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx form")
    gpu = "GPU-" + value[4:].lower()
    if inherited is not None and gpu.lower() not in {part.strip().lower() for part in inherited.split(",")}:
        raise ValueError("The requested UUID is not explicitly included in the inherited CUDA_VISIBLE_DEVICES mask")
    return gpu


def check_environment(prefix: Path) -> dict[str, str]:
    executable = Path(sys.executable).resolve()
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 10) or not sys.flags.isolated
            or not sys.dont_write_bytecode or Path(sys.prefix).resolve() != prefix
            or not executable.is_relative_to(prefix / "bin") or not (prefix / "conda-meta" / "history").is_file()):
        raise RuntimeError("Use the workspace Linux envs/xvla/bin/python 3.10 interpreter with -I -B")
    return check_versions()


def git(source: Path, *args: str) -> str:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
               GIT_ALLOW_PROTOCOL="", GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1")
    return subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
         "-C", str(source), f"--git-dir={source / '.git'}", f"--work-tree={source}", *args],
        env=env, check=True, capture_output=True, text=True, timeout=30,
    ).stdout.strip()


def verify_source(source: Path, revision: str) -> None:
    metadata = source / ".git"
    for path in (metadata, metadata / "commondir", metadata / "objects" / "info" / "alternates"):
        check_path(path)
    if (not metadata.is_dir() or (metadata / "commondir").exists()
            or (metadata / "objects" / "info" / "alternates").exists()):
        raise RuntimeError("XPolicyLab must use its own Git metadata and object storage")
    if git(source, "rev-parse", "--verify", "HEAD") != revision:
        raise RuntimeError("XPolicyLab revision differs from the experiment configuration")
    if git(source, "diff", "--name-only", "--no-ext-diff", "--no-textconv", "HEAD", "--"):
        raise RuntimeError("The XPolicyLab checkout has modified tracked files")
    for name in SOURCE_FILES:
        file = source / name
        check_path(file)
        if not file.is_file() or git(source, "hash-object", "--no-filters", name) != git(source, "rev-parse", f"HEAD:{name}"):
            raise RuntimeError(f"Missing or altered pinned source file {name}")


def isolate_process(cache: Path, temporary: Path, gpu: str, threads: int) -> None:
    for key in tuple(os.environ):
        if key.startswith(("HF_", "HUGGINGFACE_", "HUGGING_FACE_", "XET_", "TRANSFORMERS_", "TORCH_", "TRITON_")):
            del os.environ[key]
    locations = {
        "HOME": "home", "XDG_CACHE_HOME": "xdg/cache", "XDG_CONFIG_HOME": "xdg/config",
        "XDG_DATA_HOME": "xdg/data", "XDG_STATE_HOME": "xdg/state",
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_XET_CACHE": "hf/xet", "HF_MODULES_CACHE": "hf/modules",
        "TORCH_HOME": "torch", "TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton",
        "CUDA_CACHE_PATH": "cuda",
    }
    for key, relative in locations.items():
        path = cache / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    env = dict.fromkeys(
        ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
         "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"), str(threads)
    )
    os.environ.update(
        **env, TMPDIR=str(temporary), TEMP=str(temporary), TMP=str(temporary),
        NETRC=os.devnull, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false", NVIDIA_TF32_OVERRIDE="0",
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1",
    )
    tempfile.tempdir = str(temporary)


def smi(gpu: str, group: str, fields: str) -> list[list[str]]:
    output = subprocess.run(
        ["nvidia-smi", f"--id={gpu}", f"--query-{group}={fields}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout
    return [[item.strip() for item in row] for row in csv.reader(output.splitlines()) if row]


def gpu_status(gpu: str) -> dict:
    rows = smi(gpu, "gpu", "uuid,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu")
    if len(rows) != 1 or len(rows[0]) != 7 or rows[0][0].lower() != gpu.lower():
        raise RuntimeError("nvidia-smi did not return exactly the authorized GPU")
    uuid, name, driver, total, used, free, utilization = rows[0]
    return {"uuid": uuid, "name": name, "driver": driver, "total_mib": int(total),
            "used_mib": int(used), "free_mib": int(free), "utilization_pct": int(utilization)}


def compute_processes(gpu: str) -> dict:
    rows = smi(gpu, "compute-apps", "gpu_uuid,pid,used_gpu_memory")
    processes = {}
    for row in rows:
        if row == ["No running processes found"]:
            continue
        if len(row) != 3:
            raise RuntimeError("Unexpected nvidia-smi compute-process record")
        uuid, pid, memory = row
        if uuid.lower() != gpu.lower():
            raise RuntimeError("nvidia-smi reported a process on an unexpected GPU")
        pid = int(pid)
        if pid in processes:
            raise RuntimeError("nvidia-smi reported more than one memory row for a process on the approved GPU")
        processes[pid] = int(memory) if memory.isdecimal() else None
    return processes


def require_idle_gpu(status: dict, processes: dict, min_free_mib: int) -> None:
    if not status["name"].endswith("RTX 4090"):
        raise RuntimeError("Authorized GPU is not an RTX 4090")
    if processes or status["utilization_pct"] != 0:
        raise RuntimeError("Authorized GPU appears occupied")
    if status["free_mib"] < min_free_mib:
        raise RuntimeError(f"Authorized GPU has less than {min_free_mib} MiB free")


def rss_bytes() -> int:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def measure_phase(torch, device, gpu: str, operation):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    result = operation()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    process_mib = compute_processes(gpu).get(os.getpid())
    return result, {
        "elapsed_seconds": elapsed,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "gpu_process_memory_mib": process_mib,
        "cpu_peak_rss_bytes": rss_bytes(),
    }


def load_model(model_class, directory: Path, torch, device, report: dict):
    # Request all mismatched keys from the loader. A model with any reported
    # discrepancy is rejected on CPU and never reaches device transfer or inference.
    model, info = model_class.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32,
        output_loading_info=True, ignore_mismatched_sizes=True,
    )
    report["loading_diagnostics"] = info
    LOG.info("Weight loading diagnostics %s", json.dumps(info))
    if any(field not in info or info[field] for field in LOADING_FIELDS):
        raise RuntimeError("Non-empty or incomplete weight loading diagnostics")
    return model.to(device).eval()


def load_processor(processor_class, directory: Path):
    return processor_class.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, use_fast=True,
    )


def check_proprio(state, np) -> None:
    if state.shape != (20,) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise RuntimeError("Expected a finite float32 robot state with 20 values")
    for start in (3, 13):
        axes = state[start:start + 6].reshape(3, 2)
        if not np.allclose(axes.T @ axes, np.eye(2), atol=1e-5, rtol=0):
            raise RuntimeError("Invalid 6D rotation in the synthetic robot state")
    if np.any((state[[9, 19]] < 0) | (state[[9, 19]] > 1)):
        raise RuntimeError("Synthetic gripper state is out of range")


def check_actions(raw, convert, np) -> tuple[list, dict]:
    if raw.shape != (1, 30, 20) or raw.dtype != np.float32:
        raise RuntimeError(f"Unexpected action shape or dtype {raw.shape} {raw.dtype}")
    if not np.isfinite(raw).all():
        raise RuntimeError("Action tensor contains non-finite values")
    chunk = raw[0]
    grippers = chunk[:, [9, 19]]
    if np.any((grippers < 0) | (grippers > 1)):
        raise RuntimeError("Raw gripper probabilities are out of range")
    actions = convert(chunk)
    if len(actions) != 30:
        raise RuntimeError("Unexpected action count after official conversion")
    for side, offset in (("left", 0), ("right", 10)):
        poses = np.asarray([item[f"{side}_ee_pose"] for item in actions])
        grips = np.asarray([item[f"{side}_ee_joint_state"] for item in actions])
        if (poses.shape != (30, 7) or grips.shape != (30, 1) or not np.isfinite(poses).all()
                or not np.array_equal(poses[:, :3], chunk[:, offset:offset + 3])
                or not np.allclose(np.linalg.norm(poses[:, 3:], axis=-1), 1, atol=1e-5, rtol=0)
                or not np.array_equal(grips[:, 0], chunk[:, offset + 9])):
            raise RuntimeError(f"Invalid {side} pose or gripper after official action conversion")
    return [{key: np.asarray(value).tolist() for key, value in action.items()} for action in actions], {
        "shape": list(raw.shape), "dtype": str(raw.dtype),
        "gripper_channels": {str(col): {"min": float(chunk[:, col].min()), "max": float(chunk[:, col].max())}
                             for col in (9, 19)},
    }


def write_json(path: Path, data) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def synthetic_rgb(size: int, np):
    y, x = np.indices((size, size), dtype=np.int32)
    rgb = np.stack(((3 * x + 17) % 256, (5 * y + 29) % 256, (7 * (x + y) + 43) % 256), axis=-1)
    return rgb.astype(np.uint8)


def prepare_inputs(config: dict, out: Path, adapter, processor, torch, np, image_class) -> dict:
    height = width = config["image_size"]
    image = image_class.fromarray(synthetic_rgb(height, np))
    image.save(out / "rgb.png")
    state = adapter.build_xvla_proprio({"state": config["state"]})
    check_proprio(state, np)
    inputs = processor(images=[image], language_instruction=config["instruction"])
    if (set(inputs) != {"input_ids", "image_input", "image_mask"}
            or tuple(inputs["image_input"].shape) != (1, 3, 3, height, width)
            or inputs["image_mask"].tolist() != [[True, False, False]] or inputs["input_ids"].shape[0] != 1
            or not torch.isfinite(inputs["image_input"]).all().item()):
        raise RuntimeError("Unexpected official Processor output for the single RGB input")
    inputs["proprio"] = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
    inputs["domain_id"] = torch.tensor([config["domain_id"]], dtype=torch.long)
    np.savez(out / "inputs.npz", **{key: value.cpu().numpy() for key, value in inputs.items()})
    write_json(out / "input.json", {
        "image": "rgb.png", "instruction": config["instruction"], "state": config["state"],
        "proprio": state.tolist(), "domain_id": config["domain_id"], "image_mask": inputs["image_mask"].tolist(),
    })
    return inputs


def check_gpu_preflight(config: dict, gpu: str, report: dict) -> None:
    report["phase"] = "gpu_preflight"
    status = gpu_status(gpu)
    processes = compute_processes(gpu)
    report["gpu_preflight"] = status | {"active_compute_process_count": len(processes)}
    require_idle_gpu(status, processes, config["minimum_free_gpu_mib"])
    LOG.info("Authorized GPU resource preflight passed with %s MiB free", status["free_mib"])


def load_adapter(source: Path):
    check_xpolicylab_editable(source)
    from XPolicyLab.policy.X_VLA import model as adapter

    class_files = {
        adapter: ADAPTER, adapter.XVLA: f"{MODELS}/modeling_xvla.py",
        adapter.XVLAProcessor: f"{MODELS}/processing_xvla.py",
    }
    for obj, filename in class_files.items():
        if Path(inspect.getfile(obj)).resolve() != source / filename:
            raise RuntimeError(f"Unexpected imported source for {filename}")
    return adapter


def configure_cuda(torch, gpu: str, config: dict, report: dict):
    if torch.__version__ != "2.7.0+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError("Unexpected PyTorch or CUDA build")
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    device = torch.device("cuda:0")
    started = time.perf_counter()
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid).lower().removeprefix("gpu-") != gpu[4:].lower():
        raise RuntimeError("The visible CUDA device UUID differs from the authorized UUID")
    torch.cuda.synchronize(device)
    report["cuda_initialization_seconds"] = time.perf_counter() - started
    report["pytorch"] = torch.__version__
    report["cuda_build"] = torch.version.cuda
    report["transformers"] = importlib.metadata.version("transformers")
    return device


def check_parameters(model, device, report: dict) -> None:
    parameters = list(model.parameters())
    dtypes = sorted({str(param.dtype) for param in parameters})
    report["model_parameters"] = {"count": sum(param.numel() for param in parameters), "dtypes": dtypes}
    if not parameters or dtypes != ["torch.float32"] or any(param.device != device for param in parameters):
        raise RuntimeError("Expected every model parameter on the authorized device in float32")


def run_inference(config: dict, source: Path, model_dir: Path, out: Path, gpu: str, report: dict) -> None:
    check_gpu_preflight(config, gpu, report)

    import numpy as np
    from PIL import Image
    import torch

    adapter = load_adapter(source)
    device = configure_cuda(torch, gpu, config, report)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    report["phase"] = "processor_load"
    started = time.perf_counter()
    processor = load_processor(adapter.XVLAProcessor, model_dir)
    report["processor_load_seconds"] = time.perf_counter() - started
    inputs = prepare_inputs(config, out, adapter, processor, torch, np, Image)

    report["phase"] = "model_load"
    model, metrics = measure_phase(torch, device, gpu, lambda: load_model(adapter.XVLA, model_dir, torch, device, report))
    report["phases"]["model_load"] = metrics
    check_parameters(model, device, report)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    if inputs["image_input"].dtype != torch.float32 or inputs["proprio"].dtype != torch.float32:
        raise RuntimeError("Expected float32 image and proprio tensors")

    def generate():
        with torch.inference_mode():
            return model.generate_actions(**inputs, steps=config["steps"])

    for phase in ("cold_inference", "warmup", "warm_inference"):
        report["phase"] = phase
        torch.manual_seed(config["seed"])
        output, metrics = measure_phase(torch, device, gpu, generate)
        report["phases"][phase] = metrics
        raw = output.detach().cpu().numpy()
        np.save(out / f"{phase}.npy", raw, allow_pickle=False)
        actions, checks = check_actions(raw, adapter.action_chunk_to_ee_dict_list, np)
        write_json(out / f"{phase}_actions.json", actions)
        metrics["output_validation"] = checks
        LOG.info("%s %.3f seconds, peak allocated %s bytes, peak reserved %s bytes",
                 phase, metrics["elapsed_seconds"], metrics["torch_peak_allocated_bytes"],
                 metrics["torch_peak_reserved_bytes"])
    if any(metrics["gpu_process_memory_mib"] is None for metrics in report["phases"].values()):
        raise RuntimeError("nvidia-smi could not measure the current GPU process in every phase")


def run_experiment(config, source, model, manifest, cache, temporary, experiments, gpu) -> int:
    import fcntl

    os.umask(0o077)
    cache.mkdir(parents=True, exist_ok=True)
    lock = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_download_tree(cache)
        for path in (temporary, experiments):
            path.mkdir(parents=True, exist_ok=True)
        utc_start = datetime.now(timezone.utc)
        out = Path(tempfile.mkdtemp(prefix=utc_start.strftime("%Y%m%dT%H%M%SZ-"), dir=experiments))
        handlers = [logging.StreamHandler(), logging.FileHandler(out / "run.log", encoding="utf-8")]
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
        report = {
            "protocol": "DEPLOY-01B", "status": "running", "phase": "source_and_model_verification",
            "started_utc": utc_start.isoformat(), "python": sys.version.split()[0],
            "model_repo": manifest["repo_id"], "config": config,
            "authorized_gpu_uuid": gpu, "phases": {}, "loading_diagnostics": None,
        }
        report["model_files"] = {entry["name"]: entry["sha256"] for entry in manifest["files"]}
        write_json(out / "report.json", report)
        LOG.info("Run artifacts %s", out)
        try:
            report["experiment_code_commit"] = git(CODE_ROOT, "rev-parse", "--verify", "HEAD")
            verify_source(source, config["xpolicylab_commit"])
            verify_files(manifest, model, LOG.info)
            with tempfile.TemporaryDirectory(prefix=out.name + "-", dir=temporary) as run_tmp:
                isolate_process(cache, Path(run_tmp), gpu, config["cpu_threads"])
                previous = Path.cwd()
                os.chdir(run_tmp)
                try:
                    run_inference(config, source, model, out, gpu, report)
                finally:
                    os.chdir(previous)
            report.update(status="passed", phase="completed")
            return 0
        except KeyboardInterrupt:
            report.update(status="interrupted")
            LOG.warning("Interrupted")
            return 130
        except Exception as exc:
            report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
            LOG.exception("Run stopped during %s", report["phase"])
            return 1
        finally:
            report["ended_utc"] = datetime.now(timezone.utc).isoformat()
            report["cpu_peak_rss_bytes"] = rss_bytes()
            write_json(out / "report.json", report)
    finally:
        os.close(lock)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path, help="absolute research workspace")
    parser.add_argument("--gpu-uuid", help="explicitly authorized full NVIDIA GPU UUID, required for --run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="validate pinned files and environment without using CUDA")
    mode.add_argument("--run", action="store_true", help="run the three fixed FP32 inference calls")
    args = parser.parse_args(argv)
    try:
        if args.run and not args.gpu_uuid:
            raise ValueError("--run requires --gpu-uuid")
        gpu = authorized_gpu(args.gpu_uuid, os.environ.get("CUDA_VISIBLE_DEVICES")) if args.gpu_uuid else None
        workspace = args.workspace
        if not workspace.is_absolute() or workspace == Path(workspace.anchor) or not workspace.is_dir():
            raise ValueError("Use the absolute research workspace directory")
        prefix, source, model, cache, temporary, experiments = (
            workspace / path for path in ("envs/xvla", "repos/XPolicyLab", "models/X-VLA-Pt",
                                          "cache/xvla/smoke-inference", "tmp/xvla/smoke-inference",
                                          "experiments/DEPLOY-01B")
        )
        for path in (workspace, prefix, source, model, cache, temporary, experiments, MANIFEST_PATH, CONFIG_PATH):
            check_path(path)
        for path in (prefix, source, model, cache, temporary, experiments):
            if path.is_relative_to(CODE_ROOT) or CODE_ROOT.is_relative_to(path):
                raise RuntimeError("Keep code and workspace runtime directories separate")
        check_environment(prefix)
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        manifest = read_manifest(MANIFEST_PATH)
        if (config["model_revision"] != manifest["revision"] or config["dtype"] != "float32"
                or (config["batch_size"], config["domain_id"], config["steps"], config["warmup_calls"],
                    config["cpu_threads"], config["image_size"]) != (1, 0, 10, 1, 2, 224)):
            raise ValueError("Experiment configuration differs from the fixed DEPLOY-01B protocol")
        if args.dry_run:
            verify_source(source, config["xpolicylab_commit"])
            verify_files(manifest, model, print)
            print(f"XPolicyLab {config['xpolicylab_commit']} and independent strategy environment verified.")
            print(f"Artifacts would be written under {experiments}")
            print("Dry run complete. CUDA was unused and no files were written.")
            return 0
        return run_experiment(config, source, model, manifest, cache, temporary, experiments, gpu)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"X-VLA smoke test stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
