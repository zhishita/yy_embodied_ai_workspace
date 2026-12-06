#!/usr/bin/env python3
"""Download and statically verify the pinned X-VLA-Pt release."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile


CODE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = CODE_ROOT / "configs" / "xvla" / "model-xvla-pt.json"
ENDPOINT = "https://huggingface.co"
DISK_RESERVE = 512 * 1024**2


class ModelError(RuntimeError):
    pass


def read_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[\w-]+/[\w.-]+", manifest["repo_id"]):
        raise ModelError("Invalid model repository ID")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest["revision"]):
        raise ModelError("Model revision must be a full commit ID")
    names = set()
    for entry in manifest["files"]:
        name = entry["name"]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(json|py|safetensors)", name) or name in names:
            raise ModelError(f"Invalid or duplicate model filename: {name}")
        if type(entry["size"]) is not int or entry["size"] <= 0 or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise ModelError(f"Invalid size or SHA256 for {name}")
        names.add(name)
    if "model.safetensors" not in names or not manifest["config_checks"].keys() <= names:
        raise ModelError("Manifest is missing the weights or a checked configuration")
    return manifest


def check_path(path: Path) -> None:
    if path.resolve() != path:
        raise ModelError(f"Path must not resolve through a link: {path}")


def check_download_tree(root: Path) -> None:
    # The Hub client may reopen an incomplete file. Refuse path aliases and
    # shared inodes throughout its dedicated writable trees before using them.
    for path in root.rglob("*"):
        check_path(path)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise ModelError(f"Unexpected shared or special file: {path}")


def check_target(model: Path, manifest: dict) -> None:
    if not model.exists():
        return
    names = {entry["name"] for entry in manifest["files"]}
    for path in model.iterdir():
        check_path(path)
        if path.name not in names or not path.is_file():
            raise ModelError(f"Unexpected model directory entry: {path.name}")


def matches_file(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest() == entry["sha256"]


def check_configs(manifest: dict, model: Path) -> None:
    for name, fields in manifest["config_checks"].items():
        contents = json.loads((model / name).read_text(encoding="utf-8"))
        for key, expected in fields.items():
            observed = contents
            for part in key.split("."):
                observed = observed.get(part) if isinstance(observed, dict) else None
            if observed != expected:
                raise ModelError(f"{name} has an unexpected value for {key}")


def verify_files(manifest: dict, model: Path, report) -> None:
    check_target(model, manifest)
    for entry in manifest["files"]:
        name = entry["name"]
        if not matches_file(model / name, entry):
            raise ModelError(f"{name}: missing file, size mismatch or SHA256 mismatch")
        report(f"Verified {name} {entry['size']} bytes sha256:{entry['sha256']}")
    check_configs(manifest, model)
    report("Pinned model files and configuration fields verified.")


def download_files(manifest: dict, model: Path, staging: Path, hub: Path, fetch, report) -> None:
    check_target(model, manifest)
    pending = []
    for entry in manifest["files"]:
        name = entry["name"]
        final = model / name
        staged = staging / name
        if matches_file(final, entry):
            report(f"Reused verified {name} sha256:{entry['sha256']}")
        elif matches_file(staged, entry):
            staged.replace(final)
            report(f"Recovered verified {name} sha256:{entry['sha256']}")
        else:
            pending.append(entry)

    if pending:
        required = sum(entry["size"] for entry in pending) + DISK_RESERVE
        free = shutil.disk_usage(staging).free
        report(f"Disk check: {free} bytes free, {required} bytes required for remaining files and reserve.")
        if free < required:
            raise ModelError("Insufficient free space for the remaining model files")

    for entry in pending:
        name = entry["name"]
        staged = staging / name
        # Retain the Hub client's .incomplete data, but never reuse a completed
        # staging file that failed verification.
        staged.unlink(missing_ok=True)
        report(f"Downloading {name} ({entry['size']} bytes)")
        try:
            result = fetch(
                repo_id=manifest["repo_id"], revision=manifest["revision"], filename=name,
                endpoint=ENDPOINT, token=False, cache_dir=hub, local_dir=staging,
            )
        except Exception as exc:
            raise ModelError(f"{name}: download failed ({type(exc).__name__})") from None
        check_path(staged)
        if Path(result).resolve() != staged or not matches_file(staged, entry):
            staged.unlink(missing_ok=True)
            raise ModelError(f"{name}: downloaded file failed integrity verification")
        staged.replace(model / name)
        report(f"Verified {name} {entry['size']} bytes sha256:{entry['sha256']}")

    check_configs(manifest, model)
    report("Pinned model files and configuration fields verified.")


def download_environment(cache: Path, temp: Path) -> None:
    for key in tuple(os.environ):
        if key.startswith(("HF_", "HUGGINGFACE_", "HUGGING_FACE_", "XET_", "TRANSFORMERS_")):
            del os.environ[key]
    locations = {
        "HOME": cache / "home",
        "XDG_CACHE_HOME": cache / "xdg" / "cache",
        "XDG_CONFIG_HOME": cache / "xdg" / "config",
        "XDG_DATA_HOME": cache / "xdg" / "data",
        "XDG_STATE_HOME": cache / "xdg" / "state",
        "HF_HOME": cache / "hf",
        "HF_HUB_CACHE": cache / "hf" / "hub",
        "HF_XET_CACHE": cache / "hf" / "xet",
        "TMPDIR": temp,
    }
    for key, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(
        TMP=str(temp), TEMP=str(temp), CUDA_VISIBLE_DEVICES="", NETRC=os.devnull,
        HF_HUB_OFFLINE="0", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DOWNLOAD_TIMEOUT="60",
    )
    tempfile.tempdir = str(temp)


def run_download(workspace: Path, model: Path, cache: Path, tmp: Path, logs: Path, manifest: dict) -> None:
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 10)
            or Path(sys.prefix).resolve() != workspace / "envs" / "xvla"
            or not sys.flags.isolated or not sys.dont_write_bytecode):
        raise ModelError("Run --download with the workspace's Linux envs/xvla/bin/python 3.10 and -I -B")

    import fcntl

    os.umask(0o077)
    cache.mkdir(parents=True, exist_ok=True)
    lock = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ModelError("Another model download is using this workspace") from None
        staging = cache / "staging"
        for path in (cache, tmp, logs):
            check_download_tree(path)
        check_target(model, manifest)
        for path in (model, staging, tmp, logs):
            path.mkdir(parents=True, exist_ok=True)
        if model.stat().st_dev != staging.stat().st_dev:
            raise ModelError("The model directory and download staging must share a filesystem for atomic promotion")

        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="run.", suffix=".log",
                                         dir=logs, delete=False) as log:
            print(f"Download log: {log.name}", flush=True)

            def report(message: str) -> None:
                print(message, flush=True)
                print(datetime.now(timezone.utc).isoformat(), message, file=log, flush=True)

            report(f"Model {manifest['repo_id']} @ {manifest['revision']}")
            report(f"Model target {model}")
            report(f"Download staging {staging} and cache {cache}")
            report(f"Temporary files {tmp}")
            try:
                download_environment(cache, tmp)
                from huggingface_hub import __version__, hf_hub_download

                report(f"huggingface_hub {__version__} uses anonymous HTTP and downloads one file at a time.")
                download_files(manifest, model, staging, cache / "hf" / "hub", hf_hub_download, report)
            except KeyboardInterrupt:
                report("Interrupted. Rerun --download to resume.")
                raise
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                report(f"Download stopped: {exc}")
                raise
    finally:
        os.close(lock)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="absolute research workspace path")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="show the offline plan without writing")
    modes.add_argument("--download", action="store_true", help="fetch and verify the pinned files")
    modes.add_argument("--verify", action="store_true", help="verify existing files offline without writing")
    args = parser.parse_args(argv)
    try:
        workspace = args.workspace
        if not workspace.is_absolute() or workspace == Path(workspace.anchor) or not workspace.is_dir():
            raise ModelError("Use an existing absolute project workspace")
        check_path(workspace)
        check_path(MANIFEST_PATH)
        manifest = read_manifest(MANIFEST_PATH)
        model = workspace / "models" / "X-VLA-Pt"
        cache = workspace / "cache" / "xvla" / "model-download"
        tmp = workspace / "tmp" / "xvla" / "model-download"
        logs = workspace / "logs" / "xvla" / "model-download"
        for path in (model, cache, tmp, logs):
            check_path(path)
            if path.is_relative_to(CODE_ROOT) or CODE_ROOT.is_relative_to(path):
                raise ModelError("The code checkout must be separate from model and runtime directories")

        if args.dry_run:
            total = sum(entry["size"] for entry in manifest["files"])
            volume = next(path for path in (model, *model.parents) if path.is_dir())
            print(f"Model {manifest['repo_id']} @ {manifest['revision']}")
            for path in (model, cache, tmp, logs):
                print(path)
            for entry in manifest["files"]:
                print(f"{entry['name']} {entry['size']} bytes sha256:{entry['sha256']}")
            print(f"Payload {total} bytes. First download requires {total + DISK_RESERVE} bytes free.")
            print(f"Available at {volume}: {shutil.disk_usage(volume).free} bytes")
        elif args.verify:
            print(f"Model {manifest['repo_id']} @ {manifest['revision']}")
            verify_files(manifest, model, print)
        else:
            run_download(workspace, model, cache, tmp, logs, manifest)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, ImportError) as exc:
        print(f"Model operation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
