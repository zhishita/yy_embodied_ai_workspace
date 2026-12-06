#!/usr/bin/env python3
"""Read authorized RoboDojo compatibility metadata without running the simulator."""

import sys

sys.dont_write_bytecode = True

import argparse
from email.parser import BytesHeaderParser
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
from urllib.parse import unquote


BASELINE_PATH = Path(__file__).resolve().parents[1] / "configs" / "robodojo" / "eval-01a-baseline.json"
METADATA_LIMIT = 2 * 1024**2


class BlockedPath(ValueError):
    """The requested metadata cannot be read within the declared boundary."""


def row(item: str, status: str, expected, observed=None, detail: str = "") -> dict:
    return {"item": item, "status": status, "expected": expected, "observed": observed, "detail": detail}


def guarded(path: Path, kind: str | None = None):
    if not path.is_absolute() or ".." in path.parts:
        raise BlockedPath("An absolute path without parent traversal is required.")
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise BlockedPath("A path component is a symbolic link or reparse point. Supply the approved real path.")
    if (kind == "directory" and not stat.S_ISDIR(info.st_mode)) or (kind == "file" and not stat.S_ISREG(info.st_mode)):
        raise BlockedPath(f"Expected a regular {kind}.")
    return info


def read_bytes(path: Path, limit: int = METADATA_LIMIT, *, prefix_only: bool = False) -> bytes:
    guarded(path, "file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise BlockedPath("Metadata is not a regular file.")
        data = stream.read(limit if prefix_only else limit + 1)
    if len(data) > limit:
        raise BlockedPath("File exceeds the metadata size limit.")
    return data


def read_optional(path: Path) -> bytes | None:
    try:
        return read_bytes(path)
    except FileNotFoundError:
        return None


def version_tuple(version: str) -> tuple[int, ...] | None:
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,5}", version):
        return None
    parts = [int(part) for part in version.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def compare_version(expected: str, observed: str) -> str:
    if expected == "present" or expected == observed:
        return "MATCH"
    base, _, local = observed.partition("+")
    actual = version_tuple(base)
    if expected.startswith((">=", "<")):
        if actual is None:
            return "UNKNOWN"
        for bound in expected.split(","):
            if bound.startswith(">=") and actual < version_tuple(bound[2:]):
                return "MISMATCH"
            if bound.startswith("<") and actual >= version_tuple(bound[1:]):
                return "MISMATCH"
        return "MATCH"
    if expected.endswith("+cu128"):
        if actual == version_tuple(expected.split("+")[0]):
            if not local:
                return "UNKNOWN"
            return "MATCH" if local.lower() == "cu128" else "MISMATCH"
        return "MISMATCH"
    return "MATCH" if actual is not None and actual == version_tuple(expected) else "MISMATCH"


def python_check(prefix: Path, minor: str) -> dict:
    versions = set()
    try:
        guarded(prefix, "directory")
        venv_file = read_optional(prefix / "pyvenv.cfg")
        if venv_file is not None:
            version = re.search(rb"(?m)^\s*version(?:_info)?\s*=\s*(\d+\.\d+(?:\.\d+)?)", venv_file)
            if version:
                versions.add(version.group(1).decode("ascii"))
        conda = prefix / "conda-meta"
        try:
            guarded(conda, "directory")
        except FileNotFoundError:
            pass
        else:
            for entry in conda.glob("python-*.json"):
                package = json.loads(read_bytes(entry))
                if package.get("name") == "python" and version_tuple(package.get("version", "")) is not None:
                    versions.add(package["version"])
    except FileNotFoundError:
        return row("Python", "UNKNOWN", minor, detail="The supplied environment prefix was not found.")
    except (OSError, BlockedPath) as exc:
        return row("Python", "BLOCKED", minor, detail=f"Cannot safely read Python metadata ({type(exc).__name__}).")
    except (ValueError, TypeError, AttributeError):
        return row("Python", "UNKNOWN", minor, detail="The available Python metadata could not be interpreted.")
    if len(versions) != 1:
        return row("Python", "UNKNOWN", minor, sorted(versions) or None, "Missing or conflicting environment metadata.")
    version = versions.pop()
    status = "MATCH" if ".".join(version.split(".")[:2]) == minor else "MISMATCH"
    return row("Python", status, minor, version, "Environment metadata only. The target interpreter was not executed.")


def package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def package_checks(site: Path, required: dict, origins: dict | None = None) -> dict:
    names = {package_name(name): name for name in required}
    records = {name: [] for name in required}
    blocked = set()
    try:
        guarded(site, "directory")
        entries = list(site.iterdir())
    except FileNotFoundError:
        return {n: row(n, "UNKNOWN", v, detail="The authorized site-packages directory was not found.")
                for n, v in required.items()}
    except (OSError, BlockedPath):
        return {n: row(n, "BLOCKED", v, detail="Cannot safely read the authorized site-packages directory.")
                for n, v in required.items()}

    for entry in entries:
        stem, _, suffix = entry.name.rpartition(".")
        if suffix not in {"dist-info", "egg-info"}:
            continue
        stem_name = re.split(r"-(?=\d)", stem, maxsplit=1)[0]
        name = names.get(package_name(stem_name))
        if name is None:
            continue
        try:
            info = guarded(entry)
            if suffix == "dist-info":
                metadata = entry / "METADATA"
            else:
                metadata = entry / "PKG-INFO" if stat.S_ISDIR(info.st_mode) else entry
            headers = BytesHeaderParser().parsebytes(read_bytes(metadata))
            version = headers.get("Version")
            if package_name(headers.get("Name", "")) != package_name(name) or not version:
                records[name].append((None, None))
            else:
                direct = entry / "direct_url.json" if suffix == "dist-info" else None
                records[name].append((version, direct))
        except FileNotFoundError:
            records[name].append((None, None))
        except (OSError, BlockedPath):
            blocked.add(name)
    checks = {}
    for name, expected in required.items():
        found = records[name]
        if name in blocked:
            checks[name] = row(name, "BLOCKED", expected, detail="Package metadata is linked or unreadable.")
        elif len(found) != 1 or found[0][0] is None:
            versions = [version for version, _ in found if version is not None]
            checks[name] = row(name, "UNKNOWN", expected, versions or None, "Missing, incomplete or duplicate metadata.")
        else:
            version, direct = found[0]
            checks[name] = row(name, compare_version(expected, version), expected, version, "Local package metadata.")
            if origins is not None and direct is not None and name in {"isaaclab", "nvidia-curobo"}:
                try:
                    raw = read_optional(direct)
                    origins[name] = json.loads(raw) if raw else None
                except (OSError, BlockedPath):
                    origins[name] = "BLOCKED"
                except ValueError:
                    origins[name] = None
    return checks


def local_git_dir(source: Path, superproject: Path | None) -> Path:
    guarded(source, "directory")
    dotgit = source / ".git"
    if stat.S_ISDIR(guarded(dotgit).st_mode):
        git_dir = dotgit
    else:
        if superproject is None or not source.is_relative_to(superproject):
            raise BlockedPath("An external Git metadata pointer requires the authorized RoboDojo superproject.")
        pointer = read_bytes(dotgit, 8192).decode("utf-8").strip()
        if not pointer.startswith("gitdir: "):
            raise BlockedPath("Unrecognized Git metadata pointer.")
        git_dir = Path(os.path.normpath(source / pointer.removeprefix("gitdir: ")))
        modules = superproject / ".git" / "modules"
        if not git_dir.is_relative_to(modules) or git_dir == modules:
            raise BlockedPath("Git metadata pointer leaves the authorized submodule metadata tree.")
    guarded(git_dir, "directory")
    for relative in ("HEAD", "packed-refs", "refs", "objects", "commondir", "objects/info/alternates"):
        try:
            guarded(git_dir / relative)
        except FileNotFoundError:
            continue
        if relative in {"commondir", "objects/info/alternates"}:
            raise BlockedPath("External or shared Git storage is outside this metadata inspection.")
    for name in ("config", "config.worktree"):
        raw = read_optional(git_dir / name)
        if raw and re.search(rb"(?im)^\s*\[\s*include(?:if)?\b", raw):
            raise BlockedPath("Repository configuration includes another file outside the inspected metadata set.")
    return git_dir


def git_check(item: str, source: Path | None, expected: str, superproject: Path | None) -> dict:
    if source is None:
        return row(item, "UNKNOWN", expected, detail="No authorized source checkout supplied.")
    try:
        local_git_dir(source, superproject)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0",
                   GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", LC_ALL="C")
        result = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "-C", str(source), "rev-parse", "--verify", "HEAD^{commit}"],
            check=False, capture_output=True, text=True, env=env, timeout=10,
        )
    except (BlockedPath, PermissionError) as exc:
        return row(item, "BLOCKED", expected, detail=str(exc) if isinstance(exc, BlockedPath) else "Git metadata is inaccessible.")
    except (OSError, ValueError, subprocess.SubprocessError):
        return row(item, "UNKNOWN", expected, detail="The supplied local Git metadata could not be checked.")
    if "dubious ownership" in result.stderr.lower() or "unsafe repository" in result.stderr.lower():
        return row(item, "BLOCKED", expected, detail="Git refused the checkout on ownership grounds.")
    revision = result.stdout.strip()
    if result.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", revision):
        return row(item, "UNKNOWN", expected, detail="Git could not verify a local commit.")
    return row(item, "MATCH" if revision == expected else "MISMATCH", expected, revision,
               "Local Git HEAD only. This does not establish a clean worktree or importability.")


def binding_check(name: str, package: dict, origin, source: Path | None, revision: dict, pin: dict) -> dict:
    item = f"{name} package provenance"
    if origin == "BLOCKED" or package["status"] == "BLOCKED" or revision["status"] == "BLOCKED":
        return row(item, "BLOCKED", pin["commit"], detail="Package origin or supplied checkout is blocked.")
    if package["status"] == "MISMATCH":
        return row(item, "MISMATCH", pin["commit"], detail="Installed package version does not match the baseline.")
    if isinstance(origin, dict) and package["status"] == "MATCH":
        url = origin.get("url", "")
        vcs = origin.get("vcs_info") or {}
        if not isinstance(url, str):
            return row(item, "UNKNOWN", pin["commit"], detail="Package origin URL is not valid metadata.")
        if (isinstance(vcs, dict) and vcs.get("vcs") == "git"
                and url.lower().rstrip("/").removesuffix(".git") == pin["url"].lower()):
            commit = vcs.get("commit_id")
            if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit):
                return row(item, "MATCH" if commit == pin["commit"] else "MISMATCH", pin["commit"], commit,
                           "Recorded PEP 610 Git origin.")
        directory = origin.get("dir_info")
        if source is not None and isinstance(directory, dict) and directory.get("editable") is True:
            expected = (source / pin["editable_subdir"]).as_uri()
            if unquote(url).rstrip("/") == unquote(expected).rstrip("/") and revision["observed"]:
                try:
                    guarded(source / pin["editable_subdir"], "directory")
                except (OSError, BlockedPath):
                    return row(item, "BLOCKED", pin["commit"], detail="Editable install target is inaccessible or linked.")
                return row(item, revision["status"], pin["commit"], revision["observed"],
                           "Editable metadata refers to the authorized Git checkout.")
    return row(item, "UNKNOWN", pin["commit"], detail="No verified binding between the package and a pinned source checkout.")


def directory_check(item: str, root: Path | None, markers: list[str]) -> dict:
    if root is None:
        return row(item, "UNKNOWN", markers, detail="No authorized directory supplied.")
    try:
        guarded(root, "directory")
        missing = []
        for marker in markers:
            try:
                guarded(root / marker, "directory")
            except FileNotFoundError:
                missing.append(marker)
        if missing:
            return row(item, "MISMATCH", markers, detail="Missing marker directories: " + ", ".join(missing))
    except FileNotFoundError:
        return row(item, "MISMATCH", markers, detail="The supplied directory does not exist.")
    except (OSError, BlockedPath):
        return row(item, "BLOCKED", markers, detail="Directory or marker is inaccessible or linked.")
    return row(item, "MATCH", markers, detail="Directory and named markers exist. Contents and reuse remain unverified.")


def isaacsim_bundle(root: Path | None) -> dict:
    expected = "5.1.0"
    if root is None:
        return row("Isaac Sim binary bundle", "UNKNOWN", expected, detail="No authorized installation path supplied.")
    try:
        guarded(root, "directory")
        raw = read_optional(root / "VERSION") or b""
        match = re.match(rb"\s*(\d+\.\d+\.\d+(?:\.\d+)?)(?![\d.]|[-._]?(?:rc|alpha|beta|dev))", raw, re.I)
        if match is not None:
            version = match.group(1).decode("ascii")
            return row("Isaac Sim binary bundle", compare_version(expected, version), expected, version,
                       "VERSION metadata only. Python binding and read-only reuse remain unverified.")
    except FileNotFoundError:
        return row("Isaac Sim binary bundle", "MISMATCH", expected, detail="Supplied installation directory not found.")
    except (OSError, BlockedPath):
        return row("Isaac Sim binary bundle", "BLOCKED", expected, detail="Installation metadata is inaccessible or linked.")
    return row("Isaac Sim binary bundle", "UNKNOWN", expected, detail="A readable VERSION marker could not be identified.")


def asset_probe(index: int, path: Path, roots: tuple) -> dict:
    item = f"Asset sample {index}"
    expected = "non-empty file under an authorized asset root"
    if not any(root is not None and path != root and path.is_relative_to(root) for root in roots):
        return row(item, "BLOCKED", expected, detail="Sample path is outside the supplied asset roots.")
    try:
        info = guarded(path, "file")
        header = read_bytes(path, 128, prefix_only=True)
    except FileNotFoundError:
        return row(item, "MISMATCH", expected, detail="Sample is missing.")
    except (OSError, BlockedPath):
        return row(item, "BLOCKED", expected, detail="Sample is inaccessible or linked.")
    if not header or header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return row(item, "MISMATCH", expected, info.st_size, "Empty file or unresolved Git LFS pointer.")
    return row(item, "MATCH", expected, info.st_size, "Sample logical bytes measured. USD references remain unverified.")


def platform_checks(baseline: dict) -> list[dict]:
    platform_rules = baseline["platform"]
    groups = baseline["system_packages"]
    linux = sys.platform == "linux"
    machine = platform.machine().lower()
    host = row("Host architecture", "MATCH" if linux and machine == platform_rules["linux_arch"] else "MISMATCH",
               "Linux x86_64", f"{sys.platform} {machine}")
    checks = [host]
    if not linux:
        return checks + [row("Linux system and GPU driver metadata", "UNKNOWN", "Linux host", detail="Probe is running elsewhere.")]
    try:
        os_release = platform.freedesktop_os_release()
        distro = os_release.get("ID")
        version = os_release.get("VERSION_ID")
        supported = distro == "ubuntu" and version in platform_rules["ubuntu_versions"]
        checks.append(row("Host distribution", "MATCH" if supported else "MISMATCH", platform_rules["ubuntu_versions"],
                          f"{distro} {version}", "Isaac Sim 5.1 Linux support reference."))
    except OSError:
        checks.append(row("Host distribution", "UNKNOWN", platform_rules["ubuntu_versions"]))
    driver = None
    try:
        data = read_optional(Path("/proc/driver/nvidia/version")) or b""
        found = re.search(rb"Kernel Module\s+([0-9]+(?:\.[0-9]+)+)", data)
        driver = found.group(1).decode("ascii") if found else None
    except (OSError, BlockedPath):
        pass
    minimum = platform_rules["robodojo_docker_cuda_driver_branch"]
    driver_status = "UNKNOWN" if driver is None else ("MATCH" if int(driver.split(".")[0]) >= minimum else "MISMATCH")
    checks.append(row("NVIDIA driver CUDA reference", driver_status, f"{minimum}.x or newer", driver,
                      "RoboDojo Docker driver reference. Read from kernel metadata without querying a GPU."))
    tested = platform_rules["isaacsim_tested_linux_driver"]
    checks.append(row("Isaac Sim tested Linux driver", "MATCH" if driver == tested else "UNKNOWN", tested, driver,
                      "A different version needs RTX validation. This check does not initialize the driver."))
    icd_candidates = (
        Path("/etc/vulkan/icd.d/nvidia_icd.json"),
        Path("/usr/share/vulkan/icd.d/nvidia_icd.json"),
        Path("/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json"),
    )
    count, inaccessible = 0, False
    for candidate in icd_candidates:
        try:
            raw = read_optional(candidate)
            if raw and "nvidia" in str(json.loads(raw)["ICD"]["library_path"]).lower():
                count += 1
        except (OSError, ValueError, TypeError, KeyError):
            inaccessible = True
    checks.append(row("NVIDIA Vulkan ICD metadata", "BLOCKED" if inaccessible else ("MATCH" if count == 1 else "UNKNOWN"),
                      "one NVIDIA manifest in the checked locations", count,
                      "Named system JSON manifests only. No loader, renderer or physical GPU was queried."))

    names = sorted({name for group in groups.values() for name in group})
    try:
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Package}\t${Architecture}\t${db:Status-Status}\t${Version}\n", *names],
            env=os.environ | {"LC_ALL": "C"}, capture_output=True, text=True, check=False, timeout=10,
        )
        installed = {}
        if result.returncode in (0, 1):
            for line in result.stdout.splitlines():
                fields = line.split("\t")
                if len(fields) == 4 and fields[1] in {"amd64", "all"} and fields[2] == "installed":
                    installed[fields[0]] = fields[3]
        available = result.returncode in (0, 1)
    except (OSError, subprocess.SubprocessError):
        installed, available = {}, False
    for group, members in groups.items():
        for name in members:
            observed = installed.get(name)
            status = "MATCH" if observed else ("MISMATCH" if available else "UNKNOWN")
            checks.append(row(f"system:{name}", status, group, observed, "Read-only dpkg package metadata."))
    return checks


def disk_report(workspace: Path, baseline: dict, asset_bytes: int | None) -> dict:
    disk = shutil.disk_usage(workspace)
    plans = []
    for source in baseline["disk_plans"]:
        plan = dict(source)
        if plan["plan"] == "docker":
            plan["build_free_bytes_floor"] = plan["build_free_gb_at_least"] * 10**9
            plan["space_status"] = "UNKNOWN"
            plan["space_detail"] = "Docker storage was not inspected and may be on another filesystem."
        elif plan["plan"] == "isolated_native_with_asset_copy" and asset_bytes is None:
            plan["space_status"] = "UNKNOWN"
            plan["space_detail"] = "The asset copy size has not been measured."
        else:
            extra = asset_bytes if plan["plan"] == "isolated_native_with_asset_copy" else 0
            low, high = [size * 1024**3 + extra for size in plan["additional_gib"]]
            plan["estimated_additional_bytes_range"] = [low, high]
            plan["space_status"] = "MATCH" if disk.free >= high else ("MISMATCH" if disk.free < low else "UNKNOWN")
            plan["space_detail"] = "Estimated range compared with measured filesystem free bytes. Quota remains unverified."
        plans.append(plan)
    return {
        "workspace_filesystem": {"kind": "MEASURED", "free_bytes": disk.free, "total_bytes": disk.total},
        "workspace_quota": {"kind": "UNKNOWN", "detail": "Filesystem free space is not a per-user or project quota."},
        "operator_measured_asset_bytes": asset_bytes,
        "plans": plans,
    }


def inspect_environment(args, baseline: dict) -> dict:
    guarded(args.workspace, "directory")
    site = args.site_packages or args.env_prefix / "lib" / f"python{baseline['python_minor']}" / "site-packages"
    if not site.is_relative_to(args.env_prefix):
        raise BlockedPath("The explicit site-packages path must be inside the authorized environment prefix.")
    origins = {}
    packages = package_checks(site, baseline["packages"] | {
        name: baseline["packages"]["isaacsim"] for name in baseline["isaacsim_extension_metadata"]
    }, origins)
    python = python_check(args.env_prefix, baseline["python_minor"])
    compatibility = [python, *packages.values()]
    robodojo = args.robodojo_source
    submodules = baseline["submodules"]
    checks = [*compatibility, git_check("RoboDojo source", robodojo, baseline["robodojo"]["commit"], None)]
    for name, provided in (("isaaclab", args.isaaclab_source), ("nvidia-curobo", args.curobo_source),
                           ("XPolicyLab", args.xpolicylab_source)):
        pin = submodules[name]
        source = provided if provided is not None else (robodojo / pin["path"] if robodojo is not None else None)
        revision = git_check(f"{name} source", source, pin["commit"], robodojo)
        checks.append(revision)
        if name in packages:
            binding = binding_check(name, packages[name], origins.get(name), source, revision, pin)
            checks.append(binding)
            compatibility.extend((revision, binding))
    checks.append(isaacsim_bundle(args.isaac_sim_root))
    for label, root in (("RoboDojo", args.assets_root), ("Isaac Sim USD mirror", args.isaac_assets_root)):
        markers = baseline["asset_directories"][label]
        checks.append(directory_check(f"{label} assets layout", root, markers))
        if label == "RoboDojo" and checks[-1]["status"] == "MATCH":
            try:
                version = json.loads(read_optional(root / "ASSET_VERSION.json") or b"{}").get("version")
                if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_.+\-]{1,80}", version):
                    version = None
                checks.append(row("RoboDojo assets provenance", "UNKNOWN", "verified task asset set", version,
                                  "Local marker only. No remote lookup, LFS closure or reference resolution."))
            except (OSError, BlockedPath):
                checks.append(row("RoboDojo assets provenance", "BLOCKED", "readable version marker"))
            except (ValueError, AttributeError):
                checks.append(row("RoboDojo assets provenance", "UNKNOWN", "valid version marker"))
    for index, root in enumerate(args.cache_root, 1):
        check = directory_check(f"Shared cache candidate {index}", root, [])
        if check["status"] == "MATCH":
            check.update(status="UNKNOWN", detail="Directory exists. Cache compatibility is unverified and write reuse is blocked.")
        checks.append(check)
    for index, path in enumerate(args.asset_probe, 1):
        checks.append(asset_probe(index, path, (args.assets_root, args.isaac_assets_root)))
    checks.extend(platform_checks(baseline))
    if any(item["status"] in {"MISMATCH", "BLOCKED"} for item in compatibility):
        reuse = "BLOCKED"
    elif any(item["status"] == "UNKNOWN" for item in compatibility):
        reuse = "UNKNOWN"
    else:
        reuse = "MATCH"
    checks.extend((
        row("Existing simulator stack metadata", reuse, "Pinned dependency versions and provenance",
            detail="A match establishes metadata alignment only."),
        row("CUDA compute and physics device", "UNKNOWN", "authorized UUID and namespace-local CUDA ordinal",
            detail="No GPU query or CUDA initialization. The approved mapping must be proven before execution."),
        row("Vulkan and RTX render device", "BLOCKED", "one authorized physical device for RTX",
            detail="CUDA masking and Vulkan ICD selection alone do not establish the RTX device mapping."),
        row("Docker headless RTX", "BLOCKED", "verified single-card visibility and isolated writable storage",
            detail="Fixed upstream Docker RTX instructions require all GPUs. No authorized single-card proof."),
    ))
    return {"phase": "EVAL-01A", "checks": checks, "disk": disk_report(args.workspace, baseline, args.measured_asset_bytes)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="approved research workspace for the disk-space check")
    parser.add_argument("--env-prefix", type=Path, required=True, help="authorized existing simulation environment prefix")
    parser.add_argument("--site-packages", type=Path, help="optional authorized subdirectory of the environment prefix")
    for option in ("robodojo-source", "isaaclab-source", "curobo-source", "xpolicylab-source", "isaac-sim-root",
                   "assets-root", "isaac-assets-root"):
        parser.add_argument(f"--{option}", type=Path, help="optional authorized real directory")
    parser.add_argument("--cache-root", type=Path, action="append", default=[], help="optional authorized cache. Repeat as needed.")
    parser.add_argument("--asset-probe", type=Path, action="append", default=[],
                        help="specific approved file within a supplied asset root. Repeat as needed.")
    parser.add_argument("--measured-asset-bytes", type=int, help="optional asset size already measured by the authorized operator")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON on stdout")
    args = parser.parse_args(argv)
    if args.measured_asset_bytes is not None and args.measured_asset_bytes < 0:
        parser.error("--measured-asset-bytes must be non-negative")
    try:
        baseline = json.loads(read_bytes(BASELINE_PATH))
        report = inspect_environment(args, baseline)
    except (OSError, ValueError) as exc:
        print(f"Preflight could not complete ({type(exc).__name__}). "
              + (str(exc) if isinstance(exc, BlockedPath) else "Check the supplied paths and the baseline."),
              file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for check in report["checks"]:
            print(f"{check['status']:8} {check['item']} | expected {check['expected']} | "
                  f"observed {check['observed']} | {check['detail']}")
        print(json.dumps(report["disk"], indent=2))
    return 0


if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.no_site):
        sys.exit("Run this metadata-only tool with Python -I -S -B.")
    sys.exit(main())
