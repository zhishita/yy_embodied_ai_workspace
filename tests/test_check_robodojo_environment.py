from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import check_robodojo_environment as preflight


class RoboDojoEnvironmentTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(__file__).resolve().parents[1] / "tmp"
        tmp.mkdir(exist_ok=True)
        fixture = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name).resolve()
        self.prefix = self.root / "env"
        self.site = self.prefix / "lib" / "python3.11" / "site-packages"
        self.site.mkdir(parents=True)

    def metadata(self, name, version, origin=None):
        folder = self.site / f"{name.replace('-', '_')}-{version}.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
        if origin is not None:
            (folder / "direct_url.json").write_text(json.dumps(origin), encoding="utf-8")

    def test_version_and_compute_build_results(self):
        compare = preflight.compare_version
        self.assertEqual(compare("2.7.0+cu128", "2.10.0"), "MISMATCH")
        self.assertEqual(compare("0.22.0+cu128", "0.22.0"), "UNKNOWN")
        self.assertEqual(compare("0.22.0+cu128", "0.22.0+cpu"), "MISMATCH")
        self.assertEqual(compare("5.1.0", "5.1.0.0"), "MATCH")
        self.assertEqual(compare(">=1.18,<1.22", "1.21.3"), "MATCH")
        self.assertEqual(compare(">=1.18,<1.22", "1.22"), "MISMATCH")

    def test_python_read_from_metadata(self):
        conda = self.prefix / "conda-meta"
        conda.mkdir()
        (conda / "python-3.11.15-test.json").write_text(
            '{"name": "python", "version": "3.11.15"}', encoding="utf-8"
        )
        result = preflight.python_check(self.prefix, "3.11")
        self.assertEqual((result["status"], result["observed"]), ("MATCH", "3.11.15"))
        (self.prefix / "pyvenv.cfg").write_text("version = 3.10.14\n", encoding="utf-8")
        self.assertEqual(preflight.python_check(self.prefix, "3.11")["status"], "UNKNOWN")

    def test_package_metadata_only_and_duplicate_detection(self):
        self.metadata("warp-lang", "1.11.0")
        self.metadata("warp-lang", "1.12.0")
        self.metadata("torch", "2.10.0")
        (self.site / "startup.pth").write_text("import never_run_this_file\n", encoding="utf-8")
        observations = preflight.package_checks(self.site, {"warp-lang": "1.11.0", "torch": "2.7.0+cu128"})
        self.assertEqual(observations["warp-lang"]["status"], "UNKNOWN")
        self.assertEqual(observations["torch"]["status"], "MISMATCH")

    def test_package_version_alone_does_not_prove_submodule_provenance(self):
        revision = "a" * 40
        target = self.root / "lab" / "source" / "isaaclab"
        target.mkdir(parents=True)
        self.metadata("isaaclab", "0.54.3", {"url": target.as_uri(), "dir_info": {"editable": True}})
        origins = {}
        package = preflight.package_checks(self.site, {"isaaclab": "0.54.3"}, origins)["isaaclab"]
        pin = {"commit": revision, "url": "https://example.invalid/lab", "editable_subdir": "source/isaaclab"}
        git = preflight.row("source", "MATCH", revision, revision)
        self.assertEqual(preflight.binding_check("isaaclab", package, None, target.parents[1], git, pin)["status"], "UNKNOWN")
        self.assertEqual(preflight.binding_check("isaaclab", package, origins["isaaclab"], target.parents[1], git, pin)["status"],
                         "MATCH")

    def test_asset_sample_detects_lfs_pointer_and_refuses_other_roots(self):
        assets = self.root / "assets"
        assets.mkdir()
        sample = assets / "robot.usd"
        sample.write_text("version https://git-lfs.github.com/spec/v1\n", encoding="ascii")
        self.assertEqual(preflight.asset_probe(1, sample, (assets, None))["status"], "MISMATCH")
        self.assertEqual(preflight.asset_probe(1, sample, (self.prefix, None))["status"], "BLOCKED")
        sample.write_bytes(b"synthetic asset header")
        self.assertEqual(preflight.asset_probe(1, sample, (assets, None))["status"], "MATCH")

    def test_dubious_ownership_is_blocked_and_never_overridden(self):
        repo = self.root / "repo"
        (repo / ".git").mkdir(parents=True)
        pin = "a" * 40
        result = subprocess.CompletedProcess([], 128, "", "fatal: detected dubious ownership")
        with patch.object(preflight.subprocess, "run", return_value=result) as invoked:
            check = preflight.git_check("Isaac Lab source", repo, pin, None)
        self.assertEqual(check["status"], "BLOCKED")
        command = invoked.call_args.args[0]
        self.assertNotIn("safe.directory", " ".join(command))
        self.assertEqual(invoked.call_args.kwargs["env"]["GIT_ALLOW_PROTOCOL"], "")

    def test_unapproved_git_metadata_pointer_is_blocked_before_git(self):
        repo = self.root / "repo"
        repo.mkdir()
        (repo / ".git").write_text("gitdir: ../other/metadata\n", encoding="utf-8")
        with patch.object(preflight.subprocess, "run") as invoked:
            result = preflight.git_check("cuRobo source", repo, "a" * 40, None)
        self.assertEqual(result["status"], "BLOCKED")
        invoked.assert_not_called()

    def test_approved_submodule_pointer_uses_normal_git_ownership_check(self):
        superproject = self.root / "RoboDojo"
        repo = superproject / "third_party" / "curobo"
        gitdir = superproject / ".git" / "modules" / "third_party" / "curobo"
        repo.mkdir(parents=True)
        gitdir.mkdir(parents=True)
        (repo / ".git").write_text("gitdir: ../../.git/modules/third_party/curobo\n", encoding="utf-8")
        pin = "a" * 40
        result = subprocess.CompletedProcess([], 0, pin + "\n", "")
        with patch.object(preflight.subprocess, "run", return_value=result) as invoked:
            check = preflight.git_check("cuRobo source", repo, pin, superproject)
        self.assertEqual(check["status"], "MATCH")
        self.assertNotIn("--git-dir", " ".join(invoked.call_args.args[0]))

    def test_linux_system_checks_never_launch_gpu_or_simulator_commands(self):
        baseline = json.loads(preflight.BASELINE_PATH.read_text(encoding="utf-8"))
        def metadata(path):
            if path == Path("/proc/driver/nvidia/version"):
                return b"NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.65.06"
            if str(path).endswith("/etc/vulkan/icd.d/nvidia_icd.json"):
                return b'{"ICD":{"library_path":"libGLX_nvidia.so.0"}}'
            return None

        installed = subprocess.CompletedProcess([], 1, "libvulkan1\tamd64\tinstalled\t1.3.275\n", "")
        with patch.object(preflight.sys, "platform", "linux"), patch.object(preflight.platform, "machine", return_value="x86_64"), \
                patch.object(preflight.platform, "freedesktop_os_release", return_value={"ID": "ubuntu", "VERSION_ID": "24.04"}), \
                patch.object(preflight, "read_optional", side_effect=metadata), \
                patch.object(preflight.subprocess, "run", return_value=installed) as invoked:
            checks = {r["item"]: r for r in preflight.platform_checks(baseline)}
        invoked.assert_called_once()
        self.assertEqual(invoked.call_args.args[0][0], "dpkg-query")
        self.assertEqual(checks["system:libvulkan1"]["status"], "MATCH")
        self.assertEqual(checks["system:build-essential"]["status"], "MISMATCH")
        self.assertEqual(checks["Isaac Sim tested Linux driver"]["status"], "MATCH")

    def test_link_is_rejected_without_following_the_target(self):
        fake_link = self.prefix / "lib"
        lstat = Path.lstat

        def link(path):
            return Mock(st_mode=stat.S_IFLNK, st_file_attributes=0) if path == fake_link else lstat(path)

        with patch.object(Path, "lstat", autospec=True, side_effect=link):
            self.assertEqual(preflight.package_checks(self.site, {"torch": "2.7.0+cu128"})["torch"]["status"], "BLOCKED")

    def test_cli_read_only_and_docker_remains_blocked(self):
        (self.prefix / "pyvenv.cfg").write_text("version = 3.11.15\n", encoding="utf-8")
        self.metadata("isaacsim", "5.1.0")
        snapshots = lambda: {p.relative_to(self.root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                             for p in self.root.rglob("*")}
        before = snapshots()
        with redirect_stdout(StringIO()) as output, patch.object(preflight, "platform_checks", return_value=[]):
            self.assertEqual(preflight.main(["--workspace", str(self.root), "--env-prefix", str(self.prefix), "--json"]), 0)
        self.assertEqual(snapshots(), before)
        report = json.loads(output.getvalue())
        self.assertEqual(report["disk"]["workspace_filesystem"]["kind"], "MEASURED")
        self.assertEqual(next(row for row in report["checks"] if row["item"] == "Docker headless RTX")["status"], "BLOCKED")
        plans = report["disk"]["plans"]
        self.assertEqual(next(plan for plan in plans if plan["plan"] == "docker")["space_status"], "UNKNOWN")
        self.assertEqual(next(plan for plan in plans if plan["plan"] == "isolated_native_with_asset_copy")["space_status"], "UNKNOWN")
