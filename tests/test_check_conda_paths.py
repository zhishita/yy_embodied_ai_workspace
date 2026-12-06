import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_conda_paths.py"
WORKSPACE = ROOT / "fixture-workspace"
CACHE = WORKSPACE / "cache" / "conda" / "pkgs"
PROJECT_ENVS = WORKSPACE / "envs"
CONDA_BASE = ROOT / "fixture-conda-base"
PROCESS_HOME = WORKSPACE / "cache" / "process-home"
BASE_ENVS = CONDA_BASE / "envs"
HOME_ENVS = PROCESS_HOME / ".conda" / "envs"


class CondaPathsTest(unittest.TestCase):
    def run_checker(self, envs_dirs, pkgs_dirs=(CACHE,), register_envs=False):
        return subprocess.run(
            [sys.executable, "-I", "-B", str(CHECKER),
             *map(str, (CACHE, PROJECT_ENVS, CONDA_BASE, PROCESS_HOME))],
            input=json.dumps({
                "envs_dirs": list(map(str, envs_dirs)),
                "pkgs_dirs": list(map(str, pkgs_dirs)),
                "register_envs": register_envs,
            }),
            text=True,
            capture_output=True,
            check=False,
        )

    def test_conda_26_1_1_appends_defaults_in_either_root_writability_order(self):
        for defaults in ((BASE_ENVS, HOME_ENVS), (HOME_ENVS, BASE_ENVS)):
            with self.subTest(defaults=defaults):
                result = self.run_checker((PROJECT_ENVS, *defaults))
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_explicit_project_search_directory_only(self):
        result = self.run_checker((PROJECT_ENVS,))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_missing_or_non_first_project_directory(self):
        for envs in ((), (BASE_ENVS, PROJECT_ENVS, HOME_ENVS)):
            with self.subTest(envs=envs):
                result = self.run_checker(envs)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("envs_dirs", result.stderr)

    def test_rejects_an_unexpected_search_directory(self):
        result = self.run_checker((PROJECT_ENVS, BASE_ENVS, HOME_ENVS, WORKSPACE / "other-envs"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("envs_dirs", result.stderr)

    def test_rejects_a_second_package_cache(self):
        result = self.run_checker((PROJECT_ENVS, BASE_ENVS, HOME_ENVS), (CACHE, CONDA_BASE / "pkgs"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pkgs_dirs", result.stderr)

    def test_rejects_environment_registration(self):
        result = self.run_checker((PROJECT_ENVS,), register_envs=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("registration must be disabled", result.stderr)


if __name__ == "__main__":
    unittest.main()
