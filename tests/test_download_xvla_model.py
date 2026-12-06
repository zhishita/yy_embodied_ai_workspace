import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import download_xvla_model as download


class ModelDownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(__file__).resolve().parents[1] / "tmp"
        tmp.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.model = root / "model"
        self.staging = root / "staging"
        self.hub = root / "hub"
        for path in (self.model, self.staging, self.hub):
            path.mkdir()
        self.data = {
            "config.json": b'{"model_type":"xvla"}',
            "model.safetensors": b"weights",
        }
        self.manifest = {
            "repo_id": "owner/model",
            "revision": "1" * 40,
            "files": [
                {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for name, data in self.data.items()
            ],
            "config_checks": {"config.json": {"model_type": "xvla"}},
        }
        self.fetch = Mock(side_effect=self.fake_fetch)
        self.report = Mock()

    def fake_fetch(self, **kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(self.data[path.name])
        return str(path)

    def install(self):
        download.download_files(self.manifest, self.model, self.staging, self.hub, self.fetch, self.report)

    def test_download_is_pinned_and_skips_verified_files(self):
        (self.model / "config.json").write_bytes(self.data["config.json"])
        self.install()
        self.fetch.assert_called_once_with(
            repo_id="owner/model", revision="1" * 40, filename="model.safetensors",
            endpoint="https://huggingface.co", token=False, cache_dir=self.hub, local_dir=self.staging,
        )
        download.verify_files(self.manifest, self.model, self.report)
        self.install()
        self.assertEqual(self.fetch.call_count, 1)

    def test_retry_preserves_partial_file_and_reuses_completed_files(self):
        partial = self.staging / ".cache" / "model.incomplete"
        partial.parent.mkdir()

        def interrupted(**kwargs):
            if kwargs["filename"] == "config.json":
                return self.fake_fetch(**kwargs)
            partial.write_bytes(b"partial")
            raise TimeoutError()

        self.fetch.side_effect = interrupted
        with self.assertRaisesRegex(download.ModelError, "model.safetensors.*TimeoutError"):
            self.install()
        self.assertTrue((self.model / "config.json").is_file())
        self.assertEqual(partial.read_bytes(), b"partial")
        self.fetch.reset_mock(side_effect=True)
        self.fetch.side_effect = self.fake_fetch
        self.install()
        self.assertEqual([call.kwargs["filename"] for call in self.fetch.call_args_list], ["model.safetensors"])

    def test_bad_download_cannot_replace_existing_file(self):
        target = self.model / "model.safetensors"
        target.write_bytes(b"old-bad")

        def corrupt(**kwargs):
            path = Path(self.fake_fetch(**kwargs))
            if path.name == target.name:
                path.write_bytes(b"invalid")
            return str(path)

        self.fetch.side_effect = corrupt
        with self.assertRaisesRegex(download.ModelError, "model.safetensors.*integrity"):
            self.install()
        self.assertEqual(target.read_bytes(), b"old-bad")
        self.assertFalse((self.staging / target.name).exists())

    def test_retry_recovers_a_verified_staging_file(self):
        for name, data in self.data.items():
            (self.staging / name).write_bytes(data)
        self.install()
        self.fetch.assert_not_called()
        download.verify_files(self.manifest, self.model, self.report)

    def test_verify_rejects_bad_config_even_with_matching_hash(self):
        self.install()
        self.manifest["config_checks"]["config.json"]["model_type"] = "other"
        with self.assertRaisesRegex(download.ModelError, "config.json.*model_type"):
            download.verify_files(self.manifest, self.model, self.report)

    def test_disk_check_precedes_network(self):
        with patch.object(download.shutil, "disk_usage", return_value=Mock(free=0)):
            with self.assertRaisesRegex(download.ModelError, "free space"):
                self.install()
        self.fetch.assert_not_called()

    def test_manifest_rejects_path_traversal(self):
        self.manifest["files"][0]["name"] = "../config.json"
        path = self.model / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaisesRegex(download.ModelError, "filename"):
            download.read_manifest(path)

    def test_verify_rejects_extra_files(self):
        self.install()
        (self.model / "untracked.py").touch()
        with self.assertRaisesRegex(download.ModelError, "Unexpected model directory entry"):
            download.verify_files(self.manifest, self.model, self.report)

    def test_download_tree_rejects_shared_inodes(self):
        staged = self.staging / "model.incomplete"
        staged.touch()
        lstat = Path.lstat

        def shared_inode(path):
            return Mock(st_mode=stat.S_IFREG, st_nlink=2) if path == staged else lstat(path)

        with patch.object(Path, "lstat", autospec=True, side_effect=shared_inode):
            with self.assertRaisesRegex(download.ModelError, "shared or special file"):
                download.check_download_tree(self.staging)

    def test_download_uses_private_home_and_ignores_hub_credentials(self):
        temp = self.model / "tmp"
        cache = self.model / "cache"
        inherited = {
            "HF_TOKEN": "dummy", "HUGGING_FACE_HUB_TOKEN": "dummy", "HF_ENDPOINT": "dummy",
            "HF_HUB_OFFLINE": "1", "NETRC": "dummy", "CUDA_VISIBLE_DEVICES": "0",
        }
        with patch.dict(os.environ, inherited, clear=True), patch.object(tempfile, "tempdir"):
            download.download_environment(cache, temp)
            self.assertNotIn("HF_TOKEN", os.environ)
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", os.environ)
            self.assertNotIn("HF_ENDPOINT", os.environ)
            self.assertEqual(os.environ["HOME"], str(cache / "home"))
            self.assertEqual(os.environ["HF_XET_CACHE"], str(cache / "hf" / "xet"))
            self.assertEqual(os.environ["NETRC"], os.devnull)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(tempfile.gettempdir(), str(temp))

    def test_dry_run_plan_is_offline_and_read_only(self):
        workspace = self.model
        with patch.object(download, "CODE_ROOT", workspace.parent / "code"), patch("builtins.print"):
            self.assertEqual(download.main(["--workspace", str(workspace), "--dry-run"]), 0)
        self.assertEqual(list(workspace.iterdir()), [])
