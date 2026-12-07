import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_xpolicylab_ws as ws


@unittest.skipUnless(sys.platform == "linux", "requires Linux process groups and procfs")
class OwnedProcessGroupTest(unittest.TestCase):
    def test_cleanup_reaps_leader_only_after_orphaned_helper_exits(self):
        scratch = ws.CODE_ROOT / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            out = Path(directory)
            ready = out / "helper-pid"
            read_fd, write_fd = os.pipe()
            helper = (
                "import os, select, signal, sys\nfrom pathlib import Path\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "ready = Path(sys.argv[2])\n"
                "temporary = ready.with_suffix('.tmp')\n"
                "temporary.write_text(str(os.getpid()))\n"
                "temporary.replace(ready)\n"
                "select.select([int(sys.argv[1])], [], [], 10)\n"
            )
            leader = (
                "import subprocess, sys, time\nfrom pathlib import Path\n"
                "subprocess.Popen([sys.executable, '-I', '-B', '-c', sys.argv[1], *sys.argv[2:]], "
                "pass_fds=(int(sys.argv[2]),))\n"
                "deadline = time.monotonic() + 3\n"
                "while not Path(sys.argv[3]).is_file() and time.monotonic() < deadline: time.sleep(.01)\n"
                "sys.exit(0 if Path(sys.argv[3]).is_file() else 1)\n"
            )
            worker = subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", leader, helper, str(read_fd), str(ready)],
                pass_fds=(read_fd,), start_new_session=True,
            )
            os.close(read_fd)
            unrelated = subprocess.Popen([sys.executable, "-I", "-B", "-c", "import time; time.sleep(10)"],
                                         start_new_session=True)
            try:
                self.assertEqual(ws.wait_worker(worker, 5, own_group=True), 0)
                with self.assertRaisesRegex(RuntimeError, "exited before readiness"):
                    ws.wait_ready(worker, out, 0.1, own_group=True)
                self.assertIsNone(worker.returncode)
                helper_pid = int(ready.read_text())
                self.assertEqual(os.getpgid(helper_pid), worker.pid)

                report = {}
                ws.cleanup_workers(out, None, worker, None, 0.3, report, own_groups=True)
                try:
                    helper_state = Path(f"/proc/{helper_pid}/stat").read_bytes().rpartition(b")")[2].split()[0]
                except (FileNotFoundError, ProcessLookupError):
                    helper_state = b"X"
                self.assertIn(helper_state, (b"Z", b"X", b"x"), report)
                self.assertTrue(report["owned_processes_exited"])
                self.assertTrue(report["server_process"]["group_exited"])
                self.assertEqual(report["server_process"]["cleanup"], "kill")
                self.assertEqual(worker.returncode, 0)
                self.assertIsNone(unrelated.poll())
            finally:
                os.close(write_fd)
                worker.wait(timeout=5)
                unrelated.terminate()
                unrelated.wait(timeout=5)

    def test_reaped_leader_is_not_used_to_signal_a_group(self):
        worker = subprocess.Popen([sys.executable, "-I", "-B", "-c", "pass"], start_new_session=True)
        self.assertEqual(worker.wait(timeout=5), 0)
        with patch.object(ws.os, "killpg") as kill:
            result = ws.stop_worker(worker, 0, own_group=True)
        kill.assert_not_called()
        self.assertFalse(result["group_exited"])
        self.assertEqual(result["cleanup"], "verification_failed")
