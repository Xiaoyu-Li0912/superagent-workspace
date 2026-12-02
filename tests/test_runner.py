"""Command-level sandbox checks; no container or model API is called."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from superagent.runner import Sandbox


@unittest.skipUnless(sys.platform == "linux", "Linux command construction")
class SandboxCommandTests(unittest.TestCase):
    def test_singularity_mounts_and_limits(self):
        with tempfile.TemporaryDirectory(prefix="candidate space ") as directory:
            root = Path(directory)
            executable = root / "singularity"
            executable.touch()
            rootfs = root / "rootfs"
            rootfs.mkdir()
            cache = root / "cache"
            cache.mkdir()
            with patch.dict(os.environ, {
                "SUPERAGENT_SANDBOX": "singularity",
                "SUPERAGENT_SINGULARITY": str(executable),
                "SUPERAGENT_ROOTFS": str(rootfs),
                "DSH_HF_CACHE": str(cache),
                "SUPERAGENT_API_KEY": "not-a-real-key",
            }), patch("superagent.runner.sys.prefix", str(root / "python")):
                runner = Sandbox(timeout=10, memory_mb=1024, cpus=1)
                for mode in ("train", "predict"):
                    command = runner.command(root / "code.py", root / "data",
                                             root / "model", root / "output", mode)
                    self.assertEqual(command[0], "prlimit")
                    self.assertIn("--as=1073741824", command)
                    self.assertIn("--cpu=10:11", command)
                    for flag in ("--containall", "--cleanenv", "--no-home", "--net"):
                        self.assertIn(flag, command)
                    self.assertEqual(command[command.index("--network") + 1], "none")
                    self.assertIn("hostfs,cwd,bind-paths", command)
                    self.assertIn(f"{root / 'data'}:/data:ro", command)
                    access = "rw" if mode == "train" else "ro"
                    self.assertIn(f"{root / 'model'}:/model:{access}", command)
                    self.assertIn(f"{cache}:/hf-cache:ro", command)
                    self.assertIn("HF_HUB_OFFLINE=1", command)
                    self.assertNotIn("not-a-real-key", " ".join(command))
                    self.assertIn("/opt/ppai-env/bin/python", command)
                    self.assertNotIn("--writable", command)
                with self.assertRaises(ValueError):
                    runner.command(root / "bad,path.py", root / "data", root / "model",
                                   root / "output", "train")
                with self.assertRaises(ValueError):
                    runner.command(root / "code.py", root / "data", root / "model",
                                   root / "output", "invalid")

    def test_unknown_backend_rejected(self):
        with patch.dict(os.environ, {"SUPERAGENT_SANDBOX": "native"}):
            with self.assertRaises(ValueError):
                Sandbox()

    def test_singularity_requires_explicit_configuration(self):
        with patch.dict(os.environ, {"SUPERAGENT_SANDBOX": "singularity"}, clear=True):
            with self.assertRaises(RuntimeError):
                Sandbox()

    def test_default_backend_preserves_bubblewrap(self):
        with patch.dict(os.environ, {}, clear=True), patch("superagent.runner.sys.prefix", "/opt/test-env"):
            runner = Sandbox()
            command = runner.command(Path("code.py"), Path("data"), Path("model"),
                                     Path("output"), "predict")
            self.assertIn("bwrap", command)
            self.assertIn("--unshare-all", command)
            self.assertIn("/opt/test-env/bin/python", command)


if __name__ == "__main__":
    unittest.main()
