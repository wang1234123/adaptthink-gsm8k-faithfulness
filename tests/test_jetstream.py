"""Check remote-launch safeguards without a GPU, downloads, or SSH access."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jetstream


class JetstreamTests(unittest.TestCase):
    def test_gpu_cache_and_offline_settings(self):
        with patch.dict(os.environ, {}, clear=True):
            env = jetstream.runtime_environment("2", offline=True)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(Path(env["HF_HOME"]), jetstream.ROOT / ".cache" / "huggingface")

    def test_existing_gpu_assignment_is_respected(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-assigned", "HF_HOME": str(jetstream.ROOT / "shared-cache")}, clear=True):
            with self.assertRaises(ValueError):
                jetstream.runtime_environment("0")
            env = jetstream.runtime_environment("GPU-assigned")
            self.assertEqual(Path(env["HF_HOME"]), jetstream.ROOT / "shared-cache")

    def test_forwarded_arguments_are_not_shell_interpreted(self):
        command = jetstream.build_command(Path("result"), ["--", "--model", "/models/path with spaces", "--model-identity", "group checkpoint"])
        self.assertEqual(command[-3:], ["/models/path with spaces", "--model-identity", "group checkpoint"])
        with self.assertRaises(ValueError):
            jetstream.build_command(Path("result"), ["--model", "model", "--model-identity", "x", "--output=other"])

    def test_launcher_captures_child_failure_and_preserves_run(self):
        with TemporaryDirectory() as temporary:
            args = argparse.Namespace(
                name="test_run", output_root=Path(temporary), gpu="0", hf_home=None, offline=True,
                experiment_args=["--", "--model", "fabricated", "--model-identity", "fixture"],
            )
            fake_info = {"cuda_available": True, "packages": {"torch": "fixture", "transformers": "fixture", "accelerate": "fixture"}}
            child = [sys.executable, "-u", "-c", "print('fabricated test output'); raise SystemExit(3)"]
            with patch.dict(os.environ, {}, clear=True), patch.object(jetstream, "diagnostics", return_value=fake_info), patch.object(jetstream, "build_command", return_value=child), contextlib.redirect_stdout(io.StringIO()):
                code = jetstream.launch(args)
                self.assertEqual(code, 3)
                log_dir = Path(temporary) / "_logs" / "test_run"
                self.assertIn("fabricated test output", (log_dir / "console.log").read_text(encoding="utf-8"))
                self.assertEqual(json.loads((log_dir / "status.json").read_text(encoding="utf-8"))["exit_code"], 3)
                with self.assertRaises(ValueError):
                    jetstream.launch(args)


if __name__ == "__main__":
    unittest.main()
