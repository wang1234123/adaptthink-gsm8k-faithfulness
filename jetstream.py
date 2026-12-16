"""Jetstream/Linux setup, GPU checks, and logged experiment execution."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
GPU_PROBE = """
import importlib.metadata, json
info = {'packages': {}}
for name in ('torch', 'transformers', 'accelerate'):
    try:
        info['packages'][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        info['packages'][name] = None
try:
    import torch
    info['cuda_available'] = torch.cuda.is_available()
    info['torch_cuda_version'] = torch.version.cuda
    info['visible_devices'] = []
    if info['cuda_available']:
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            info['visible_devices'].append({'logical_index': i, 'name': torch.cuda.get_device_name(i),
                'free_gib': round(free / 2**30, 2), 'total_gib': round(total / 2**30, 2)})
except Exception as error:
    info['cuda_available'] = False
    info['probe_error'] = str(error)
print(json.dumps(info))
"""


def runtime_environment(gpu: str, hf_home: str | None = None, offline: bool = False):
    if not gpu.strip() or gpu.startswith("-"):
        raise ValueError("Specify the GPU index or UUID assigned to your experiment, for example --gpu 0")
    env = os.environ.copy()
    inherited = env.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None and inherited != gpu:
        raise ValueError(f"CUDA_VISIBLE_DEVICES is already {inherited!r}; use that allocation rather than overriding it")
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env["HF_HOME"] = str(Path(hf_home or env.get("HF_HOME") or ROOT / ".cache" / "huggingface").expanduser().resolve())
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def diagnostics(env):
    result = subprocess.run([sys.executable, "-c", GPU_PROBE], env=env, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    info.update(
        python=sys.version, python_executable=sys.executable, platform=platform.platform(),
        cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"], hf_home=env["HF_HOME"],
        project_free_disk_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2),
    )
    # nvidia-smi queries are informational. PyTorch determines CUDA readiness.
    if shutil.which("nvidia-smi"):
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free", "--format=csv"],
            capture_output=True, text=True, env=env,
        )
        info["nvidia_smi"] = query.stdout.strip() or query.stderr.strip()
    return info


def ready(info):
    return info.get("cuda_available", False) and all(info["packages"].get(name) for name in ("torch", "transformers", "accelerate"))


def setup(args):
    if sys.version_info < (3, 10):
        raise ValueError("Use Python 3.10 or newer on the instance")
    target = args.venv.expanduser().resolve()
    if target.exists():
        raise ValueError(f"{target} already exists. Activate it and run check, or choose a new --venv path")
    subprocess.run([sys.executable, "-m", "venv", str(target)], check=True)
    interpreter = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(interpreter), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    if args.torch_index_url:
        subprocess.run([str(interpreter), "-m", "pip", "install", "torch>=2.6,<3", "--index-url", args.torch_index_url], check=True)
    subprocess.run([str(interpreter), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)
    print(f"Created project environment: {target}")
    print(f"Activate on Linux: source '{target}/bin/activate'")
    print("Then run: python jetstream.py check --gpu YOUR_ASSIGNED_GPU")


def build_command(output, extra):
    extra = list(extra)
    if extra and extra[0] == "--":
        extra.pop(0)
    if any(arg == "--output" or arg.startswith("--output=") for arg in extra):
        raise ValueError("Choose --name/--output-root on jetstream.py instead of forwarding --output")
    for option in ("--model", "--model-identity"):
        if not any(arg == option or arg.startswith(option + "=") for arg in extra):
            raise ValueError(f"Pass {option} after the -- separator")
    return [sys.executable, "-u", str(ROOT / "experiment.py"), "run", "--output", str(output), *extra]


def launch(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
        raise ValueError("Run names must contain only letters, digits, _, ., or -, and start with a letter/digit")
    output_root = args.output_root.expanduser().resolve()
    output = output_root / args.name
    logs = output_root / "_logs" / args.name
    if (output.exists() and any(output.iterdir())) or logs.exists():
        raise ValueError("Run name already used. Choose a new --name to preserve previous results and logs")
    command = build_command(output, args.experiment_args)
    env = runtime_environment(args.gpu, args.hf_home, args.offline)
    info = diagnostics(env)
    print(json.dumps(info, indent=2), flush=True)
    if not ready(info):
        raise ValueError("GPU environment is not ready. Check the project dependencies and CUDA driver before inference")
    logs.mkdir(parents=True)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(), "command": command,
        "environment": info, "offline": args.offline,
    }
    (logs / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (logs / "requirements-frozen.txt").write_text(freeze.stdout, encoding="utf-8")
    code = 1
    with (logs / "console.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                code = 130
    (logs / "status.json").write_text(json.dumps({
        "finished_at": datetime.now(timezone.utc).isoformat(), "exit_code": code,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output}\nConsole log: {logs / 'console.log'}")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    install = sub.add_parser("setup", help="Install only inside a new project virtual environment")
    install.add_argument("--venv", type=Path, default=ROOT / ".venv")
    install.add_argument("--torch-index-url", help="Optional PyTorch CUDA wheel index chosen for the instance's driver")
    for name in ("check", "run"):
        entry = sub.add_parser(name)
        entry.add_argument("--gpu", required=True, help="GPU index or UUID allocated by your group")
        entry.add_argument("--hf-home", help="Cache path; defaults to existing HF_HOME or this project's .cache/huggingface")
        entry.add_argument("--offline", action="store_true", help="Use existing local weights/cache without Hub downloads")
        if name == "run":
            entry.add_argument("--name", required=True)
            entry.add_argument("--output-root", type=Path, default=ROOT / "outputs")
            entry.add_argument("experiment_args", nargs=argparse.REMAINDER, help="After --, pass experiment.py run options")
    args = parser.parse_args()
    try:
        if args.command == "setup":
            setup(args)
            return 0
        if args.command == "check":
            info = diagnostics(runtime_environment(args.gpu, args.hf_home, args.offline))
            print(json.dumps(info, indent=2))
            return 0 if ready(info) else 1
        return launch(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
