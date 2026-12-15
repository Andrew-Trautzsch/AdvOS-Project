#!/usr/bin/env python3
"""Validate a prepared snapshot and run its frozen controller under the GPU lock."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = root / "config.json"
    config = json.loads(config_path.read_text())
    if config.get("schema_version") != 1 or config["root"] != str(root):
        parser.error("Use an unchanged snapshot created by rq3/prepare_full.py")
    if list((root / "records").glob("controller-generation-*.json")):
        parser.error("A controller already ran; inspect status and use bounded recovery if needed")
    for name, wanted in json.loads((root / "records/execution-source-sha256.json").read_text()).items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != wanted:
            raise ValueError("Frozen execution source changed: " + name)
    if subprocess.check_output(["podman", "info", "--format", "{{.Host.Security.Rootless}}"], text=True).strip() != "true":
        raise RuntimeError("The formal workflow requires rootless Podman")
    identities = {}
    for key in ("vllm_image", "benchmark_image"):
        original = config[key]
        identity = json.loads(subprocess.check_output(["podman", "image", "inspect", original], text=True))[0]
        config[key] = identity["Id"]
        identities[key] = {"requested": original, "id": identity["Id"], "digest": identity.get("Digest")}
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    config["vllm_cache_path"] = str(Path(config["vllm_cache_path"]).resolve())
    Path(config["vllm_cache_path"]).mkdir(parents=True, exist_ok=True)
    (root / "records/image-identities.json").write_text(json.dumps(identities, indent=2) + "\n")
    subprocess.run([sys.executable, "-B", str(root / "scripts/verify_model.py"), str(root)], check=True)
    env = {**os.environ, "AOS_GPU": str(config["gpu"])}
    context = ["podman", "run", "--rm", "--pull=never", "--network=none", "--userns=keep-id",
               "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "-v", str(root) + ":/experiment", "-v", config["hf_cache_path"] + ":/root/.cache/huggingface:ro",
               "--entrypoint", "python3", config["vllm_image"], "-B", "/experiment/scripts/check_context.py", "/experiment"]
    subprocess.run(context, check=True, env=env)
    tests = ["podman", "run", "--rm", "--pull=never", "--network=none", "--userns=keep-id",
             "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", str(root) + ":/experiment", "--workdir", "/experiment/workspace",
             "--entrypoint", "python3", config["benchmark_image"], "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
    with (root / "records/harness-checks.log").open("w") as log:
        subprocess.run(tests, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    (root / "records/harness-checks.json").write_text(json.dumps({"passed": True, "command": tests}) + "\n")
    (root / "records/launch-gates.json").write_text(json.dumps({"passed": True, "started_utc": datetime.now(timezone.utc).isoformat(),
                                                               "entry_point": "rq3/launch.py"}) + "\n")
    os.execvpe("bash", ["bash", str(root / "workspace/scripts/gpu_lock.sh"), sys.executable, "-B",
                       str(root / "scripts/run_full.py"), str(root)], env)


if __name__ == "__main__":
    main()
