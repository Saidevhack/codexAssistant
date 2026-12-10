"""One-shot script: fetch built Qwen4 llama-server from Kaggle, publish dataset, and deploy qwen4-35b."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from kaggle.config.auth_config.manager import run_kaggle_cli


BUILDER_SLUG = "saitejavenkatavinay/qwen4-runtime-builder"
DATASET_ID = "saitejavenkatavinay/qwen4-runtime-cuda12-sm75"


def wait_for_builder() -> None:
    print(f"[1/4] Checking builder kernel '{BUILDER_SLUG}'...")
    while True:
        res = run_kaggle_cli(["kernels", "status", BUILDER_SLUG])
        out = (res.stdout + "\n" + res.stderr).lower()
        print(res.stdout.strip())
        if "complete" in out:
            return
        if "error" in out or "cancel" in out:
            print(f"[ERROR] Builder kernel failed:\n{res.stdout}\n{res.stderr}")
            sys.exit(1)
        print("  Still running on Kaggle... waiting 20s")
        time.sleep(20)


def main() -> None:
    wait_for_builder()

    with tempfile.TemporaryDirectory(prefix="qwen4_runtime_") as tmp:
        out_dir = Path(tmp)
        print(f"\n[2/4] Downloading built runtime from '{BUILDER_SLUG}' to {out_dir}...")
        dl = run_kaggle_cli(["kernels", "output", BUILDER_SLUG, "-p", str(out_dir)])
        print(dl.stdout)
        if dl.returncode != 0:
            print(f"[ERROR] Failed to download builder output:\n{dl.stderr}")
            sys.exit(1)

        if not (out_dir / "llama-server").exists():
            print(f"[ERROR] llama-server not found in {out_dir}. Files: {[p.name for p in out_dir.iterdir()]}")
            sys.exit(1)

        meta = {
            "title": "Qwen4 Runtime CUDA12 SM75",
            "id": DATASET_ID,
            "licenses": [{"name": "MIT"}],
        }
        (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        print(f"\n[3/4] Publishing Kaggle dataset '{DATASET_ID}'...")
        cr = run_kaggle_cli(["datasets", "create", "-p", str(out_dir), "--dir-mode", "zip"])
        if cr.returncode != 0:
            # Dataset may already exist; push a new version instead
            print("  Dataset already exists or create returned non-zero; trying 'datasets version'...")
            vr = run_kaggle_cli(["datasets", "version", "-p", str(out_dir), "-m", "Update llama.cpp CUDA12 SM75 for Qwen4", "--dir-mode", "zip"])
            print(vr.stdout)
            if vr.returncode != 0:
                print(f"[ERROR] Failed to publish dataset:\n{cr.stderr}\n{vr.stderr}")
                sys.exit(1)
        else:
            print(cr.stdout)

    print("\n[4/4] Waiting 15s for Kaggle dataset indexing, then deploying qwen4-35b...")
    time.sleep(15)
    from kaggle.deploy_notebook.deployer import push_worker_to_kaggle
    ok, msg = push_worker_to_kaggle("qwen4-35b")
    print(msg)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
