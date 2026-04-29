from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/full.yaml")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--skip-vae", action="store_true")
    parser.add_argument("--skip-dit", action="store_true")
    parser.add_argument("--skip-visualize", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    resume_args = ["--resume", args.resume] if args.resume else []
    if not args.skip_vae:
        run([py, "scripts/train_vae.py", "--config", args.config, *resume_args])
    if not args.skip_dit:
        run([py, "scripts/train_dit.py", "--config", args.config, *resume_args])
    if not args.skip_visualize:
        run([py, "scripts/visualize.py", "--config", args.config])


if __name__ == "__main__":
    main()
