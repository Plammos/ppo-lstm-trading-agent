"""
Clean slate: clears logs and training models to start from scratch.

Usage (Windows / PowerShell):
  cd "Reinforcement Learning"
  .\\venv\\Scripts\\python.exe scripts\\clean_run.py --yes

By default, the script runs in DRY-RUN mode (deletes nothing) unless --yes is passed.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _rm(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            path.unlink()
        except FileNotFoundError:
            return


def main() -> int:
    parser = argparse.ArgumentParser(description="Cleans logs/models to train from scratch (clean slate).")
    parser.add_argument("--yes", action="store_true", help="Actually delete (without this it is a dry-run).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    logs = root / "logs"
    models = root / "models"

    targets: list[Path] = []

    # Logs
    targets += [
        logs / "tensorboard",
        logs / "evaluations",
        logs / "training",
    ]

    # Training models/artifacts (keeps production/staging by default)
    targets += [
        models / "trading_agent_ppo.zip",
        models / "vec_normalize_stats.pkl",
        models / "training_info.json",
        models / "best" / "best_model.zip",
    ]

    # Checkpoints
    targets += list(models.glob("checkpoint_*.zip"))
    targets += list(models.glob("checkpoint_*_norm.pkl"))

    print("=" * 80)
    print("CLEAN SLATE - LOGS/MODELS CLEANUP")
    print("=" * 80)
    print(f"Root: {root}")
    print(f"Mode: {'DELETE' if args.yes else 'DRY-RUN'}")
    print("")

    for t in targets:
        if t.exists():
            print(f"- {t.relative_to(root)}")

    if not args.yes:
        print("\n[DRY-RUN] Nothing was removed. Run with --yes to execute.")
        return 0

    for t in targets:
        _rm(t)

    # Recreate base folders (to avoid path errors)
    (logs / "tensorboard").mkdir(parents=True, exist_ok=True)
    (logs / "evaluations").mkdir(parents=True, exist_ok=True)
    (logs / "training").mkdir(parents=True, exist_ok=True)
    (models / "best").mkdir(parents=True, exist_ok=True)

    print("\n[OK] Cleanup complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


