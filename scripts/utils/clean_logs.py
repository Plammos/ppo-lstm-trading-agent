"""
TensorBoard Log Cleanup Script
Removes old logs to start training with a clean visualization
"""

import shutil
from pathlib import Path

# TensorBoard logs directory
TENSORBOARD_DIR = Path(__file__).parent / "logs" / "tensorboard"

def clean_tensorboard_logs():
    """Removes all old TensorBoard logs"""

    if not TENSORBOARD_DIR.exists():
        print(f"[INFO] Directory {TENSORBOARD_DIR} does not exist. Nothing to clean.")
        return

    # List all runs
    runs = list(TENSORBOARD_DIR.glob("PPO_*"))

    if len(runs) == 0:
        print("[INFO] No logs found. Directory is already clean!")
        return

    print(f"\n{'='*80}")
    print(f"TENSORBOARD LOG CLEANUP")
    print(f"{'='*80}")
    print(f"\nFound {len(runs)} old runs:")

    for run in runs:
        print(f"  - {run.name}")

    # Confirmation
    print(f"\n{'='*80}")
    response = input("Delete all these logs? (y/n): ").strip().lower()

    if response == 'y':
        print("\nRemoving logs...")
        for run in runs:
            try:
                shutil.rmtree(run)
                print(f"  [OK] Removed: {run.name}")
            except Exception as e:
                print(f"  [ERROR] Failed to remove {run.name}: {e}")

        print(f"\n{'='*80}")
        print("[SUCCESS] Logs cleaned! Ready for new training.")
        print(f"{'='*80}\n")
    else:
        print("\n[CANCELLED] No logs were removed.")

if __name__ == "__main__":
    clean_tensorboard_logs()
