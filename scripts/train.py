"""
Unified Training Script - CLI Wrapper for src.training.engine
Usage:
  python scripts/train.py --hours 2
  python scripts/train.py --hours 0.5 --fresh
"""

import sys
import argparse
from pathlib import Path

# Add root to sys.path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.training.engine import run_training

def main():
    parser = argparse.ArgumentParser(description="BTC RL Trading Bot - Unified Training")
    parser.add_argument("--hours", type=float, required=True, help="Hours to train")
    parser.add_argument("--fresh", action="store_true", help="Start training from zero (ignore existing model)")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducibility")
    parser.add_argument("--output", type=str, default="models", help="Output directory for model/stats")
    parser.add_argument("--start", type=str, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, help="End date (YYYY-MM-DD)")
    parser.add_argument("--ent-start", type=float, help="Initial entropy coefficient (default: config value)")
    parser.add_argument("--ent-end", type=float, help="Final entropy coefficient (default: config value)")
    
    args = parser.parse_args()

    if args.hours <= 0:
        print("Error: --hours must be positive.")
        return

    try:
        run_training(
            hours=args.hours,
            fresh=args.fresh,
            seed=args.seed,
            output_dir=args.output,
            start_date=args.start,
            end_date=args.end,
            ent_start=args.ent_start,
            ent_end=args.ent_end
        )
    except KeyboardInterrupt:
        print("\nTraining aborted by user.")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
