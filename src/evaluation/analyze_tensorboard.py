"""
Analyzes TensorBoard data to extract training metrics
"""

import os

import numpy as np
from tensorboard.backend.event_processing import event_accumulator


def analyze_tensorboard_logs(log_dir="logs/tensorboard"):
    """Analyzes TensorBoard logs and extracts metrics"""

    print("=" * 80)
    print("TENSORBOARD LOG ANALYSIS")
    print("=" * 80)

    # Find the most recent run
    runs = [d for d in os.listdir(log_dir) if os.path.isdir(os.path.join(log_dir, d))]
    if not runs:
        print("No runs found!")
        return

    latest_run = sorted(runs)[-1]
    run_path = os.path.join(log_dir, latest_run)

    print(f"\nAnalyzing run: {latest_run}")
    print(f"Path: {run_path}\n")

    # Load TensorBoard events
    ea = event_accumulator.EventAccumulator(run_path)
    ea.Reload()

    print("Available tags:")
    print(f"  Scalars: {len(ea.Tags()['scalars'])} metrics")

    # Key metrics
    metrics = {
        "rollout/ep_rew_mean": "Mean Reward (Episodes)",
        "eval/mean_reward": "Mean Reward (Evaluation)",
        "train/loss": "Training Loss",
        "train/entropy_loss": "Entropy Loss",
        "time/fps": "FPS (Speed)",
        "time/total_timesteps": "Total Timesteps",
    }

    print("\n" + "=" * 80)
    print("MAIN METRICS")
    print("=" * 80)

    for tag, description in metrics.items():
        if tag in ea.Tags()["scalars"]:
            events = ea.Scalars(tag)
            if events:
                values = [e.value for e in events]
                steps = [e.step for e in events]

                print(f"\n{description} ({tag}):")
                print(f"  Number of records: {len(values)}")
                print(f"  Initial value: {values[0]:.4f}")
                print(f"  Final value: {values[-1]:.4f}")
                print(f"  Best value: {max(values) if 'reward' in tag else min(values):.4f}")
                print(f"  Worst value: {min(values) if 'reward' in tag else max(values):.4f}")

                # Compute trend
                if len(values) > 10:
                    first_half = np.mean(values[: len(values) // 2])
                    second_half = np.mean(values[len(values) // 2 :])
                    change = ((second_half - first_half) / abs(first_half)) * 100

                    if "reward" in tag:
                        trend = "IMPROVING" if change > 0 else "WORSENING"
                    elif "loss" in tag:
                        trend = "IMPROVING" if change < 0 else "WORSENING"
                    else:
                        trend = "RISING" if change > 0 else "FALLING"

                    print(f"  Change 1st→2nd half: {change:+.2f}% ({trend})")

                # For timesteps, show progress
                if tag == "time/total_timesteps":
                    print(f"\n  TOTAL PROGRESS:")
                    print(f"    Initial timestep: {int(steps[0]):,}")
                    print(f"    Final timestep: {int(steps[-1]):,}")
                    print(f"    Total trained: {int(values[-1]):,}")
        else:
            print(f"\n{description} ({tag}): NOT FOUND")

    # Reward-specific analysis
    print("\n" + "=" * 80)
    print("DETAILED ANALYSIS: REWARD EVOLUTION")
    print("=" * 80)

    if "rollout/ep_rew_mean" in ea.Tags()["scalars"]:
        events = ea.Scalars("rollout/ep_rew_mean")
        values = [e.value for e in events]
        steps = [e.step for e in events]

        # Split into quartiles
        n = len(values)
        q1 = n // 4
        q2 = n // 2
        q3 = 3 * n // 4

        print(f"\nReward Quartiles (rollout/ep_rew_mean):")
        print(f"  Q1 (first 25%):  {np.mean(values[:q1]):.2f}")
        print(f"  Q2 (25-50%):        {np.mean(values[q1:q2]):.2f}")
        print(f"  Q3 (50-75%):        {np.mean(values[q2:q3]):.2f}")
        print(f"  Q4 (last 25%):     {np.mean(values[q3:]):.2f}")

        # Check whether it turned positive
        positive_values = [v for v in values if v > 0]
        if positive_values:
            first_positive = next((i for i, v in enumerate(values) if v > 0), None)
            print(f"\n  TURNED POSITIVE!")
            print(f"    First positive at: Step {steps[first_positive]:,}")
            print(f"    Value: {values[first_positive]:.2f}")
            print(f"    % of training: {(first_positive/n)*100:.1f}%")
            print(
                f"    Total positive steps: {len(positive_values)}/{n} ({(len(positive_values)/n)*100:.1f}%)"
            )
        else:
            print(f"\n  NEVER TURNED POSITIVE")
            print(f"    Closest value to 0: {max(values):.2f}")

    # Loss analysis
    print("\n" + "=" * 80)
    print("DETAILED ANALYSIS: LOSS CONVERGENCE")
    print("=" * 80)

    if "train/loss" in ea.Tags()["scalars"]:
        events = ea.Scalars("train/loss")
        values = [e.value for e in events]

        print(f"\nTraining Loss:")
        print(f"  Initial loss: {values[0]:.6f}")
        print(f"  Final loss: {values[-1]:.6f}")
        print(f"  Reduction: {((values[0] - values[-1]) / values[0]) * 100:.2f}%")

        # Check stability (last 10% of values)
        tail_values = values[-len(values) // 10 :]
        volatility = np.std(tail_values) / np.mean(tail_values)

        print(f"\n  Stability (last 10%):")
        print(f"    Mean: {np.mean(tail_values):.6f}")
        print(f"    Std Dev: {np.std(tail_values):.6f}")
        print(f"    Coef. of Variation: {volatility:.4f}")

        if volatility < 0.05:
            print(f"    Status: CONVERGED (low volatility)")
        elif volatility < 0.15:
            print(f"    Status: STABILIZING")
        else:
            print(f"    Status: UNSTABLE (still learning)")

    print("\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)

    # Summarize findings
    if "rollout/ep_rew_mean" in ea.Tags()["scalars"]:
        events = ea.Scalars("rollout/ep_rew_mean")
        values = [e.value for e in events]

        final_reward = values[-1]
        initial_reward = values[0]
        improvement = ((final_reward - initial_reward) / abs(initial_reward)) * 100

        print(f"\nTotal Reward Improvement: {improvement:+.2f}%")
        print(f"  From: {initial_reward:.2f}")
        print(f"  To: {final_reward:.2f}")

        if final_reward > 0:
            print(f"\n✓ SUCCESS: Reward turned POSITIVE!")
        elif improvement > 50:
            print(f"\n⚠ PARTIAL: Reward improved a lot but is still negative")
            print(f"  Recommendation: Keep training")
        elif improvement > 20:
            print(f"\n⚠ LIMITED: Reward improved only slightly")
            print(f"  Recommendation: Adjust the reward function or features")
        else:
            print(f"\n✗ PROBLEM: Little or no improvement")
            print(f"  Recommendation: Review the model architecture")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        analyze_tensorboard_logs()
    except Exception as e:
        print(f"\nError analyzing logs: {e}")
        print("\nCheck that:")
        print("  1. TensorBoard is installed: pip install tensorboard")
        print("  2. The logs/tensorboard folder exists")
        print("  3. There are log files in the folder")
