"""Trains LSTM and GRU with identical settings, evaluates both on the test set and
compares them with the naive "tomorrow = today" baseline.

Each model is trained once per seed, because a single run can win just by lucky
initial weights. The table shows the mean and standard deviation over the seeds.
It is printed and saved to results/model_comparison.csv.

Usage:
    python scripts/compare_models.py
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import RESULTS_DIR, run_evaluation  # noqa: E402
from train import train_model  # noqa: E402

# 42 is last so the checkpoints left in models/ match a plain `python src/train.py`.
SEEDS = [0, 1, 2, 3, 42]


def main() -> int:
    runs = []
    naive = None

    for model_name in ("LSTM", "GRU"):
        for seed in SEEDS:
            start = time.time()
            training = train_model(model_name=model_name, seed=seed, log=lambda _message: None)
            seconds = time.time() - start
            results = run_evaluation(model_name)
            naive = results["naive"]
            runs.append(
                {
                    "model": model_name,
                    "val_loss": training["best_val_loss"],
                    "rmse": results["rmse"],
                    "mae": results["mae"],
                    "mape": results["mape"],
                    "train_sec": seconds,
                }
            )
            print(f"{model_name} seed={seed}: RMSE={results['rmse']:.4f}, MAPE={results['mape']:.3f}%")

    by_model = pd.DataFrame(runs).groupby("model", sort=False)
    table = by_model.mean()
    table["rmse_std"] = by_model["rmse"].std()
    table.loc["Naive (tomorrow = today)", ["rmse", "mae", "mape"]] = [naive["rmse"], naive["mae"], naive["mape"]]

    table.to_csv(RESULTS_DIR / "model_comparison.csv", float_format="%.4f")
    print(f"\nTest seti karşılaştırması ({len(SEEDS)} seed ortalaması):")
    print(table.round(4).to_string())

    return 0


if __name__ == "__main__":
    sys.exit(main())
