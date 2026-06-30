from __future__ import annotations

import csv
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_chesn_example():
    chesn = load_module("shared_chesn_plot", ROOT / "source" / "chesn" / "ChESN.py")
    _, inputs, targets = chesn.make_series("lorenz", length=2000, prediction_steps=5)
    train_len = 1400
    model = chesn.ChaoticEchoStateNetwork(
        input_dim=inputs.shape[1],
        output_dim=targets.shape[1],
        reservoir_size=100,
        spectral_radius=0.650316,
        input_scale=0.78393,
        ridge_alpha=1.79e-08,
        sparsity=0.118413,
        reservoir_bias=-0.0285458,
        washout=100,
        random_state=42,
        input_decay=0.181422,
        feedback_decay=0.190919,
        refractory_decay=0.585093,
        refractory_scale=0.461534,
        threshold=-0.332958,
    )
    model.fit(inputs[:train_len], targets[:train_len])
    predictions = model.predict(inputs[train_len:], continuation=True)
    actual = targets[train_len:]
    return chesn, actual, predictions


def main() -> None:
    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)

    chesn, actual, predictions = run_chesn_example()
    rmse = chesn.calculate_rmse(actual, predictions)
    nrmse = chesn.calculate_nrmse(actual, predictions)

    metric_path = output_dir / "example_metrics.csv"
    with metric_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "series", "steps", "rmse", "nrmse"])
        writer.writeheader()
        writer.writerow(
            {
                "model": "ChESN",
                "series": "lorenz",
                "steps": 5,
                "rmse": f"{rmse:.9f}",
                "nrmse": f"{nrmse:.9f}",
            }
        )

    plot_path = output_dir / "chesn_lorenz_prediction.png"
    window = 220
    plt.figure(figsize=(9, 4.8))
    plt.plot(actual[:window, 0], label="Actual", linewidth=2)
    plt.plot(predictions[:window, 0], label="Predicted", linewidth=1.6, linestyle="--")
    plt.title("ChESN Lorenz 5-step Prediction")
    plt.xlabel("Time step")
    plt.ylabel("Normalized x")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()

    print(f"RMSE={rmse:.6f}, NRMSE={nrmse:.6f}")
    print(plot_path)
    print(metric_path)


if __name__ == "__main__":
    main()
