from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def evaluate(
    model_class,
    make_series,
    calculate_rmse,
    calculate_nrmse,
    label: str,
    **model_kwargs,
) -> None:
    _, inputs, targets = make_series("lorenz", length=2000, prediction_steps=5)
    train_len = 1400
    params = {
        "input_dim": inputs.shape[1],
        "output_dim": targets.shape[1],
        "reservoir_size": 80,
        "spectral_radius": 0.9,
        "input_scale": 0.8,
        "ridge_alpha": 1e-6,
        "washout": 50,
        "random_state": 42,
    }
    params.update(model_kwargs)
    model = model_class(**params)
    model.fit(inputs[:train_len], targets[:train_len])
    predictions = model.predict(inputs[train_len:], continuation=True)
    actual = targets[train_len:]
    print(
        f"{label}: "
        f"RMSE={calculate_rmse(actual, predictions):.6f}, "
        f"NRMSE={calculate_nrmse(actual, predictions):.6f}"
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    esn = load_module("shared_esn", root / "source" / "esn" / "ESN.py")
    chesn = load_module("shared_chesn", root / "source" / "chesn" / "ChESN.py")

    evaluate(
        esn.EchoStateNetwork,
        esn.make_series,
        esn.calculate_rmse,
        esn.calculate_nrmse,
        "ESN",
    )
    evaluate(
        chesn.ChaoticEchoStateNetwork,
        chesn.make_series,
        chesn.calculate_rmse,
        chesn.calculate_nrmse,
        "ChESN",
        reservoir_size=100,
        spectral_radius=0.650316,
        input_scale=0.78393,
        ridge_alpha=1.79e-08,
        sparsity=0.118413,
        reservoir_bias=-0.0285458,
        input_decay=0.181422,
        feedback_decay=0.190919,
        refractory_decay=0.585093,
        refractory_scale=0.461534,
        threshold=-0.332958,
    )


if __name__ == "__main__":
    main()
