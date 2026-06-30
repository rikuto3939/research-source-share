from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    print("NumPy is not installed for the Python interpreter running this file.")
    print(f"Python: {sys.executable}")
    print("Install it with:")
    print(f'"{sys.executable}" -m pip install numpy matplotlib')
    raise SystemExit(1) from error


@dataclass
class EchoStateNetwork:
    """A small Echo State Network implementation using NumPy only.

    The reservoir weights are fixed after initialization. Training solves only
    the linear readout with ridge regression, which is the usual ESN setup.
    """

    input_dim: int
    output_dim: int
    reservoir_size: int = 300
    spectral_radius: float = 0.9
    input_scale: float = 1.0
    leak_rate: float = 0.4
    ridge_alpha: float = 1e-5
    reservoir_bias: float = 0.0
    include_input_in_readout: bool = True
    washout: int = 100
    random_state: int | None = None
    sparsity: float = 0.08

    def __post_init__(self) -> None:
        if not 0.0 < self.leak_rate <= 1.0:
            raise ValueError("leak_rate must be in (0, 1].")
        if not 0.0 < self.sparsity <= 1.0:
            raise ValueError("sparsity must be in (0, 1].")
        if self.washout < 0:
            raise ValueError("washout must be non-negative.")

        self.rng = np.random.default_rng(self.random_state)
        self.win = self.rng.uniform(
            -self.input_scale,
            self.input_scale,
            size=(self.reservoir_size, self.input_dim + 1),
        )
        self.w = self._make_reservoir()
        self.wout: np.ndarray | None = None
        self.state = np.zeros(self.reservoir_size)

    def _make_reservoir(self) -> np.ndarray:
        weights = self.rng.uniform(
            -1.0,
            1.0,
            size=(self.reservoir_size, self.reservoir_size),
        )
        mask = self.rng.random(weights.shape) < self.sparsity
        weights *= mask

        eigenvalues = np.linalg.eigvals(weights)
        radius = np.max(np.abs(eigenvalues))
        if radius == 0.0:
            return weights
        return weights * (self.spectral_radius / radius)

    def reset_state(self) -> None:
        self.state = np.zeros(self.reservoir_size)

    def _as_2d(self, values: np.ndarray, expected_dim: int, name: str) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            array = array.reshape(-1, expected_dim)
        if array.ndim != 2 or array.shape[1] != expected_dim:
            raise ValueError(f"{name} must have shape (time, {expected_dim}).")
        return array

    def _step(self, x: np.ndarray) -> np.ndarray:
        biased_input = np.concatenate(([1.0], x))
        reservoir_bias_vector = self.reservoir_bias * np.ones(self.reservoir_size)
        candidate = np.tanh(self.win @ biased_input + self.w @ self.state + reservoir_bias_vector)
        self.state = (1.0 - self.leak_rate) * self.state + self.leak_rate * candidate
        return self.state.copy()

    def _collect_states(self, inputs: np.ndarray) -> np.ndarray:
        readout_dim = self.reservoir_size + 1
        if self.include_input_in_readout:
            readout_dim += self.input_dim
        states = np.zeros((len(inputs), readout_dim))
        for t, x in enumerate(inputs):
            reservoir_state = self._step(x)
            if self.include_input_in_readout:
                states[t] = np.concatenate(([1.0], x, reservoir_state))
            else:
                states[t] = np.concatenate(([1.0], reservoir_state))
        return states

    def fit(self, inputs: np.ndarray, targets: np.ndarray) -> "EchoStateNetwork":
        x = self._as_2d(inputs, self.input_dim, "inputs")
        y = self._as_2d(targets, self.output_dim, "targets")
        if len(x) != len(y):
            raise ValueError("inputs and targets must have the same length.")
        if self.washout >= len(x):
            raise ValueError("washout must be smaller than the number of samples.")

        self.reset_state()
        states = self._collect_states(x)
        states = states[self.washout :]
        y = y[self.washout :]

        gram = states.T @ states
        ridge = self.ridge_alpha * np.eye(gram.shape[0])
        self.wout = np.linalg.solve(gram + ridge, states.T @ y).T
        return self

    def readout_feature_count(self) -> int:
        if self.wout is None:
            readout_dim = self.reservoir_size + 1
            if self.include_input_in_readout:
                readout_dim += self.input_dim
            return readout_dim
        return int(self.wout.shape[1])

    def predict(self, inputs: np.ndarray, continuation: bool = False) -> np.ndarray:
        if self.wout is None:
            raise RuntimeError("Call fit before predict.")

        x = self._as_2d(inputs, self.input_dim, "inputs")
        if not continuation:
            self.reset_state()

        states = self._collect_states(x)
        return states @ self.wout.T

    def generate(self, initial_input: np.ndarray, steps: int) -> np.ndarray:
        """Autonomously generate outputs by feeding each output back as input."""
        if self.wout is None:
            raise RuntimeError("Call fit before generate.")
        if self.input_dim != self.output_dim:
            raise ValueError("generate requires input_dim == output_dim.")

        x = np.asarray(initial_input, dtype=float).reshape(self.input_dim)
        outputs = np.zeros((steps, self.output_dim))
        for t in range(steps):
            reservoir_state = self._step(x)
            if self.include_input_in_readout:
                readout_state = np.concatenate(([1.0], x, reservoir_state))
            else:
                readout_state = np.concatenate(([1.0], reservoir_state))
            y = self.wout @ readout_state
            outputs[t] = y
            x = y
        return outputs


@dataclass
class TrialResult:
    trial: int
    seed: int | None
    rmse: float
    nrmse: float


def make_sine_data(length: int = 1200, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 24.0 * np.pi, length + prediction_steps)
    series = np.sin(t) + 0.2 * np.sin(3.0 * t)
    return to_supervised(series, prediction_steps)


def make_multi_sine_data(length: int = 1200, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 40.0 * np.pi, length + prediction_steps)
    series = (
        np.sin(t)
        + 0.45 * np.sin(2.7 * t + 0.3)
        + 0.25 * np.sin(5.1 * t + 1.1)
        + 0.15 * np.sin(8.3 * t + 0.7)
    )
    return to_supervised(series, prediction_steps)


def make_quasi_periodic_data(length: int = 1200, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 80.0 * np.pi, length + prediction_steps)
    ratio = np.sqrt(2.0)
    series = np.column_stack(
        [
            np.sin(t) + 0.35 * np.sin(ratio * t + 0.4),
            np.cos(0.5 * t + 0.2) + 0.25 * np.cos(ratio * 0.7 * t),
        ]
    )
    return to_supervised(series, prediction_steps)


def normalize_series(series: np.ndarray) -> np.ndarray:
    mean = np.mean(series, axis=0)
    std = np.std(series, axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (series - mean) / std


def to_supervised(series: np.ndarray, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    if prediction_steps < 1:
        raise ValueError("prediction_steps must be 1 or larger.")

    series = normalize_series(np.asarray(series, dtype=float))
    if series.ndim == 1:
        series = series[:, None]
    return series[:-prediction_steps], series[prediction_steps:]


def to_input_output_supervised(
    inputs: np.ndarray,
    outputs: np.ndarray,
    prediction_steps: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if prediction_steps < 1:
        raise ValueError("prediction_steps must be 1 or larger.")

    x = normalize_series(np.asarray(inputs, dtype=float))
    y = normalize_series(np.asarray(outputs, dtype=float))
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    return x[:-prediction_steps], y[prediction_steps:]


def calculate_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def calculate_nrmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    rmse = calculate_rmse(actual, predicted)
    scale = float(np.std(actual))
    if scale == 0.0:
        return float("nan")
    return rmse / scale


def make_mackey_glass_data(
    length: int = 1200,
    prediction_steps: int = 1,
    beta: float = 0.2,
    gamma: float = 0.1,
    n: int = 10,
    tau: int = 17,
    dt: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    total_length = length + tau + prediction_steps
    x = np.zeros(total_length)
    x[: tau + 1] = 1.2

    for t in range(tau, total_length - 1):
        delayed = x[t - tau]
        dx = beta * delayed / (1.0 + delayed**n) - gamma * x[t]
        x[t + 1] = x[t] + dx * dt

    return to_supervised(x[tau:], prediction_steps)


def make_mackey_glass_tau30_data(
    length: int = 1200,
    prediction_steps: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    return make_mackey_glass_data(length=length, prediction_steps=prediction_steps, tau=30)


def make_mackey_glass_tau50_data(
    length: int = 1200,
    prediction_steps: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    return make_mackey_glass_data(length=length, prediction_steps=prediction_steps, tau=50)


def make_henon_data(
    length: int = 1200,
    prediction_steps: int = 1,
    a: float = 1.4,
    b: float = 0.3,
    discard: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    total_length = length + prediction_steps + discard
    series = np.zeros((total_length, 2))
    series[0] = np.array([0.1, 0.0])

    for t in range(total_length - 1):
        x, y = series[t]
        series[t + 1] = np.array([1.0 - a * x * x + y, b * x])

    return to_supervised(series[discard:], prediction_steps)


def make_ikeda_data(
    length: int = 1200,
    prediction_steps: int = 1,
    u: float = 0.9,
    discard: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    total_length = length + prediction_steps + discard
    series = np.zeros((total_length, 2))
    series[0] = np.array([0.1, 0.0])

    for t in range(total_length - 1):
        x, y = series[t]
        theta = 0.4 - 6.0 / (1.0 + x * x + y * y)
        series[t + 1] = np.array(
            [
                1.0 + u * (x * np.cos(theta) - y * np.sin(theta)),
                u * (x * np.sin(theta) + y * np.cos(theta)),
            ]
        )

    return to_supervised(series[discard:], prediction_steps)


def make_logistic_map_data(
    length: int = 1200,
    prediction_steps: int = 1,
    r: float = 4.0,
    discard: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    total_length = length + prediction_steps + discard
    series = np.zeros(total_length)
    series[0] = 0.123456
    for t in range(total_length - 1):
        series[t + 1] = r * series[t] * (1.0 - series[t])
    return to_supervised(series[discard:], prediction_steps)


def make_tent_map_data(
    length: int = 1200,
    prediction_steps: int = 1,
    mu: float = 1.999,
    discard: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    total_length = length + prediction_steps + discard
    series = np.zeros(total_length)
    series[0] = np.sqrt(2.0) - 1.0
    for t in range(total_length - 1):
        x = series[t]
        series[t + 1] = mu * x if x < 0.5 else mu * (1.0 - x)
    return to_supervised(series[discard:], prediction_steps)


def make_narma_data(
    length: int = 1200,
    prediction_steps: int = 1,
    order: int = 10,
    feedback_scale: float | None = None,
    seed: int = 123,
    discard: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    if feedback_scale is None:
        feedback_scale = 0.05 if order <= 10 else 0.01

    total_length = length + prediction_steps + discard + order + 1
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 0.5, size=total_length)
    y = np.zeros(total_length)

    for t in range(order, total_length - 1):
        history_sum = float(np.sum(y[t - order + 1 : t + 1]))
        y[t + 1] = (
            0.3 * y[t]
            + feedback_scale * y[t] * history_sum
            + 1.5 * u[t - order + 1] * u[t]
            + 0.1
        )

    start = discard + order
    stop = start + length + prediction_steps
    return to_input_output_supervised(u[start:stop], y[start:stop], prediction_steps)


def make_narma10_data(length: int = 1200, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    return make_narma_data(length=length, prediction_steps=prediction_steps, order=10)


def make_narma20_data(length: int = 1200, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    return make_narma_data(length=length, prediction_steps=prediction_steps, order=20)


def rk4_step(
    state: np.ndarray,
    dt: float,
    derivative,
) -> np.ndarray:
    k1 = derivative(state)
    k2 = derivative(state + 0.5 * dt * k1)
    k3 = derivative(state + 0.5 * dt * k2)
    k4 = derivative(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def make_lorenz_series(
    length: int = 1200,
    prediction_steps: int = 1,
    dt: float = 0.01,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    def derivative(state: np.ndarray) -> np.ndarray:
        x, y, z = state
        return np.array(
            [
                sigma * (y - x),
                x * (rho - z) - y,
                x * y - beta * z,
            ]
        )

    series = np.zeros((length + prediction_steps, 3))
    series[0] = np.array([1.0, 1.0, 1.0])
    for t in range(len(series) - 1):
        series[t + 1] = rk4_step(series[t], dt, derivative)
    return series


def make_lorenz_data(
    length: int = 1200,
    prediction_steps: int = 1,
    dt: float = 0.01,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    series = make_lorenz_series(
        length=length,
        prediction_steps=prediction_steps,
        dt=dt,
        sigma=sigma,
        rho=rho,
        beta=beta,
    )
    return to_supervised(series, prediction_steps)


def make_lorenz96_data(
    length: int = 1200,
    prediction_steps: int = 1,
    dt: float = 0.01,
    dimension: int = 40,
    forcing: float = 8.0,
    discard: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    def derivative(state: np.ndarray) -> np.ndarray:
        return (np.roll(state, -1) - np.roll(state, 2)) * np.roll(state, 1) - state + forcing

    total_length = length + prediction_steps + discard
    state = np.full(dimension, forcing, dtype=float)
    state[0] += 0.01
    raw = np.zeros((total_length, dimension))
    for t in range(total_length):
        raw[t] = state
        state = rk4_step(state, dt, derivative)

    return to_supervised(raw[discard:], prediction_steps)


def make_lorenz_noisy_data(
    length: int = 1200,
    prediction_steps: int = 1,
    noise_std: float = 0.05,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    series = make_lorenz_series(length=length, prediction_steps=prediction_steps)
    clean = normalize_series(series)
    rng = np.random.default_rng(seed)
    noisy_inputs = clean + rng.normal(0.0, noise_std, size=clean.shape)
    return noisy_inputs[:-prediction_steps], clean[prediction_steps:]


def make_rossler_data(
    length: int = 1200,
    prediction_steps: int = 1,
    dt: float = 0.05,
    a: float = 0.2,
    b: float = 0.2,
    c: float = 5.7,
) -> tuple[np.ndarray, np.ndarray]:
    def derivative(state: np.ndarray) -> np.ndarray:
        x, y, z = state
        return np.array(
            [
                -y - z,
                x + a * y,
                b + z * (x - c),
            ]
        )

    series = np.zeros((length + prediction_steps, 3))
    series[0] = np.array([1.0, 0.0, 0.0])
    for t in range(len(series) - 1):
        series[t + 1] = rk4_step(series[t], dt, derivative)
    return to_supervised(series, prediction_steps)


def make_chua_data(
    length: int = 1200,
    prediction_steps: int = 1,
    dt: float = 0.01,
    alpha: float = 15.6,
    beta: float = 28.0,
    m0: float = -1.143,
    m1: float = -0.714,
) -> tuple[np.ndarray, np.ndarray]:
    def chua_nonlinearity(x: float) -> float:
        return m1 * x + 0.5 * (m0 - m1) * (abs(x + 1.0) - abs(x - 1.0))

    def derivative(state: np.ndarray) -> np.ndarray:
        x, y, z = state
        return np.array(
            [
                alpha * (y - x - chua_nonlinearity(x)),
                x - y + z,
                -beta * y,
            ]
        )

    series = np.zeros((length + prediction_steps, 3))
    series[0] = np.array([0.7, 0.0, 0.0])
    for t in range(len(series) - 1):
        series[t + 1] = rk4_step(series[t], dt, derivative)
    return to_supervised(series, prediction_steps)


def make_duffing_data(
    length: int = 1200,
    prediction_steps: int = 1,
    dt: float = 0.05,
    delta: float = 0.2,
    alpha: float = -1.0,
    beta: float = 1.0,
    gamma: float = 0.3,
    omega: float = 1.2,
    discard: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    def derivative(state: np.ndarray) -> np.ndarray:
        x, v, phi = state
        return np.array(
            [
                v,
                -delta * v - alpha * x - beta * x**3 + gamma * np.cos(phi),
                omega,
            ]
        )

    total_length = length + prediction_steps + discard
    state = np.array([0.1, 0.0, 0.0])
    raw = np.zeros((total_length, 3))
    for t in range(total_length):
        raw[t] = state
        state = rk4_step(state, dt, derivative)

    usable = raw[discard:]
    x_v = usable[:, :2]
    phi = usable[:, 2]
    inputs = np.column_stack([x_v, np.sin(phi), np.cos(phi)])
    return to_input_output_supervised(inputs, x_v, prediction_steps)


def make_series(
    name: str,
    length: int,
    prediction_steps: int,
) -> tuple[str, np.ndarray, np.ndarray]:
    normalized_name = name.lower().replace("_", "-")
    aliases = {
        "sine": "sine",
        "sin": "sine",
        "multi-sine": "multi-sine",
        "multisine": "multi-sine",
        "quasi-periodic": "quasi-periodic",
        "quasiperiodic": "quasi-periodic",
        "mackey-glass": "mackey-glass",
        "mackey": "mackey-glass",
        "makky-glass": "mackey-glass",
        "makky": "mackey-glass",
        "mackey-glass-tau30": "mackey-glass-tau30",
        "mackey-tau30": "mackey-glass-tau30",
        "mackey-glass-tau50": "mackey-glass-tau50",
        "mackey-tau50": "mackey-glass-tau50",
        "henon": "henon",
        "henon-map": "henon",
        "hénon": "henon",
        "ikeda": "ikeda",
        "ikeda-map": "ikeda",
        "logistic": "logistic-map",
        "logistic-map": "logistic-map",
        "tent": "tent-map",
        "tent-map": "tent-map",
        "narma10": "narma10",
        "narma-10": "narma10",
        "narma20": "narma20",
        "narma-20": "narma20",
        "lorenz": "lorenz",
        "lorenz96": "lorenz-96",
        "lorenz-96": "lorenz-96",
        "lorenz-96-40": "lorenz-96",
        "lorenz-noise": "lorenz-noise",
        "lorenz-noisy": "lorenz-noise",
        "noisy-lorenz": "lorenz-noise",
        "rossler": "rossler",
        "roessler": "rossler",
        "chua": "chua",
        "chua-circuit": "chua",
        "double-scroll": "chua",
        "duffing": "duffing",
        "duffing-oscillator": "duffing",
    }
    series_name = aliases.get(normalized_name)
    if series_name is None:
        valid = ", ".join(sorted(set(aliases.values())))
        raise ValueError(f"Unknown series '{name}'. Choose from: {valid}.")

    makers = {
        "sine": make_sine_data,
        "multi-sine": make_multi_sine_data,
        "quasi-periodic": make_quasi_periodic_data,
        "mackey-glass": make_mackey_glass_data,
        "mackey-glass-tau30": make_mackey_glass_tau30_data,
        "mackey-glass-tau50": make_mackey_glass_tau50_data,
        "henon": make_henon_data,
        "ikeda": make_ikeda_data,
        "logistic-map": make_logistic_map_data,
        "tent-map": make_tent_map_data,
        "narma10": make_narma10_data,
        "narma20": make_narma20_data,
        "lorenz": make_lorenz_data,
        "lorenz-96": make_lorenz96_data,
        "lorenz-noise": make_lorenz_noisy_data,
        "rossler": make_rossler_data,
        "chua": make_chua_data,
        "duffing": make_duffing_data,
    }
    inputs, targets = makers[series_name](
        length=length,
        prediction_steps=prediction_steps,
    )
    return series_name, inputs, targets


def plot_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    series_name: str,
    prediction_steps: int,
    output_path: str | Path,
    max_points: int = 500,
    show: bool = False,
) -> Path:
    output_path = Path(output_path).resolve()
    config_dir = Path(output_path).resolve().parent / ".matplotlib"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config_dir))

    if not show:
        import matplotlib

        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    Path(output_path).resolve().parent.mkdir(parents=True, exist_ok=True)
    points = min(max_points, len(actual), len(predicted))
    time = np.arange(points)
    actual = actual[:points]
    predicted = predicted[:points]
    dims = actual.shape[1]

    fig, axes = plt.subplots(dims, 1, figsize=(10, 2.8 * dims), sharex=True)
    if dims == 1:
        axes = [axes]

    for dim, ax in enumerate(axes):
        ax.plot(time, actual[:, dim], label="actual", linewidth=1.8)
        ax.plot(time, predicted[:, dim], label="predicted", linewidth=1.3, linestyle="--")
        ax.set_ylabel(f"dim {dim + 1}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("test time index")
    fig.suptitle(f"{series_name} ESN {prediction_steps}-step prediction")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def default_plot_path(series_name: str, prediction_steps: int) -> Path:
    filename = f"{series_name}_{prediction_steps}step_prediction.png"
    return Path.cwd() / "esn_plots" / filename


def make_run_directory(series_name: str, prediction_steps: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirname = f"{series_name}_{prediction_steps}step_{timestamp}"
    return Path.cwd() / "esn_results" / dirname


def save_loop_results(
    run_dir: Path,
    args: argparse.Namespace,
    series_name: str,
    dimensions: int,
    train_len: int,
    test_len: int,
    trial_results: list[TrialResult],
    actual: np.ndarray,
    mean_predicted: np.ndarray,
    std_predicted: np.ndarray,
    plot_path: Path | None,
) -> tuple[Path, Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    predictions_path = run_dir / "predictions.csv"
    metrics_path = run_dir / "trial_metrics.csv"

    rmse_values = np.array([result.rmse for result in trial_results], dtype=float)
    nrmse_values = np.array([result.nrmse for result in trial_results], dtype=float)

    summary = {
        "series": series_name,
        "prediction_steps": args.steps,
        "dimensions": dimensions,
        "length": args.length,
        "train_samples": train_len,
        "test_samples": test_len,
        "trials": args.trials,
        "rmse": {
            "mean": float(np.mean(rmse_values)),
            "std": float(np.std(rmse_values)),
            "min": float(np.min(rmse_values)),
            "max": float(np.max(rmse_values)),
        },
        "nrmse": {
            "mean": float(np.mean(nrmse_values)),
            "std": float(np.std(nrmse_values)),
            "min": float(np.min(nrmse_values)),
            "max": float(np.max(nrmse_values)),
        },
        "parameters": {
            "reservoir_size": args.reservoir_size,
            "spectral_radius": args.spectral_radius,
            "leak_rate": args.leak_rate,
            "ridge_alpha": args.ridge_alpha,
            "reservoir_bias": args.reservoir_bias,
            "washout": args.washout,
            "sparsity": args.sparsity,
            "base_seed": args.seed,
            "trial_seeds": [result.seed for result in trial_results],
        },
        "files": {
            "predictions_csv": str(predictions_path),
            "trial_metrics_csv": str(metrics_path),
            "plot": str(plot_path) if plot_path is not None else None,
        },
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["trial", "seed", "rmse", "nrmse"])
        for result in trial_results:
            writer.writerow([result.trial, result.seed, result.rmse, result.nrmse])

    header = ["test_index"]
    for dim in range(dimensions):
        header.extend(
            [
                f"actual_dim{dim + 1}",
                f"mean_predicted_dim{dim + 1}",
                f"std_predicted_dim{dim + 1}",
                f"mean_error_dim{dim + 1}",
            ]
        )

    with predictions_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        rows = zip(actual, mean_predicted, std_predicted)
        for index, (actual_row, predicted_row, std_row) in enumerate(rows):
            row: list[float | int] = [index]
            values = zip(actual_row, predicted_row, std_row)
            for actual_value, predicted_value, std_value in values:
                row.extend(
                    [
                        float(actual_value),
                        float(predicted_value),
                        float(std_value),
                        float(predicted_value - actual_value),
                    ]
                )
            writer.writerow(row)

    return summary_path, predictions_path, metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeated ESN trials on a selected time series.")
    parser.add_argument(
        "--series",
        default="lorenz",
        help="Prediction target: sine, multi-sine, quasi-periodic, mackey-glass, henon, ikeda, logistic-map, tent-map, narma10, narma20, lorenz, lorenz-96, lorenz-noise, rossler, chua, or duffing.",
    )
    parser.add_argument("--length", type=int, default=2000, help="Number of samples.")
    parser.add_argument("--train-len", type=int, default=1400, help="Training samples.")
    parser.add_argument("--steps", type=int, default=5, help="Prediction steps ahead.")
    parser.add_argument("--reservoir-size", type=int, default=300)
    parser.add_argument("--spectral-radius", type=float, default=0.9)
    parser.add_argument("--leak-rate", type=float, default=0.4)
    parser.add_argument("--ridge-alpha", type=float, default=1e-5)
    parser.add_argument(
        "--reservoir-bias",
        type=float,
        default=0.0,
        help="Scalar bias xi added to every reservoir unit inside tanh.",
    )
    parser.add_argument("--washout", type=int, default=100)
    parser.add_argument("--sparsity", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--trials", type=int, default=10, help="Number of repeated trials.")
    parser.add_argument("--plot", action="store_true", help="Save a prediction plot.")
    parser.add_argument("--no-plot", action="store_true", help="Do not save a prediction plot.")
    parser.add_argument("--plot-file", default=None, help="Plot output file.")
    parser.add_argument("--plot-points", type=int, default=500, help="Maximum plotted test points.")
    parser.add_argument("--show-plot", action="store_true", help="Show the plot window.")
    parser.add_argument("--result-dir", default=None, help="Directory for summary and prediction files.")
    parser.add_argument("--no-save-results", action="store_true", help="Do not save summary or CSV files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trials < 1:
        raise ValueError("trials must be 1 or larger.")

    series_name, inputs, targets = make_series(args.series, args.length, args.steps)
    train_len = args.train_len
    if train_len <= args.washout or train_len >= len(inputs):
        raise ValueError("train-len must be larger than washout and smaller than length.")

    actual_test = targets[train_len:]
    prediction_runs: list[np.ndarray] = []
    trial_results: list[TrialResult] = []

    print(f"Series: {series_name}")
    print(f"Prediction steps: {args.steps}")
    print(f"Dimensions: {inputs.shape[1]}")
    print(f"Train samples: {train_len}, test samples: {len(inputs) - train_len}")
    print(f"Trials: {args.trials}")

    for trial in range(1, args.trials + 1):
        trial_seed = args.seed + trial - 1
        esn = EchoStateNetwork(
            input_dim=inputs.shape[1],
            output_dim=targets.shape[1],
            reservoir_size=args.reservoir_size,
            spectral_radius=args.spectral_radius,
            leak_rate=args.leak_rate,
            ridge_alpha=args.ridge_alpha,
            reservoir_bias=args.reservoir_bias,
            washout=args.washout,
            random_state=trial_seed,
            sparsity=args.sparsity,
        )
        esn.fit(inputs[:train_len], targets[:train_len])

        predictions = esn.predict(inputs[train_len:], continuation=True)
        rmse = calculate_rmse(actual_test, predictions)
        nrmse = calculate_nrmse(actual_test, predictions)
        prediction_runs.append(predictions)
        trial_results.append(TrialResult(trial=trial, seed=trial_seed, rmse=rmse, nrmse=nrmse))
        print(f"Trial {trial:02d}: seed={trial_seed}, RMSE={rmse:.6f}, NRMSE={nrmse:.6f}")

    prediction_stack = np.stack(prediction_runs, axis=0)
    mean_predictions = np.mean(prediction_stack, axis=0)
    std_predictions = np.std(prediction_stack, axis=0)
    rmse_values = np.array([result.rmse for result in trial_results], dtype=float)
    nrmse_values = np.array([result.nrmse for result in trial_results], dtype=float)

    print(f"Mean RMSE: {np.mean(rmse_values):.6f} +/- {np.std(rmse_values):.6f}")
    print(f"Mean NRMSE: {np.mean(nrmse_values):.6f} +/- {np.std(nrmse_values):.6f}")
    print("First 10 mean predictions:")
    for actual, predicted in zip(actual_test[:10], mean_predictions[:10]):
        actual_text = np.array2string(actual, precision=4, floatmode="fixed")
        predicted_text = np.array2string(predicted, precision=4, floatmode="fixed")
        print(f"actual={actual_text}, predicted={predicted_text}")

    run_dir = Path(args.result_dir).resolve() if args.result_dir else make_run_directory(series_name, args.steps)
    saved_path = None
    if not args.no_plot or args.plot or args.show_plot:
        plot_file = args.plot_file or run_dir / f"{series_name}_{args.steps}step_prediction.png"
        saved_path = plot_predictions(
            actual_test,
            mean_predictions,
            series_name,
            args.steps,
            plot_file,
            args.plot_points,
            args.show_plot,
        )
        print(f"Saved plot: {saved_path}")

    if not args.no_save_results:
        summary_path, predictions_path, metrics_path = save_loop_results(
            run_dir,
            args,
            series_name,
            inputs.shape[1],
            train_len,
            len(inputs) - train_len,
            trial_results,
            actual_test,
            mean_predictions,
            std_predictions,
            saved_path,
        )
        print(f"Saved summary: {summary_path}")
        print(f"Saved predictions: {predictions_path}")
        print(f"Saved trial metrics: {metrics_path}")


if __name__ == "__main__":
    main()

#python ESN.py --series lorenz --length 3000 --train-len 2000 --steps 5 --reservoir-size 500 --spectral-radius 0.9 --leak-rate 0.4 --ridge-alpha 1e-5 --washout 100 --sparsity 0.08 --seed 42 --reservoir-bias 0.1
#
# Defaults:
# --series lorenz
# --length 2000
# --train-len 1400
# --steps 5
# --trials 10
# --reservoir-size 300
# --spectral-radius 0.9
# --leak-rate 0.4
# --ridge-alpha 1e-5
# --washout 100
# --sparsity 0.08
# --seed 42
# --reservoir-bias 0.0

#--series sine, multi-sine, quasi-periodic, mackey-glass, henon, ikeda, logistic-map, tent-map, narma10, narma20, lorenz, lorenz-96, lorenz-noise, rossler, chua, duffing
#--length サンプル数
#--train-len 学習に使うサンプル数
#--steps ステップ数
#--trials 試行数

#--reservoir-size リザバーサイズ
#--spectral-radius スペクトル半径
#--leak-rate リーク率
#--ridge-alpha Ridge回帰の正則化係数
#--washout ウォッシュアウト
#--sparsity スパース率
#--seed 乱数シード
#--reservoir-bias 0.1

#--plot 予測グラフを保存
#--no-plot グラフ保存しない
#--plot-file グラフ保存先(名)
#    esn_results\my_experiment\my_plot.png
#--plot-points グラフに表示する最大点数
#--show-plot グラフウィンドウを表示
#--result-dir 結果保存ディレクトリ
#    esn_results\my_experiment
#--no-save-results summary.json と predictions.csv を保存しない
