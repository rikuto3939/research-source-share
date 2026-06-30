from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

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
class ChaoticEchoStateNetwork:
    """Chaotic Echo State Network based on chaotic neurons with time-history terms.

    This implementation follows the ChESN reservoir equations used in
    Ebato et al., Scientific Reports 2024, Eq. (4):

        x(t+1) = f(xi(t+1) + eta(t+1) + zeta(t+1))
        xi(t+1) = k_e xi(t) + Win u(t+1)
        eta(t+1) = k_f eta(t) + W x(t)
        zeta(t+1) = k_r zeta(t) - alpha x(t) + theta

    The readout is trained by ridge regression only, matching the ESN style.
    By default, the readout features are [1, x(t), x(t)^2], following the paper.
    """

    input_dim: int
    output_dim: int
    reservoir_size: int = 300
    spectral_radius: float = 0.9
    input_scale: float = 1.0
    ridge_alpha: float = 1e-5
    reservoir_bias: float = 0.0
    include_input_in_readout: bool = False
    include_squared_state: bool = True
    washout: int = 100
    random_state: int | None = None
    sparsity: float = 0.1
    input_decay: float = 0.01
    feedback_decay: float = 0.5
    refractory_decay: float = 0.5
    refractory_scale: float = 0.9
    threshold: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.input_decay < 1.0:
            raise ValueError("input_decay must be in [0, 1).")
        if not 0.0 <= self.feedback_decay < 1.0:
            raise ValueError("feedback_decay must be in [0, 1).")
        if not 0.0 <= self.refractory_decay < 1.0:
            raise ValueError("refractory_decay must be in [0, 1).")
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
        self.xi = np.zeros(self.reservoir_size)
        self.eta = np.zeros(self.reservoir_size)
        self.zeta = np.zeros(self.reservoir_size)

    def _make_reservoir(self) -> np.ndarray:
        weights = self.rng.uniform(-1.0, 1.0, size=(self.reservoir_size, self.reservoir_size))
        mask = self.rng.random(weights.shape) < self.sparsity
        weights *= mask
        eigenvalues = np.linalg.eigvals(weights)
        radius = np.max(np.abs(eigenvalues))
        if radius == 0.0:
            return weights
        return weights * (self.spectral_radius / radius)

    def reset_state(self) -> None:
        self.state = np.zeros(self.reservoir_size)
        self.xi = np.zeros(self.reservoir_size)
        self.eta = np.zeros(self.reservoir_size)
        self.zeta = np.zeros(self.reservoir_size)

    def _as_2d(self, values: np.ndarray, expected_dim: int, name: str) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            array = array.reshape(-1, expected_dim)
        if array.ndim != 2 or array.shape[1] != expected_dim:
            raise ValueError(f"{name} must have shape (time, {expected_dim}).")
        return array

    def _step(self, x: np.ndarray) -> np.ndarray:
        previous_state = self.state
        biased_input = np.concatenate(([1.0], x))
        self.xi = self.input_decay * self.xi + self.win @ biased_input
        self.eta = self.feedback_decay * self.eta + self.w @ previous_state
        self.zeta = (
            self.refractory_decay * self.zeta
            - self.refractory_scale * previous_state
            + self.threshold
            + self.reservoir_bias
        )
        self.state = np.tanh(self.xi + self.eta + self.zeta)
        return self.state.copy()

    def _readout_state(self, x: np.ndarray, reservoir_state: np.ndarray) -> np.ndarray:
        parts = [np.array([1.0])]
        if self.include_input_in_readout:
            parts.append(x)
        parts.append(reservoir_state)
        if self.include_squared_state:
            parts.append(reservoir_state * reservoir_state)
        return np.concatenate(parts)

    def _collect_states(self, inputs: np.ndarray) -> np.ndarray:
        readout_dim = self.readout_feature_count()
        states = np.zeros((len(inputs), readout_dim))
        for t, x in enumerate(inputs):
            reservoir_state = self._step(x)
            states[t] = self._readout_state(x, reservoir_state)
        return states

    def fit(self, inputs: np.ndarray, targets: np.ndarray) -> "ChaoticEchoStateNetwork":
        x = self._as_2d(inputs, self.input_dim, "inputs")
        y = self._as_2d(targets, self.output_dim, "targets")
        if len(x) != len(y):
            raise ValueError("inputs and targets must have the same length.")
        if self.washout >= len(x):
            raise ValueError("washout must be smaller than the number of samples.")

        self.reset_state()
        states = self._collect_states(x)[self.washout :]
        y = y[self.washout :]
        gram = states.T @ states
        ridge = self.ridge_alpha * np.eye(gram.shape[0])
        self.wout = np.linalg.solve(gram + ridge, states.T @ y).T
        return self

    def readout_feature_count(self) -> int:
        count = 1 + self.reservoir_size
        if self.include_input_in_readout:
            count += self.input_dim
        if self.include_squared_state:
            count += self.reservoir_size
        return count if self.wout is None else int(self.wout.shape[1])

    def predict(self, inputs: np.ndarray, continuation: bool = False) -> np.ndarray:
        if self.wout is None:
            raise RuntimeError("Call fit before predict.")
        x = self._as_2d(inputs, self.input_dim, "inputs")
        if not continuation:
            self.reset_state()
        states = self._collect_states(x)
        return states @ self.wout.T

    def generate(self, initial_input: np.ndarray, steps: int) -> np.ndarray:
        if self.wout is None:
            raise RuntimeError("Call fit before generate.")
        if self.input_dim != self.output_dim:
            raise ValueError("generate requires input_dim == output_dim.")
        x = np.asarray(initial_input, dtype=float).reshape(self.input_dim)
        outputs = np.zeros((steps, self.output_dim))
        for t in range(steps):
            reservoir_state = self._step(x)
            readout_state = self._readout_state(x, reservoir_state)
            y = self.wout @ readout_state
            outputs[t] = y
            x = y
        return outputs


EchoStateNetwork = ChaoticEchoStateNetwork


def normalize_series(series: np.ndarray) -> np.ndarray:
    series = np.asarray(series, dtype=float)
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


def make_sine_data(length: int = 1200, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 24.0 * np.pi, length + prediction_steps)
    series = np.sin(t) + 0.2 * np.sin(3.0 * t)
    return to_supervised(series, prediction_steps)


def make_lorenz_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    sigma = 10.0
    rho = 28.0
    beta = 8.0 / 3.0
    total = length + prediction_steps
    xyz = np.zeros((total, 3))
    xyz[0] = np.array([1.0, 1.0, 1.0])
    for t in range(total - 1):
        def f(v: np.ndarray) -> np.ndarray:
            x, y, z = v
            return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])
        v = xyz[t]
        k1 = f(v)
        k2 = f(v + 0.5 * dt * k1)
        k3 = f(v + 0.5 * dt * k2)
        k4 = f(v + dt * k3)
        xyz[t + 1] = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return to_supervised(xyz, prediction_steps)


def make_rossler_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    a = 0.2
    b = 0.2
    c = 5.7
    total = length + prediction_steps
    xyz = np.zeros((total, 3))
    xyz[0] = np.array([0.1, 0.0, 0.0])
    for t in range(total - 1):
        def f(v: np.ndarray) -> np.ndarray:
            x, y, z = v
            return np.array([-y - z, x + a * y, b + z * (x - c)])
        v = xyz[t]
        k1 = f(v)
        k2 = f(v + 0.5 * dt * k1)
        k3 = f(v + 0.5 * dt * k2)
        k4 = f(v + dt * k3)
        xyz[t + 1] = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return to_supervised(xyz, prediction_steps)


def integrate_rk4(
    derivative,
    initial_state: np.ndarray,
    steps: int,
    dt: float,
    transient: int = 0,
) -> np.ndarray:
    total = steps + transient
    values = np.zeros((total, len(initial_state)))
    values[0] = np.asarray(initial_state, dtype=float)
    for t in range(total - 1):
        v = values[t]
        k1 = derivative(v)
        k2 = derivative(v + 0.5 * dt * k1)
        k3 = derivative(v + 0.5 * dt * k2)
        k4 = derivative(v + dt * k3)
        values[t + 1] = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return values[transient:]


def make_chen_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    a = 35.0
    b = 3.0
    c = 28.0
    total = length + prediction_steps

    def f(v: np.ndarray) -> np.ndarray:
        x, y, z = v
        return np.array([a * (y - x), (c - a) * x - x * z + c * y, x * y - b * z])

    xyz = integrate_rk4(f, np.array([1.0, 1.0, 1.0]), total, dt, transient=1000)
    return to_supervised(xyz, prediction_steps)


def make_chua_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    alpha = 15.6
    beta = 28.0
    m0 = -1.143
    m1 = -0.714
    total = length + prediction_steps

    def chua_nonlinearity(x: float) -> float:
        return m1 * x + 0.5 * (m0 - m1) * (abs(x + 1.0) - abs(x - 1.0))

    def f(v: np.ndarray) -> np.ndarray:
        x, y, z = v
        return np.array([alpha * (y - x - chua_nonlinearity(x)), x - y + z, -beta * y])

    xyz = integrate_rk4(f, np.array([0.7, 0.0, 0.0]), total, dt, transient=1000)
    return to_supervised(xyz, prediction_steps)


def make_thomas_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    b = 0.208186
    total = length + prediction_steps

    def f(v: np.ndarray) -> np.ndarray:
        x, y, z = v
        return np.array([np.sin(y) - b * x, np.sin(z) - b * y, np.sin(x) - b * z])

    xyz = integrate_rk4(f, np.array([0.1, 0.0, 0.0]), total, dt, transient=1000)
    return to_supervised(xyz, prediction_steps)


def make_aizawa_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    a = 0.95
    b = 0.7
    c = 0.6
    d = 3.5
    e = 0.25
    f_param = 0.1
    total = length + prediction_steps

    def f(v: np.ndarray) -> np.ndarray:
        x, y, z = v
        radius2 = x * x + y * y
        return np.array(
            [
                (z - b) * x - d * y,
                d * x + (z - b) * y,
                c + a * z - (z**3) / 3.0 - radius2 * (1.0 + e * z) + f_param * z * (x**3),
            ]
        )

    xyz = integrate_rk4(f, np.array([0.1, 0.0, 0.0]), total, dt, transient=2000)
    return to_supervised(xyz, prediction_steps)


def make_halvorsen_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    a = 1.4
    total = length + prediction_steps

    def f(v: np.ndarray) -> np.ndarray:
        x, y, z = v
        return np.array(
            [
                -a * x - 4.0 * y - 4.0 * z - y * y,
                -a * y - 4.0 * z - 4.0 * x - z * z,
                -a * z - 4.0 * x - 4.0 * y - x * x,
            ]
        )

    xyz = integrate_rk4(f, np.array([1.0, 0.0, 0.0]), total, dt, transient=2000)
    return to_supervised(xyz, prediction_steps)


def make_dadras_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    a = 3.0
    b = 2.7
    c = 1.7
    d = 2.0
    e = 9.0
    total = length + prediction_steps

    def f(v: np.ndarray) -> np.ndarray:
        x, y, z = v
        return np.array([y - a * x + b * y * z, c * y - x * z + z, d * x * y - e * z])

    xyz = integrate_rk4(f, np.array([1.0, 1.0, 1.0]), total, dt, transient=2000)
    return to_supervised(xyz, prediction_steps)


def make_rucklidge_data(length: int = 1200, prediction_steps: int = 1, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    kappa = 2.0
    lam = 6.7
    total = length + prediction_steps

    def f(v: np.ndarray) -> np.ndarray:
        x, y, z = v
        return np.array([-kappa * x + lam * y - y * z, x, -z + y * y])

    xyz = integrate_rk4(f, np.array([1.0, 0.0, 4.5]), total, dt, transient=2000)
    return to_supervised(xyz, prediction_steps)


def make_lorenz96_data(
    length: int = 1200,
    prediction_steps: int = 1,
    dt: float = 0.01,
    variables: int = 20,
    forcing: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    total = length + prediction_steps

    def f(v: np.ndarray) -> np.ndarray:
        return (np.roll(v, -1) - np.roll(v, 2)) * np.roll(v, 1) - v + forcing

    initial = forcing * np.ones(variables)
    initial[0] += 0.01
    values = integrate_rk4(f, initial, total, dt, transient=2000)
    return to_supervised(values, prediction_steps)


def make_kuramoto_sivashinsky_data(
    length: int = 1200,
    prediction_steps: int = 1,
    grid_size: int = 32,
    domain_length: float = 22.0,
    dt: float = 0.25,
    transient: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    total = length + prediction_steps + transient
    x = domain_length * np.arange(grid_size) / grid_size
    u = np.cos(2.0 * np.pi * x / domain_length) * (1.0 + np.sin(2.0 * np.pi * x / domain_length))
    u = u.astype(float)

    k = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=domain_length / grid_size)
    linear = k * k - k**4
    e = np.exp(dt * linear)
    e2 = np.exp(0.5 * dt * linear)
    m = 16
    roots = np.exp(1j * np.pi * (np.arange(1, m + 1) - 0.5) / m)
    lr = dt * linear[:, None] + roots[None, :]
    q = dt * np.real(np.mean((np.exp(lr / 2.0) - 1.0) / lr, axis=1))
    f1 = dt * np.real(np.mean((-4.0 - lr + np.exp(lr) * (4.0 - 3.0 * lr + lr**2)) / lr**3, axis=1))
    f2 = dt * np.real(np.mean((2.0 + lr + np.exp(lr) * (-2.0 + lr)) / lr**3, axis=1))
    f3 = dt * np.real(np.mean((-4.0 - 3.0 * lr - lr**2 + np.exp(lr) * (4.0 - lr)) / lr**3, axis=1))
    nonlinear_factor = -0.5j * k

    def nonlinear(v_hat: np.ndarray) -> np.ndarray:
        values = np.fft.ifft(v_hat).real
        return nonlinear_factor * np.fft.fft(values * values)

    v = np.fft.fft(u)
    values = np.zeros((total - transient, grid_size))
    out_index = 0
    for step in range(total):
        nv = nonlinear(v)
        a = e2 * v + q * nv
        na = nonlinear(a)
        b = e2 * v + q * na
        nb = nonlinear(b)
        c = e2 * a + q * (2.0 * nb - nv)
        nc = nonlinear(c)
        v = e * v + nv * f1 + 2.0 * (na + nb) * f2 + nc * f3
        if step >= transient:
            values[out_index] = np.fft.ifft(v).real
            out_index += 1
    return to_supervised(values, prediction_steps)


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
        x[t + 1] = x[t] + dt * dx
    return to_supervised(x[tau:], prediction_steps)


def make_narma10_data(length: int = 1200, prediction_steps: int = 1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    total = length + prediction_steps + 20
    u = rng.uniform(0.0, 0.5, total)
    y = np.zeros(total)
    order = 10
    for t in range(order, total - 1):
        y[t + 1] = (
            0.3 * y[t]
            + 0.05 * y[t] * np.sum(y[t - order + 1 : t + 1])
            + 1.5 * u[t - order + 1] * u[t]
            + 0.1
        )
    return to_supervised(y[20:], prediction_steps)


def make_series(name: str, length: int = 1200, prediction_steps: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = name.lower().replace("_", "-")
    if key == "sine":
        inputs, targets = make_sine_data(length, prediction_steps)
    elif key == "lorenz":
        inputs, targets = make_lorenz_data(length, prediction_steps)
    elif key == "rossler":
        inputs, targets = make_rossler_data(length, prediction_steps)
    elif key == "chen":
        inputs, targets = make_chen_data(length, prediction_steps)
    elif key == "chua":
        inputs, targets = make_chua_data(length, prediction_steps)
    elif key == "thomas":
        inputs, targets = make_thomas_data(length, prediction_steps)
    elif key == "aizawa":
        inputs, targets = make_aizawa_data(length, prediction_steps)
    elif key == "halvorsen":
        inputs, targets = make_halvorsen_data(length, prediction_steps)
    elif key == "dadras":
        inputs, targets = make_dadras_data(length, prediction_steps)
    elif key == "rucklidge":
        inputs, targets = make_rucklidge_data(length, prediction_steps)
    elif key == "lorenz96":
        inputs, targets = make_lorenz96_data(length, prediction_steps)
    elif key in {"ks", "kuramoto-sivashinsky"}:
        inputs, targets = make_kuramoto_sivashinsky_data(length, prediction_steps)
    elif key == "mackey-glass":
        inputs, targets = make_mackey_glass_data(length, prediction_steps)
    elif key == "narma10":
        inputs, targets = make_narma10_data(length, prediction_steps)
    else:
        raise ValueError(f"Unknown series: {name}")
    time = np.arange(len(inputs))
    return time, inputs, targets


def evaluate_once(args: argparse.Namespace, seed: int) -> tuple[float, float]:
    _, inputs, targets = make_series(args.series, args.length, args.steps)
    train_len = args.train_len
    actual = targets[train_len:]
    model = ChaoticEchoStateNetwork(
        input_dim=inputs.shape[1],
        output_dim=targets.shape[1],
        reservoir_size=args.reservoir_size,
        spectral_radius=args.spectral_radius,
        input_scale=args.input_scale,
        ridge_alpha=args.ridge_alpha,
        reservoir_bias=args.reservoir_bias,
        include_input_in_readout=args.include_input_readout,
        include_squared_state=not args.disable_squared_state_readout,
        washout=args.washout,
        random_state=seed,
        sparsity=args.sparsity,
        input_decay=args.input_decay,
        feedback_decay=args.feedback_decay,
        refractory_decay=args.refractory_decay,
        refractory_scale=args.refractory_scale,
        threshold=args.threshold,
    )
    model.fit(inputs[:train_len], targets[:train_len])
    predictions = model.predict(inputs[train_len:], continuation=True)
    return calculate_rmse(actual, predictions), calculate_nrmse(actual, predictions)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a paper-style Chaotic Echo State Network time-series prediction demo.")
    parser.add_argument("--series", default="lorenz")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--length", type=int, default=2000)
    parser.add_argument("--train-len", type=int, default=1400)
    parser.add_argument("--reservoir-size", type=int, default=100)
    parser.add_argument("--spectral-radius", type=float, default=0.9)
    parser.add_argument("--input-scale", type=float, default=0.9)
    parser.add_argument("--ridge-alpha", type=float, default=1e-5)
    parser.add_argument("--reservoir-bias", type=float, default=0.0)
    parser.add_argument("--sparsity", type=float, default=0.1)
    parser.add_argument("--washout", type=int, default=100)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-decay", type=float, default=0.01)
    parser.add_argument("--feedback-decay", type=float, default=0.5)
    parser.add_argument("--refractory-decay", type=float, default=0.5)
    parser.add_argument("--refractory-scale", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--include-input-readout", action="store_true")
    parser.add_argument("--disable-squared-state-readout", action="store_true")
    parser.add_argument("--output", default="chesn_results/chesn_lorenz5.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    rmses = []
    nrmses = []
    for trial in range(args.trials):
        seed = args.seed + trial
        rmse, nrmse = evaluate_once(args, seed)
        rmses.append(rmse)
        nrmses.append(nrmse)
        rows.append({"trial": trial, "seed": seed, "rmse": rmse, "nrmse": nrmse})
        print(f"trial={trial:03d}, seed={seed}, RMSE={rmse:.6f}, NRMSE={nrmse:.6f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["trial", "seed", "rmse", "nrmse"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"mean RMSE:  {float(np.mean(rmses)):.6f} +/- {float(np.std(rmses)):.6f}")
    print(f"mean NRMSE: {float(np.mean(nrmses)):.6f} +/- {float(np.std(nrmses)):.6f}")
    print(output.resolve())


if __name__ == "__main__":
    main()
