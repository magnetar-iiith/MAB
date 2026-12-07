#!/usr/bin/env python3
"""Parallel MDBE experiments on calibrated Holder hidden-tent environments.

Place this file beside ``Policy.py`` and ``Diadic.py`` from the supplied
Nguyen--Gaucher--Vernade implementation, or pass their directory through
``--mdbe-dir``.

The supplied implementation class is named ``MBDE``.  This script imports
that class for compatibility but labels the algorithm as MDBE in all outputs.

Environment
-----------
The horizon is divided into blocks.  In each block, a fresh hidden spatial
location is selected from a set of disjoint tent supports.  The tent height is
modulated by a compactly supported temporal profile that is flat at block
boundaries and has a transparent Holder cusp of order ``beta`` in the block
interior.  Since the profile and all of its derivatives vanish at the block
boundaries, the hidden tent may change between blocks without violating the
temporal smoothness of any fixed arm's gap.

The block length and tent height use the lower-bound calibration

    h ~ (T**beta / lambda_scale)**(3 / (3*beta + 1)),
    delta ~ h**(-1/3),

so the environment family targets the temporal regret exponent
(2*beta + 1)/(3*beta + 1), up to constants and integer rounding.

Outputs
-------
* ``mdbe_hidden_tent_final_regret.pdf``: final regret versus horizon.
* ``mdbe_hidden_tent_cumulative_regret.pdf``: cumulative regret versus time step.
* ``mdbe_hidden_tent_summary.csv``: mean/std by beta and horizon.
* ``mdbe_hidden_tent_runs.csv``: one row per independent run.
* ``mdbe_hidden_tent_trajectories.npz``: max-horizon trajectories.
* ``mdbe_hidden_tent_metadata.json``: full reproducibility metadata.

Both PDFs embed TrueType fonts (Matplotlib PDF font type 42), use an
Okabe--Ito color-blind-friendly palette, and redundantly distinguish curves
by line style and marker.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class ExperimentConfig:
    beta: float
    horizon: int
    run_index: int
    seed: int
    lambda_scale: float
    height_scale: float
    support_multiplier: float
    temporal_modulation: float
    min_blocks: int
    max_blocks: int
    force_center_change: bool
    baseline_mean: float
    c0: float
    trajectory_points: int
    mdbe_dir: str


@dataclass(frozen=True)
class EnvironmentCalibration:
    block_length: float
    num_blocks: int
    tent_height: float
    support_radius: float
    candidate_tents: int
    predicted_exponent: float


@dataclass
class RunResult:
    beta: float
    horizon: int
    run_index: int
    seed: int
    final_regret: float
    detected_shifts: int
    elapsed_seconds: float
    calibration: EnvironmentCalibration
    trajectory_steps: np.ndarray | None
    cumulative_regret: np.ndarray | None


def _is_even_integer(value: float, atol: float = 1e-12) -> bool:
    nearest = round(value)
    return abs(value - nearest) <= atol and nearest % 2 == 0


def signed_power(z: np.ndarray, beta: float) -> np.ndarray:
    """Power function compatible with the paper's integer convention.

    For non-even beta, sign(z)|z|^beta exposes the beta-order cusp at z=0.
    For even integer beta, z^beta is used so the function is beta-times
    differentiable.  The even-integer environment is therefore possibly
    smoother than its nominal class, but remains a valid H_T(beta, lambda)
    instance.
    """
    if _is_even_integer(beta):
        return z ** int(round(beta))
    return np.sign(z) * (np.abs(z) ** beta)


def flat_bump(s: np.ndarray) -> np.ndarray:
    """Standard C-infinity bump on (0,1), normalized to equal one at 1/2."""
    s = np.asarray(s, dtype=np.float64)
    out = np.zeros_like(s)
    mask = (s > 0.0) & (s < 1.0)
    sm = s[mask]
    out[mask] = np.exp(4.0 - 1.0 / (sm * (1.0 - sm)))
    return out


def temporal_profile(
    s: np.ndarray,
    beta: float,
    modulation: float,
    normalization: float,
) -> np.ndarray:
    """Nonnegative block profile, flat at boundaries, with beta-order cusp."""
    z = 2.0 * np.asarray(s, dtype=np.float64) - 1.0
    raw = flat_bump(s) * (1.0 + modulation * signed_power(z, beta))
    return raw / normalization


def profile_normalization(beta: float, modulation: float) -> float:
    """Deterministically approximate max profile value on a dense grid."""
    grid = np.linspace(0.0, 1.0, 50001, dtype=np.float64)
    z = 2.0 * grid - 1.0
    raw = flat_bump(grid) * (1.0 + modulation * signed_power(z, beta))
    maximum = float(np.max(raw))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("invalid temporal profile normalization")
    return maximum


def lower_bound_calibration(
    horizon: int,
    beta: float,
    lambda_scale: float,
    height_scale: float,
    support_multiplier: float,
    min_blocks: int,
    max_blocks: int,
) -> EnvironmentCalibration:
    """Calibrate block duration and tent height to the lower-bound family."""
    if horizon < 2:
        raise ValueError("horizon must be at least 2")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    if lambda_scale <= 0.0:
        raise ValueError("lambda_scale must be positive")
    if height_scale <= 0.0:
        raise ValueError("height_scale must be positive")
    if support_multiplier < 1.0:
        raise ValueError("support_multiplier must be at least one")

    exponent = 3.0 / (3.0 * beta + 1.0)
    raw_block_length = (float(horizon) ** beta / lambda_scale) ** exponent
    raw_blocks = max(1, int(math.ceil(horizon / raw_block_length)))
    num_blocks = max(min_blocks, raw_blocks)
    if max_blocks > 0:
        num_blocks = min(num_blocks, max_blocks)
    num_blocks = min(num_blocks, horizon)

    block_length = horizon / num_blocks
    tent_height = height_scale * block_length ** (-1.0 / 3.0)

    # Keep means safely in [0,1] and ensure several hidden locations at the
    # smallest horizons.  With the recommended settings, this cap is inactive.
    tent_height = min(tent_height, 0.20)
    support_radius = support_multiplier * tent_height
    if support_radius >= 0.5:
        raise ValueError(
            "tent supports are too wide; reduce --height-scale or "
            "--support-multiplier"
        )

    spacing = 2.0 * support_radius
    candidate_tents = int(math.floor((1.0 - 2.0 * support_radius) / spacing)) + 1
    if candidate_tents < 2:
        raise ValueError(
            "fewer than two disjoint tent locations are available; reduce "
            "--height-scale or --support-multiplier"
        )

    return EnvironmentCalibration(
        block_length=float(block_length),
        num_blocks=int(num_blocks),
        tent_height=float(tent_height),
        support_radius=float(support_radius),
        candidate_tents=int(candidate_tents),
        predicted_exponent=float((2.0 * beta + 1.0) / (3.0 * beta + 1.0)),
    )


def disjoint_centers(support_radius: float, count: int) -> np.ndarray:
    """Return a centered grid of locations with disjoint tent interiors."""
    spacing = 2.0 * support_radius
    span = (count - 1) * spacing
    start = 0.5 * (1.0 - span)
    centers = start + spacing * np.arange(count, dtype=np.float64)
    if centers[0] < support_radius - 1e-12:
        raise RuntimeError("leftmost tent support leaves [0,1]")
    if centers[-1] > 1.0 - support_radius + 1e-12:
        raise RuntimeError("rightmost tent support leaves [0,1]")
    return centers


class HiddenTentHolderEnvironment:
    r"""Bernoulli hidden-tent environment with exact regret evaluation.

    On block k, let c_k be the hidden location, q_t the temporal height, and

        g_k(x) = (1 - |x-c_k|/w)_+,
        mu_t(x) = baseline + q_t g_k(x).

    The optimal arm is c_k and

        Delta_t(x) = q_t (1 - g_k(x)).

    Because q_t <= delta and w = support_multiplier * delta, the spatial
    Lipschitz constant is at most 1/support_multiplier <= 1.
    """

    def __init__(
        self,
        horizon: int,
        beta: float,
        seed: int,
        lambda_scale: float,
        height_scale: float,
        support_multiplier: float,
        temporal_modulation: float,
        min_blocks: int,
        max_blocks: int,
        force_center_change: bool,
        baseline_mean: float,
    ) -> None:
        if not (0.0 <= temporal_modulation < 1.0):
            raise ValueError("temporal_modulation must lie in [0,1)")
        if not (0.0 < baseline_mean < 1.0):
            raise ValueError("baseline_mean must lie in (0,1)")

        self.horizon = int(horizon)
        self.beta = float(beta)
        self.baseline_mean = float(baseline_mean)
        self.calibration = lower_bound_calibration(
            horizon=horizon,
            beta=beta,
            lambda_scale=lambda_scale,
            height_scale=height_scale,
            support_multiplier=support_multiplier,
            min_blocks=min_blocks,
            max_blocks=max_blocks,
        )
        cal = self.calibration
        if baseline_mean + cal.tent_height > 1.0 + 1e-12:
            raise ValueError(
                "reward means exceed one; reduce --baseline-mean or "
                "--height-scale"
            )

        centers = disjoint_centers(cal.support_radius, cal.candidate_tents)
        env_rng = np.random.default_rng(seed ^ 0xD1B54A32D192ED03)
        hidden_indices = np.empty(cal.num_blocks, dtype=np.int64)
        hidden_indices[0] = int(env_rng.integers(cal.candidate_tents))
        for block in range(1, cal.num_blocks):
            if force_center_change and cal.candidate_tents > 1:
                draw = int(env_rng.integers(cal.candidate_tents - 1))
                previous = int(hidden_indices[block - 1])
                hidden_indices[block] = draw if draw < previous else draw + 1
            else:
                hidden_indices[block] = int(env_rng.integers(cal.candidate_tents))

        # Midpoint sampling avoids evaluating exactly at a block boundary;
        # the continuous witness itself is defined to be zero there.
        u = (np.arange(horizon, dtype=np.float64) + 0.5) / horizon
        scaled = u * cal.num_blocks
        block_ids = np.minimum(scaled.astype(np.int64), cal.num_blocks - 1)
        local_time = scaled - block_ids

        normalization = profile_normalization(beta, temporal_modulation)
        profile = temporal_profile(
            local_time,
            beta=beta,
            modulation=temporal_modulation,
            normalization=normalization,
        )

        self.block_ids = block_ids
        self.hidden_indices = hidden_indices
        self.centers = centers
        self.optimal_arms = centers[hidden_indices[block_ids]]
        self.heights = cal.tent_height * profile
        self.support_radius = cal.support_radius

        if np.min(self.heights) < -1e-12:
            raise RuntimeError("temporal envelope became negative")
        if np.max(self.heights) > cal.tent_height * (1.0 + 2e-4):
            raise RuntimeError("temporal envelope exceeded calibrated height")

    def tent_value(self, t: int, x: float) -> float:
        x_clipped = min(1.0, max(0.0, float(x)))
        distance = abs(x_clipped - float(self.optimal_arms[t]))
        return max(0.0, 1.0 - distance / self.support_radius)

    def mean(self, t: int, x: float) -> float:
        return self.baseline_mean + float(self.heights[t]) * self.tent_value(t, x)

    def instantaneous_regret(self, t: int, x: float) -> float:
        return float(self.heights[t]) * (1.0 - self.tent_value(t, x))

    def sample_reward(self, t: int, x: float, rng: np.random.Generator) -> int:
        return int(rng.random() < self.mean(t, x))


def _load_mdbe_class(mdbe_dir: str):
    module_dir = str(Path(mdbe_dir).resolve())
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    try:
        policy = importlib.import_module("Policy")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Could not import Policy.py. Put this script beside Policy.py and "
            "Diadic.py, or pass their directory with --mdbe-dir."
        ) from exc
    if not hasattr(policy, "MBDE"):
        raise RuntimeError("Policy.py does not define the expected MBDE class")
    return policy.MBDE


def _record_indices(horizon: int, points: int) -> np.ndarray:
    if points <= 0:
        return np.empty(0, dtype=np.int64)
    points = min(points, horizon)
    return np.unique(
        np.rint(np.linspace(0, horizon - 1, num=points)).astype(np.int64)
    )


def run_one(config: ExperimentConfig) -> RunResult:
    """Execute one independent run; kept at module scope for Windows spawn."""
    start = time.perf_counter()

    # The supplied MDBE code uses both Python's random module and NumPy's
    # legacy global RNG.  Seed both, and use a separate Generator for rewards.
    random.seed(config.seed)
    np.random.seed(config.seed % (2**32 - 1))
    reward_rng = np.random.default_rng(config.seed ^ 0x9E3779B97F4A7C15)

    mdbe_class = _load_mdbe_class(config.mdbe_dir)
    environment = HiddenTentHolderEnvironment(
        horizon=config.horizon,
        beta=config.beta,
        seed=config.seed,
        lambda_scale=config.lambda_scale,
        height_scale=config.height_scale,
        support_multiplier=config.support_multiplier,
        temporal_modulation=config.temporal_modulation,
        min_blocks=config.min_blocks,
        max_blocks=config.max_blocks,
        force_center_change=config.force_center_change,
        baseline_mean=config.baseline_mean,
    )
    agent = mdbe_class(config.horizon, c0=config.c0)

    indices = _record_indices(config.horizon, config.trajectory_points)
    trajectory = np.empty(indices.size, dtype=np.float64) if indices.size else None
    record_ptr = 0
    cumulative = 0.0

    for t in range(config.horizon):
        action = float(agent.choose_action())
        reward = environment.sample_reward(t, action, reward_rng)
        cumulative += environment.instantaneous_regret(t, action)
        agent.update(action, reward)

        if indices.size and record_ptr < indices.size and t == indices[record_ptr]:
            trajectory[record_ptr] = cumulative
            record_ptr += 1

    time_steps = (
        indices.astype(np.float64) + 1.0
        if indices.size
        else None
    )
    return RunResult(
        beta=config.beta,
        horizon=config.horizon,
        run_index=config.run_index,
        seed=config.seed,
        final_regret=float(cumulative),
        detected_shifts=int(getattr(agent, "shift_detedted", -1)),
        elapsed_seconds=float(time.perf_counter() - start),
        calibration=environment.calibration,
        trajectory_steps=time_steps,
        cumulative_regret=trajectory,
    )


def _parse_number_list(raw: str, cast):
    values = [cast(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("the list must contain at least one value")
    return values


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def write_run_csv(path: Path, results: Sequence[RunResult]) -> None:
    fieldnames = [
        "beta",
        "horizon",
        "run",
        "seed",
        "final_regret",
        "detected_shifts",
        "elapsed_seconds",
        "predicted_exponent",
        "num_blocks",
        "block_length",
        "tent_height",
        "support_radius",
        "candidate_tents",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in sorted(results, key=lambda r: (r.beta, r.horizon, r.run_index)):
            cal = result.calibration
            writer.writerow(
                {
                    "beta": f"{result.beta:.12g}",
                    "horizon": result.horizon,
                    "run": result.run_index,
                    "seed": result.seed,
                    "final_regret": f"{result.final_regret:.12g}",
                    "detected_shifts": result.detected_shifts,
                    "elapsed_seconds": f"{result.elapsed_seconds:.9g}",
                    "predicted_exponent": f"{cal.predicted_exponent:.12g}",
                    "num_blocks": cal.num_blocks,
                    "block_length": f"{cal.block_length:.12g}",
                    "tent_height": f"{cal.tent_height:.12g}",
                    "support_radius": f"{cal.support_radius:.12g}",
                    "candidate_tents": cal.candidate_tents,
                }
            )


def aggregate_results(results: Sequence[RunResult]):
    grouped: dict[tuple[float, int], list[RunResult]] = {}
    for result in results:
        grouped.setdefault((result.beta, result.horizon), []).append(result)

    rows = []
    for (beta, horizon), group in sorted(grouped.items()):
        mean_regret, std_regret = _mean_std([r.final_regret for r in group])
        mean_shifts, std_shifts = _mean_std([r.detected_shifts for r in group])
        cal = group[0].calibration
        rows.append(
            {
                "beta": beta,
                "horizon": horizon,
                "runs": len(group),
                "mean_regret": mean_regret,
                "std_regret": std_regret,
                "mean_detected_shifts": mean_shifts,
                "std_detected_shifts": std_shifts,
                "predicted_exponent": cal.predicted_exponent,
                "num_blocks": cal.num_blocks,
                "block_length": cal.block_length,
                "tent_height": cal.tent_height,
                "support_radius": cal.support_radius,
                "candidate_tents": cal.candidate_tents,
            }
        )
    return grouped, rows


def write_summary_csv(path: Path, rows: Sequence[dict]) -> None:
    fieldnames = [
        "beta",
        "horizon",
        "runs",
        "mean_regret",
        "std_regret",
        "mean_detected_shifts",
        "std_detected_shifts",
        "predicted_exponent",
        "num_blocks",
        "block_length",
        "tent_height",
        "support_radius",
        "candidate_tents",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = dict(row)
            for key in (
                "beta",
                "mean_regret",
                "std_regret",
                "mean_detected_shifts",
                "std_detected_shifts",
                "predicted_exponent",
                "block_length",
                "tent_height",
                "support_radius",
            ):
                formatted[key] = f"{row[key]:.12g}"
            writer.writerow(formatted)


def save_trajectories(
    path: Path,
    grouped: dict[tuple[float, int], list[RunResult]],
    max_horizon: int,
) -> None:
    payload: dict[str, np.ndarray] = {}
    for (beta, horizon), group in sorted(grouped.items()):
        if horizon != max_horizon:
            continue
        valid = [r for r in group if r.cumulative_regret is not None]
        if not valid:
            continue
        key = str(beta).replace(".", "p")
        payload[f"beta_{key}_step"] = valid[0].trajectory_steps
        payload[f"beta_{key}_runs"] = np.stack(
            [r.cumulative_regret for r in valid], axis=0
        )
        payload[f"beta_{key}_block_boundaries"] = np.linspace(
            0.0,
            float(max_horizon),
            valid[0].calibration.num_blocks + 1,
            dtype=np.float64,
        )
    np.savez_compressed(path, **payload)


def empirical_log_slope(horizons: np.ndarray, regrets: np.ndarray) -> float:
    if horizons.size < 2 or np.any(regrets <= 0):
        return float("nan")
    return float(np.polyfit(np.log(horizons), np.log(regrets), deg=1)[0])


def _configure_matplotlib(
    *,
    font_family: str,
    font_size: float,
    line_width: float,
) -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            # Use a bundled serif TrueType family and embed it in the PDF.
            # text.usetex=False prevents accidental Type-3 math glyphs.
            "font.family": "serif",
            "font.serif": [font_family],
            "mathtext.fontset": "stix" if font_family == "STIXGeneral" else "dejavuserif",
            "text.usetex": False,
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size,
            "xtick.labelsize": max(5.0, font_size - 1.0),
            "ytick.labelsize": max(5.0, font_size - 1.0),
            "legend.fontsize": max(5.0, font_size - 1.0),
            "axes.linewidth": 0.7,
            "lines.linewidth": line_width,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def _plot_styles() -> tuple[list[str], list[object], list[str]]:
    """Color-blind-safe colors with redundant line and marker encodings."""
    colors = [
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#009E73",  # bluish green
        "#CC79A7",  # reddish purple
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#000000",  # black
    ]
    linestyles: list[object] = [
        "-",
        "--",
        "-.",
        ":",
        (0, (5, 1)),
        (0, (3, 1, 1, 1)),
    ]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    return colors, linestyles, markers


def make_final_regret_plot(
    output_path: Path,
    grouped: dict[tuple[float, int], list[RunResult]],
    betas: Sequence[float],
    horizons: Sequence[int],
    *,
    font_family: str,
    font_size: float,
    marker_size: float,
    line_width: float,
    figure_width: float,
    figure_height: float,
    band_alpha: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_matplotlib(
        font_family=font_family,
        font_size=font_size,
        line_width=line_width,
    )
    colors, linestyles, markers = _plot_styles()

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    sorted_horizons = sorted(horizons)
    horizon_array = np.asarray(sorted_horizons, dtype=np.float64)

    for idx, beta in enumerate(betas):
        color = colors[idx % len(colors)]
        linestyle = linestyles[idx % len(linestyles)]
        marker = markers[idx % len(markers)]

        means = []
        stds = []
        for horizon in sorted_horizons:
            group = grouped[(float(beta), int(horizon))]
            mean, std = _mean_std([r.final_regret for r in group])
            means.append(mean)
            stds.append(std)
        means_arr = np.asarray(means)
        stds_arr = np.asarray(stds)
        slope = empirical_log_slope(horizon_array, means_arr)
        label = rf"$\beta={beta:g}$"
        if np.isfinite(slope):
            label += rf" ($\hat{{p}}={slope:.2f}$)"

        ax.plot(
            horizon_array,
            means_arr,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=marker_size,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=label,
        )
        lower = np.maximum(means_arr - stds_arr, np.finfo(float).tiny)
        upper = means_arr + stds_arr
        ax.fill_between(
            horizon_array,
            lower,
            upper,
            color=color,
            alpha=band_alpha,
            linewidth=0,
        )

    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Label every simulated horizon rather than leaving only one decade label.
    ax.xaxis.set_major_locator(FixedLocator(horizon_array))
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _pos: (
                f"{int(round(value / 1))}"
                if value >= 1000
                else f"{int(round(value))}"
            )
        )
    )
    ax.xaxis.set_minor_locator(NullLocator())

    # Use explicit readable log ticks instead of showing only one decade label.
    ymin, ymax = ax.get_ylim()
    lower_exp = int(np.floor(np.log10(ymin))) - 1
    upper_exp = int(np.ceil(np.log10(ymax))) + 1
    y_ticks = sorted(
        value
        for exponent in range(lower_exp, upper_exp + 1)
        for coefficient in (1.0, 2.0, 3.0, 5.0)
        for value in (coefficient * (10.0 ** exponent),)
        if ymin <= value <= ymax
    )
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _pos: (
                f"{int(round(value))}" if value >= 1 else f"{value:g}"
            )
        )
    )
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    from matplotlib.ticker import NullFormatter
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlabel(r"Time steps $T$")
    ax.set_ylabel("Final dynamic regret")
    ax.grid(True, which="major", linewidth=0.45, alpha=0.35)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.18)
    ax.legend(frameon=False, handlelength=2.6)

    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.20, top=0.985)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def make_cumulative_regret_plot(
    output_path: Path,
    grouped: dict[tuple[float, int], list[RunResult]],
    betas: Sequence[float],
    max_horizon: int,
    *,
    font_family: str,
    font_size: float,
    marker_size: float,
    line_width: float,
    figure_width: float,
    figure_height: float,
    band_alpha: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_matplotlib(
        font_family=font_family,
        font_size=font_size,
        line_width=line_width,
    )
    colors, linestyles, markers = _plot_styles()

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))

    for idx, beta in enumerate(betas):
        color = colors[idx % len(colors)]
        linestyle = linestyles[idx % len(linestyles)]
        marker = markers[idx % len(markers)]

        trajectory_group = [
            r
            for r in grouped[(float(beta), int(max_horizon))]
            if r.cumulative_regret is not None
        ]
        if not trajectory_group:
            continue

        time_steps = trajectory_group[0].trajectory_steps
        if time_steps is None:
            continue
        stack = np.stack([r.cumulative_regret for r in trajectory_group], axis=0)
        ddof = 1 if stack.shape[0] > 1 else 0
        traj_mean = np.mean(stack, axis=0)
        traj_std = np.std(stack, axis=0, ddof=ddof)

        # Include the exact origin so every curve begins at (0, 0).
        step_grid = np.concatenate(([0.0], time_steps))
        mean_curve = np.concatenate(([0.0], traj_mean))
        std_curve = np.concatenate(([0.0], traj_std))
        marker_every = max(1, len(step_grid) // 10)

        ax.plot(
            step_grid,
            mean_curve,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=marker_every,
            markersize=marker_size,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=rf"$\beta={beta:g}$",
        )
        ax.fill_between(
            step_grid,
            np.maximum(0.0, mean_curve - std_curve),
            mean_curve + std_curve,
            color=color,
            alpha=band_alpha,
            linewidth=0,
        )

    ax.set_xlabel(r"Time steps $T$")
    ax.set_ylabel("Cumulative dynamic regret")
    ax.set_xlim(0.0, float(max_horizon))
    ax.grid(True, which="major", linewidth=0.45, alpha=0.35)
    ax.legend(frameon=False, handlelength=2.6)

    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.20, top=0.985)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def make_plots(
    final_regret_path: Path,
    cumulative_regret_path: Path,
    grouped: dict[tuple[float, int], list[RunResult]],
    betas: Sequence[float],
    horizons: Sequence[int],
    *,
    font_family: str,
    font_size: float,
    marker_size: float,
    line_width: float,
    figure_width: float,
    figure_height: float,
    band_alpha: float,
) -> None:
    """Write the scaling and cumulative-regret plots to separate PDFs."""
    common = {
        "font_family": font_family,
        "font_size": font_size,
        "marker_size": marker_size,
        "line_width": line_width,
        "figure_width": figure_width,
        "figure_height": figure_height,
        "band_alpha": band_alpha,
    }
    make_final_regret_plot(
        final_regret_path,
        grouped,
        betas,
        horizons,
        **common,
    )
    make_cumulative_regret_plot(
        cumulative_regret_path,
        grouped,
        betas,
        max_horizon=int(max(horizons)),
        **common,
    )


def build_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run parallel MDBE simulations on Holder hidden tents."
    )
    parser.add_argument(
        "--betas",
        default="0.5,1.0,1.5,2.5",
        help="comma-separated positive exponents (default: %(default)s)",
    )
    parser.add_argument(
        "--horizons",
        default="2000,4000,8000,16000,32000,64000",
        help="comma-separated horizons (default: %(default)s)",
    )
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="number of parallel worker processes",
    )
    parser.add_argument("--base-seed", type=int, default=20270729)

    # Hidden-tent environment controls.
    parser.add_argument(
        "--lambda-scale",
        type=float,
        default=1.0,
        help="calibration scale in h ~ (T^beta/lambda)^(3/(3beta+1))",
    )
    parser.add_argument(
        "--height-scale",
        type=float,
        default=0.25,
        help="multiplier in delta = height_scale * h^(-1/3)",
    )
    parser.add_argument(
        "--support-multiplier",
        type=float,
        default=2.0,
        help="tent support radius divided by tent height (must be >=1)",
    )
    parser.add_argument(
        "--temporal-modulation",
        type=float,
        default=0.35,
        help="strength of the beta-order cusp inside each block",
    )
    parser.add_argument("--min-blocks", type=int, default=2)
    parser.add_argument(
        "--max-blocks",
        type=int,
        default=0,
        help="optional block-count cap; zero means no cap",
    )
    parser.add_argument(
        "--force-center-change",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="force consecutive blocks to use different hidden locations",
    )
    parser.add_argument("--baseline-mean", type=float, default=0.5)

    parser.add_argument("--c0", type=float, default=0.1)
    parser.add_argument(
        "--trajectory-points",
        type=int,
        default=250,
        help="recorded time-step points per max-horizon trajectory",
    )
    parser.add_argument(
        "--mdbe-dir",
        type=Path,
        default=script_dir,
        help="directory containing Policy.py and Diadic.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "results_hidden_tent",
    )

    # All plot dimensions are exposed for paper tuning.
    parser.add_argument(
        "--font-family",
        default="STIXGeneral",
        help=(
            "embedded TrueType font family for plots; STIXGeneral is bundled "
            "with Matplotlib and visually matches the paper's serif typography"
        ),
    )
    parser.add_argument("--font-size", type=float, default=8.5)
    parser.add_argument("--marker-size", type=float, default=4.2)
    parser.add_argument("--line-width", type=float, default=1.35)
    parser.add_argument("--figure-width", type=float, default=3.35)
    parser.add_argument("--figure-height", type=float, default=2.05)
    parser.add_argument("--band-alpha", type=float, default=0.16)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    betas = _parse_number_list(args.betas, float)
    horizons = _parse_number_list(args.horizons, int)

    if any(beta <= 0 for beta in betas):
        raise SystemExit("all beta values must be positive")
    if any(horizon < 2 for horizon in horizons):
        raise SystemExit("all horizons must be at least 2")
    if args.runs < 1:
        raise SystemExit("--runs must be positive")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    if args.trajectory_points < 2:
        raise SystemExit("--trajectory-points must be at least 2")
    if args.min_blocks < 1:
        raise SystemExit("--min-blocks must be positive")
    if args.max_blocks < 0:
        raise SystemExit("--max-blocks cannot be negative")
    if 0 < args.max_blocks < args.min_blocks:
        raise SystemExit("--max-blocks must be zero or at least --min-blocks")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mdbe_dir = str(args.mdbe_dir.resolve())
    max_horizon = max(horizons)

    # Validate every deterministic calibration before launching workers.
    for beta in betas:
        for horizon in horizons:
            lower_bound_calibration(
                horizon=horizon,
                beta=beta,
                lambda_scale=args.lambda_scale,
                height_scale=args.height_scale,
                support_multiplier=args.support_multiplier,
                min_blocks=args.min_blocks,
                max_blocks=args.max_blocks,
            )

    # Deterministic, non-overlapping seeds independent of execution order.
    seed_sequence = np.random.SeedSequence(args.base_seed)
    task_count = len(betas) * len(horizons) * args.runs
    child_sequences = seed_sequence.spawn(task_count)
    child_seeds = [
        int(seq.generate_state(1, dtype=np.uint64)[0]) for seq in child_sequences
    ]

    configs: list[ExperimentConfig] = []
    seed_ptr = 0
    for beta in betas:
        for horizon in horizons:
            for run_index in range(args.runs):
                configs.append(
                    ExperimentConfig(
                        beta=float(beta),
                        horizon=int(horizon),
                        run_index=run_index,
                        seed=child_seeds[seed_ptr],
                        lambda_scale=float(args.lambda_scale),
                        height_scale=float(args.height_scale),
                        support_multiplier=float(args.support_multiplier),
                        temporal_modulation=float(args.temporal_modulation),
                        min_blocks=int(args.min_blocks),
                        max_blocks=int(args.max_blocks),
                        force_center_change=bool(args.force_center_change),
                        baseline_mean=float(args.baseline_mean),
                        c0=float(args.c0),
                        trajectory_points=(
                            int(args.trajectory_points)
                            if horizon == max_horizon
                            else 0
                        ),
                        mdbe_dir=mdbe_dir,
                    )
                )
                seed_ptr += 1

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        def tqdm(iterable: Iterable, *, total: int, desc: str):
            completed = 0
            for item in iterable:
                completed += 1
                print(f"\r{desc}: {completed}/{total}", end="", flush=True)
                yield item
            print()

    print(
        f"Running {task_count} independent simulations with "
        f"{min(args.workers, task_count)} worker process(es)..."
    )
    started = time.perf_counter()
    results: list[RunResult] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, task_count)) as executor:
        futures = [executor.submit(run_one, config) for config in configs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="MDBE runs"):
            results.append(future.result())

    grouped, summary_rows = aggregate_results(results)
    write_run_csv(args.output_dir / "mdbe_hidden_tent_runs.csv", results)
    write_summary_csv(args.output_dir / "mdbe_hidden_tent_summary.csv", summary_rows)
    save_trajectories(
        args.output_dir / "mdbe_hidden_tent_trajectories.npz",
        grouped,
        max_horizon=max_horizon,
    )
    make_plots(
        args.output_dir / "mdbe_hidden_tent_final_regret.pdf",
        args.output_dir / "mdbe_hidden_tent_cumulative_regret.pdf",
        grouped,
        betas=betas,
        horizons=horizons,
        font_family=args.font_family,
        font_size=args.font_size,
        marker_size=args.marker_size,
        line_width=args.line_width,
        figure_width=args.figure_width,
        figure_height=args.figure_height,
        band_alpha=args.band_alpha,
    )

    metadata = {
        "algorithm_label": "MDBE",
        "implementation_class": "MBDE",
        "betas": betas,
        "horizons": horizons,
        "runs": args.runs,
        "workers": min(args.workers, task_count),
        "base_seed": args.base_seed,
        "environment": {
            "name": "calibrated_holder_hidden_tent",
            "lambda_scale": args.lambda_scale,
            "height_scale": args.height_scale,
            "support_multiplier": args.support_multiplier,
            "temporal_modulation": args.temporal_modulation,
            "min_blocks": args.min_blocks,
            "max_blocks": args.max_blocks,
            "force_center_change": args.force_center_change,
            "baseline_mean": args.baseline_mean,
            "block_calibration": "h ~ (T^beta/lambda_scale)^(3/(3beta+1))",
            "height_calibration": "delta = height_scale * h^(-1/3)",
        },
        "mdbe": {"c0": args.c0, "source_directory": mdbe_dir},
        "plot": {
            "font_family": args.font_family,
            "font_size": args.font_size,
            "marker_size": args.marker_size,
            "line_width": args.line_width,
            "figure_width": args.figure_width,
            "figure_height": args.figure_height,
            "band_alpha": args.band_alpha,
            "pdf_fonttype": 42,
            "trajectory_x_axis": "raw time step t at common max horizon",
        },
        "wall_clock_seconds": time.perf_counter() - started,
        "python": sys.version,
        "numpy": np.__version__,
    }
    with (args.output_dir / "mdbe_hidden_tent_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Finished in {metadata['wall_clock_seconds']:.2f} seconds.")
    print(f"Outputs written to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
