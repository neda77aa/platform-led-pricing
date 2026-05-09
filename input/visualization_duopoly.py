"""Visualization utilities for the linear duopoly experiments.

This module is **separate** from the legacy `visualization.py` that was
designed for the logit/reference model. It works with the output
structure produced by `input/ConvResults_duopoly.py`:

    ../Results/duopoly_experiments/
        <experiment_name>/
            <param>_<value>_obj_<objective_mode>/
                config.csv
                cycle_statistics.csv
                session_summaries.csv

The main focus here is to generate and SAVE line plots for

    - average price vs swept parameter
    - average profit vs swept parameter
    - price gain vs swept parameter
    - profit gain vs swept parameter

for the two core regimes:

    - seller-led   (objective_mode="self_self")
    - platform-led (objective_mode="platform_platform")

These functions are meant to be called from a notebook or a small helper
script, *after* running one of the sweeps in `main.py` and saving
experiments via `ConvResults_duopoly`.
"""

from __future__ import annotations

import os
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from input.init import LinearDuopolyModel, LinearOligopolyModel
from input.qlearning import run_joint_platform_agent, run_joint_platform_agent_general


def _parse_run_dir_name(run_dir_name: str) -> Tuple[str, float, str]:
    """Parse `<param>_<value>_obj_<mode>` into (param, value, mode).

    Assumes the directory name format created by DuopolyExperimentSaver:

        f"{param_name}_{value}_obj_{objective_mode}"
    """

    # Example: "m_5.0_obj_self_self" -> ("m", 5.0, "self_self")
    # Also supports param names with underscores, e.g.
    #   "delta_m_1.0_obj_self_self" -> ("delta_m", 1.0, "self_self").
    parts = run_dir_name.split("_obj_")
    if len(parts) != 2:
        raise ValueError(f"Unexpected run dir name format: {run_dir_name}")

    left, mode = parts[0], parts[1]
    # Split left at the LAST underscore: everything before is param_name,
    # last token is value.
    if "_" not in left:
        raise ValueError(f"Unexpected left part in run dir name: {left}")

    param_name, value_str = left.rsplit("_", 1)
    value = float(value_str)
    return param_name, value, mode


def _load_run_data(run_dir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load config.csv and cycle_statistics.csv for a single run_dir.

    Returns two dicts: (config, stats).
    """

    config_path = os.path.join(run_dir, "config.csv")
    stats_path = os.path.join(run_dir, "cycle_statistics.csv")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing config.csv in {run_dir}")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Missing cycle_statistics.csv in {run_dir}")

    config_df = pd.read_csv(config_path)
    stats_df = pd.read_csv(stats_path)

    # Assume single-row CSVs as written by ConvResults_duopoly
    config = config_df.iloc[0].to_dict()
    stats = stats_df.iloc[0].to_dict()
    return config, stats


def _compute_metric(
    config: Dict[str, Any],
    stats: Dict[str, Any],
    metric: str,
) -> float:
    """Compute a scalar metric from config + stats for duopoly plots.

    Supported metrics (aggregated over players):

        - "mean_price"   : average of mean_price_p1, mean_price_p2
        - "mean_profit"  : average of mean_profit_p1, mean_profit_p2
        - "platform_profit" : mean_platform_profit (platform revenue)
        - "price_gain"   : normalized distance of mean prices between
                            Nash and Coop: for each i,
                                (mean_price_pi - p_competitive)
                                / (p_collusive - p_competitive)
                          then average over i.
        - "profit_gain"  : normalized distance between Nash and Coop
                            profits: for each i,
                                (mean_profit_pi - NashProfit_i)
                                / (CoopProfit_i - NashProfit_i)
                          then average over i.
    """

    # Collect per-player means
    mean_prices: List[float] = []
    mean_profits: List[float] = []

    i = 1
    while f"mean_price_p{i}" in stats:
        mean_prices.append(float(stats[f"mean_price_p{i}"]))
        mean_profits.append(float(stats.get(f"mean_profit_p{i}", np.nan)))
        i += 1

    mean_prices_arr = np.array(mean_prices) if mean_prices else np.array([np.nan])
    mean_profits_arr = np.array(mean_profits) if mean_profits else np.array([np.nan])

    if metric == "mean_price":
        return float(np.nanmean(mean_prices_arr))

    if metric == "mean_profit":
        return float(np.nanmean(mean_profits_arr))

    if metric == "platform_profit":
        # Directly use mean_platform_profit from cycle_statistics.csv, if present
        try:
            return float(stats.get("mean_platform_profit", np.nan))
        except (TypeError, ValueError):
            return float("nan")

    if metric == "price_gain":
        # Prefer precomputed avg_price_gain from cycle_statistics.csv if present
        if "avg_price_gain" in stats:
            try:
                return float(stats["avg_price_gain"])
            except (TypeError, ValueError):
                pass

        # Fallback: compute from p_competitive/p_collusive if needed
        p_comp = float(config.get("p_competitive", np.nan))
        p_coll = float(config.get("p_collusive", np.nan))
        denom = p_coll - p_comp
        if abs(denom) < 1e-12:
            return float("nan")
        gains = (mean_prices_arr - p_comp) / denom
        return float(np.nanmean(gains))

    if metric == "profit_gain":
        # Prefer precomputed avg_profit_gain from cycle_statistics.csv if present
        if "avg_profit_gain" in stats:
            try:
                return float(stats["avg_profit_gain"])
            except (TypeError, ValueError):
                pass

        # Fallback: compute from Nash/Coop profits if needed
        nash_profits: List[float] = []
        coop_profits: List[float] = []
        j = 1
        while f"NashProfit_{j}" in config and f"CoopProfit_{j}" in config:
            nash_profits.append(float(config[f"NashProfit_{j}"]))
            coop_profits.append(float(config[f"CoopProfit_{j}"]))
            j += 1

        nash_arr = np.array(nash_profits) if nash_profits else np.array([np.nan])
        coop_arr = np.array(coop_profits) if coop_profits else np.array([np.nan])

        denom = coop_arr - nash_arr
        valid = np.abs(denom) > 1e-12
        gains = np.full_like(mean_profits_arr, np.nan, dtype=float)
        gains[valid] = (mean_profits_arr[valid] - nash_arr[valid]) / denom[valid]
        return float(np.nanmean(gains))

    raise ValueError(f"Unknown metric '{metric}'. Supported: mean_price, mean_profit, price_gain, profit_gain.")


def _compute_thresholds_from_config(
    config: Dict[str, Any],
    param_name: str,
    delta_collusion: float = 0.0,
) -> List[float]:
    """Compute the analytical threshold values for the swept parameter.

    Uses the dynamic (repeated-game) threshold derived in the appendix:
    platform-led pricing is anti-competitive iff

        (1 - δ) (1 - λ) m θ(N-1)  >  c w [ 2w + (2 - δ) θ(N-1) ],

    where δ ∈ [0, 1) is the collusiveness parameter of the repeated
    seller-led game. δ = 0 reduces to the static (Bertrand) benchmark;
    δ > 0 captures partial tacit coordination among the seller-led
    Q-learning agents (which inflates seller-led prices above the
    static Nash level).

    For a given sweep, we hold all other parameters fixed and solve the
    threshold equality for the swept parameter:

        - sweep m     -> m^*  = c w [2w + (2-δ) K] / [(1-δ)(1-λ) K]
        - sweep c     -> c^*  = (1-δ)(1-λ) m K   / [w (2w + (2-δ) K)]
        - sweep w     -> positive root of 2c w² + c(2-δ) K w - (1-δ)(1-λ) m K = 0
        - sweep theta -> θ^*  = 2 c w² / [(N-1) {m(1-λ)(1-δ) - c w (2-δ)}]

    where K = θ (N-1).

    For lambda sweeps with asymmetric firms, returns [λ_1, λ_2] from
    the static asymmetric formulas (δ does not enter that case in the
    closed form).

    Parameters
    ----------
    config : dict
        Run config; must contain m, w, theta, c, and lambda. n
        (number of firms) defaults to 2 if absent.
    param_name : str
        Parameter being swept ("m", "c", "w", "theta", or "lambda"/"lambda_").
    delta_collusion : float, optional (default 0.0)
        Repeated-game collusiveness parameter δ ∈ [0, 1). 0.0 reproduces
        the static Bertrand threshold (used in the original paper
        figures). A value such as 0.5 produces the dynamic threshold
        consistent with residual tacit coordination among the seller-led
        Q-learning agents.
    """

    try:
        m = float(config["m"])
        w = float(config["w"])
        theta = float(config["theta"])
        c = float(config["c"])
        lam = float(config["lambda"])
    except KeyError:
        return None

    delta = float(delta_collusion)
    if not (0.0 <= delta < 1.0):
        raise ValueError(
            f"delta_collusion must lie in [0, 1); got {delta}"
        )

    one_minus_lam = 1.0 - lam
    one_minus_delta = 1.0 - delta
    if one_minus_lam <= 0 and param_name != "lambda_":
        return []

    # Number of sellers; default to 2 if not present for backward compatibility
    try:
        N = int(config.get("n", 2))
    except (TypeError, ValueError):
        N = 2

    N_minus_1 = N - 1
    if N_minus_1 <= 0:
        # Threshold formula is not meaningful for N <= 1
        return []

    K = theta * N_minus_1

    if param_name in ("lambda", "lambda_"):
        asym = bool(config.get("asymmetry_case", False))
        if asym and ("m_1" in config) and ("m_2" in config) and N == 2:
            mH = float(config["m_1"])
            mL = float(config["m_2"])

            num = 2 * c * w * (2*w**3 + 9*w**2 * theta + 13*w*theta**2 + 6*theta**3)

            den1 = theta * (3 * mH * theta * (w + theta) + mL * (2*w**2 + 4*w*theta + 3*theta**2))
            den2 = theta * (3 * mL * theta * (w + theta) + mH * (2*w**2 + 4*w*theta + 3*theta**2))

            lam1 = 1.0 - (num / den1)
            lam2 = 1.0 - (num / den2)

            return [lam1, lam2]
        else:
            return []

    if param_name == "m":
        # m* = c w [2w + (2-δ) K] / [(1-δ)(1-λ) K]
        denom = one_minus_delta * one_minus_lam * K
        if abs(denom) < 1e-12:
            return []
        return [c * w * (2.0 * w + (2.0 - delta) * K) / denom]

    if param_name == "c":
        # c* = (1-δ)(1-λ) m K / [w (2w + (2-δ) K)]
        denom = w * (2.0 * w + (2.0 - delta) * K)
        if abs(denom) < 1e-12:
            return []
        return [one_minus_delta * one_minus_lam * m * K / denom]

    if param_name == "w":
        # 2c w² + c(2-δ) K w - (1-δ)(1-λ) m K = 0
        a_q = 2.0 * c
        b_q = c * (2.0 - delta) * K
        c_q = -one_minus_delta * one_minus_lam * m * K
        disc = b_q * b_q - 4.0 * a_q * c_q
        if disc < 0:
            return []
        sqrt_disc = np.sqrt(disc)
        w1 = (-b_q + sqrt_disc) / (2.0 * a_q)
        w2 = (-b_q - sqrt_disc) / (2.0 * a_q)
        candidates = [w_val for w_val in (w1, w2) if w_val > 0]
        return [candidates[0]] if candidates else []

    if param_name == "theta":
        # θ* = 2 c w² / [(N-1) (m(1-λ)(1-δ) - c w (2-δ))]
        denom = m * one_minus_lam * one_minus_delta - c * w * (2.0 - delta)
        if abs(denom) < 1e-12:
            return []
        denom_full = denom * N_minus_1
        if abs(denom_full) < 1e-12:
            return []
        return [2.0 * c * w * w / denom_full]

    # No analytical threshold implemented for other parameters
    return []


def plot_metric_vs_param(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    metric: str,
    save: bool = True,
    show: bool = False,
) -> plt.Figure:
    """Plot a metric vs swept parameter for seller-led and platform-led regimes.

    Parameters
    ----------
    experiments_root : str
        Root directory, typically '../Results/duopoly_experiments'.
    experiment_name : str
        Name of the experiment folder under experiments_root
        (e.g. 'sweep_m_baseline1').
    param_name : str
        Name of the swept parameter ('m', 'w', 'c', 'theta').
    metric : str
        One of 'mean_price', 'mean_profit', 'price_gain', 'profit_gain'.
    save : bool
        If True, save the figure as PNG in a 'plots' subdirectory.
    show : bool
        If True, call plt.show() at the end.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    # Collect all run directories for this experiment
    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]

    if not run_dirs:
        raise ValueError(f"No run directories found under {exp_dir}")

    # Data containers: per objective_mode, list of (value, metric_value)
    data_by_mode: Dict[str, List[Tuple[float, float]]] = {}

    # Use the first successfully loaded config as a baseline for threshold
    sample_config: Dict[str, Any] | None = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            # Skip directories that don't match the expected pattern
            continue

        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        if sample_config is None:
            sample_config = config

        if metric == "mean_profit":
            # Special handling: show average profit for self_self and
            # platform_platform, but separate firm 1/2 profits for
            # self_platform (mixed) regime.
            profits = []
            j = 1
            while f"mean_profit_p{j}" in stats:
                try:
                    profits.append(float(stats[f"mean_profit_p{j}"]))
                except (TypeError, ValueError):
                    profits.append(float("nan"))
                j += 1
            profits_arr = np.array(profits) if profits else np.array([np.nan])

            if mode in ("self_self", "platform_platform"):
                val = float(np.nanmean(profits_arr))
                data_by_mode.setdefault(mode, []).append((value, val))
            elif mode == "self_platform":
                # Firm 1
                if profits_arr.size >= 1:
                    data_by_mode.setdefault("self_platform_p1", []).append(
                        (value, float(profits_arr[0]))
                    )
                # Firm 2
                if profits_arr.size >= 2:
                    data_by_mode.setdefault("self_platform_p2", []).append(
                        (value, float(profits_arr[1]))
                    )
            else:
                # Fallback: average over firms
                val = float(np.nanmean(profits_arr))
                data_by_mode.setdefault(mode, []).append((value, val))

        elif metric == "mean_price":
            # Special handling: show average price for self_self and
            # platform_platform, but separate firm 1/2 prices for
            # self_platform (mixed) regime.
            prices = []
            j = 1
            while f"mean_price_p{j}" in stats:
                try:
                    prices.append(float(stats[f"mean_price_p{j}"]))
                except (TypeError, ValueError):
                    prices.append(float("nan"))
                j += 1
            prices_arr = np.array(prices) if prices else np.array([np.nan])

            if mode in ("self_self", "platform_platform"):
                val = float(np.nanmean(prices_arr))
                data_by_mode.setdefault(mode, []).append((value, val))
            elif mode == "self_platform":
                # Firm 1
                if prices_arr.size >= 1:
                    data_by_mode.setdefault("self_platform_p1", []).append(
                        (value, float(prices_arr[0]))
                    )
                # Firm 2
                if prices_arr.size >= 2:
                    data_by_mode.setdefault("self_platform_p2", []).append(
                        (value, float(prices_arr[1]))
                    )
            else:
                # Fallback: average over firms
                val = float(np.nanmean(prices_arr))
                data_by_mode.setdefault(mode, []).append((value, val))

        else:
            val = _compute_metric(config, stats, metric)
            data_by_mode.setdefault(mode, []).append((value, val))

    if not data_by_mode:
        raise ValueError(f"No runs found matching param '{param_name}' in {exp_dir}")

    # Prepare plot
    fig, ax = plt.subplots(figsize=(8, 5))

    # Consistent colors and labels across all plots
    color_map = {
        "self_self": "C0",              # seller-led
        "platform_platform": "C1",      # platform-led
        "self_platform": "C2",          # mixed average (if used)
        "self_platform_p1": "C2",       # mixed firm 1 (firm pricing)
        "self_platform_p2": "C3",       # mixed firm 2 (platform pricing)
    }

    label_map = {
        "self_self": "Seller-led (self_self)",
        "platform_platform": "Platform-led (platform_platform)",
        "self_platform": "Mixed (self_platform, avg)",
        "self_platform_p1": "Mixed firm 1 (firm pricing)",
        "self_platform_p2": "Mixed firm 2 (platform pricing)",
    }

    # Plot each objective_mode as a separate line
    for mode, points in sorted(data_by_mode.items()):
        # Sort by parameter value
        points_sorted = sorted(points, key=lambda x: x[0])
        xs = np.array([p[0] for p in points_sorted])
        ys = np.array([p[1] for p in points_sorted])

        label = label_map.get(mode, mode)
        color = color_map.get(mode, None)

        ax.plot(
            xs,
            ys,
            marker="o",
            linestyle="-",
            label=label,
            color=color,
        )

    # Plot analytical thresholds as vertical lines, if available
    if sample_config is not None:
        thresholds = _compute_thresholds_from_config(sample_config, param_name)
        for i, threshold in enumerate(thresholds):
            label = "theoretical threshold"
            if len(thresholds) > 1:
                label += f" {i+1}"
            
            ax.axvline(
                threshold,
                color="red",
                linestyle="--",
                linewidth=2.0,
                label=label,
            )
    ax.set_xlabel(param_name)
    nice_metric = metric.replace("_", " ")
    ax.set_ylabel(nice_metric)
    ax.set_title(f"{nice_metric} vs {param_name} ({experiment_name})")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()

    if save:
        # Save inside `<experiment_name>/plots/` (legacy behavior)
        plots_dir = os.path.join(exp_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        filename = f"{metric}_vs_{param_name}.png"
        fig_path = os.path.join(plots_dir, filename)
        fig.savefig(fig_path, dpi=200)

        # Additionally save a copy inside `<experiment_name>/figures/`
        # so that all figures for an experiment live next to the data.
        figures_dir = os.path.join(exp_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)
        fig_path_figures = os.path.join(figures_dir, filename)
        fig.savefig(fig_path_figures, dpi=200)

    if show:
        plt.show()

    return fig


def plot_price_with_benchmarks(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    save: bool = True,
    show: bool = False,
) -> plt.Figure:
    """Plot prices for self_self and platform_platform with Nash/collusive benchmarks.

    This figure is intended to directly compare:

        - Simulated average prices under
            * seller-led      (objective_mode="self_self")
            * platform-led    (objective_mode="platform_platform")

        - Analytical benchmark prices from config.csv:
            * p_competitive (Nash / FF)
            * p_collusive   (Cooperative / F+F)

    For each parameter value in the experiment, we:
        * load stats for self_self and platform_platform runs,
        * compute the average price across firms for each mode,
        * read p_competitive and p_collusive from config.csv.
    All quantities are plotted against the swept parameter.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]

    if not run_dirs:
        raise ValueError(f"No run directories found under {exp_dir}")

    # Collect data by mode and benchmarks by parameter value
    prices_self: List[Tuple[float, float]] = []
    prices_platform: List[Tuple[float, float]] = []
    # value -> (p_comp, p_coll, p_pl) where p_pl = m / (2w)
    benchmarks: Dict[float, Tuple[float, float, float]] = {}
    sample_config: Dict[str, Any] | None = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue

        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        if sample_config is None:
            sample_config = config

        # Compute average price across firms for this run
        mean_prices = []
        i = 1
        while f"mean_price_p{i}" in stats:
            try:
                mean_prices.append(float(stats[f"mean_price_p{i}"]))
            except (TypeError, ValueError):
                mean_prices.append(float("nan"))
            i += 1
        if mean_prices:
            avg_price = float(np.nanmean(np.array(mean_prices)))
        else:
            avg_price = float("nan")

        if mode == "self_self":
            prices_self.append((value, avg_price))
        elif mode == "platform_platform":
            prices_platform.append((value, avg_price))

        # Benchmarks from config.csv (same for all modes at a given value)
        try:
            p_comp = float(config.get("p_competitive", np.nan))
            p_coll = float(config.get("p_collusive", np.nan))
            m_val = float(config.get("m", np.nan))
            w_val = float(config.get("w", np.nan))
            # Platform-led symmetric price from theory: p_pl = m / (2w)
            p_pl = m_val / (2.0 * w_val) if np.isfinite(m_val) and np.isfinite(w_val) and w_val != 0 else float("nan")
        except (TypeError, ValueError):
            p_comp, p_coll, p_pl = float("nan"), float("nan"), float("nan")

        if value not in benchmarks:
            benchmarks[value] = (p_comp, p_coll, p_pl)

    if not prices_self and not prices_platform:
        raise ValueError(
            f"No self_self/platform_platform runs found for param '{param_name}' in {exp_dir}"
        )

    # Sort data by parameter value
    def _sort_points(points: List[Tuple[float, float]]):
        pts = sorted(points, key=lambda x: x[0])
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        return xs, ys

    xs_self, ys_self = _sort_points(prices_self) if prices_self else (np.array([]), np.array([]))
    xs_pl, ys_pl = _sort_points(prices_platform) if prices_platform else (np.array([]), np.array([]))

    # Benchmarks: sort by parameter value
    bench_points = sorted(benchmarks.items(), key=lambda x: x[0])
    xs_bench = np.array([p[0] for p in bench_points])
    p_comp_arr = np.array([p[1][0] for p in bench_points])  # Nash
    p_coll_arr = np.array([p[1][1] for p in bench_points])  # Collusive
    p_pl_arr   = np.array([p[1][2] for p in bench_points])  # Platform-led p_pl = m/(2w)

    fig, ax = plt.subplots(figsize=(8, 5))

    if xs_self.size > 0:
        ax.plot(
            xs_self,
            ys_self,
            marker="o",
            linestyle="-",
            color="C0",
            label="Seller-led (self_self)",
        )

    if xs_pl.size > 0:
        ax.plot(
            xs_pl,
            ys_pl,
            marker="s",
            linestyle="-",
            color="C1",
            label="Platform-led (platform_platform)",
        )

    # Plot benchmarks as dashed lines/curves
    if xs_bench.size > 0:
        ax.plot(
            xs_bench,
            p_comp_arr,
            linestyle="--",
            color="black",
            label="Nash benchmark (p_competitive)",
        )
        ax.plot(
            xs_bench,
            p_coll_arr,
            linestyle=":",
            color="black",
            label="Collusive benchmark (p_collusive)",
        )
        ax.plot(
            xs_bench,
            p_pl_arr,
            linestyle="-.",
            color="grey",
            label="Platform-led benchmark (m/2w)",
        )

    # Optionally plot the analytical thresholds as vertical lines
    if sample_config is not None:
        thresholds = _compute_thresholds_from_config(sample_config, param_name)
        for i, threshold in enumerate(thresholds):
            label = "theoretical threshold"
            if len(thresholds) > 1:
                label += f" {i+1}"
            ax.axvline(
                threshold,
                color="red",
                linestyle="--",
                linewidth=2.0,
                label=label,
            )

    ax.set_xlabel(param_name)
    ax.set_ylabel("price")
    ax.set_title(f"Prices vs {param_name}")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()

    if save:
        plots_dir = os.path.join(exp_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        filename = f"prices_with_benchmarks_vs_{param_name}.png"
        fig_path = os.path.join(plots_dir, filename)
        fig.savefig(fig_path, dpi=200)

        figures_dir = os.path.join(exp_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)
        fig_path_figures = os.path.join(figures_dir, filename)
        fig.savefig(fig_path_figures, dpi=200)

    if show:
        plt.show()

    return fig


def plot_price_with_benchmarks_joint_platform(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    joint_num_sessions: int | None = None,
    save: bool = True,
    show: bool = False,
) -> plt.Figure:
    """Like plot_price_with_benchmarks, but also add a joint platform agent line.

    The additional line corresponds to a *single* Q-learning platform agent
    that chooses joint prices (p1, p2), using the same LinearDuopolyModel
    parameters as in the saved experiment. For each parameter value, we:

        * read config.csv to recover (m, w, theta, c, lambda, k, etc.),
        * instantiate a LinearDuopolyModel with objective_mode='platform_platform',
        * run run_joint_platform_agent() for some number of sessions,
        * compute the average of the learned (p1, p2) prices, and
        * plot this as "Platform-led joint (1 agent)" alongside:
              - Seller-led (self_self)
              - Platform-led (platform_platform, 2 agents)
              - Nash, collusive, and m/(2w) benchmarks.

    This does not depend on the existing saved cycle_statistics for the joint
    agent – it recomputes joint-agent outcomes from the config for each
    parameter value – and it does not affect existing figures.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]

    if not run_dirs:
        raise ValueError(f"No run directories found under {exp_dir}")

    prices_self: List[Tuple[float, float]] = []
    prices_platform: List[Tuple[float, float]] = []
    joint_platform: List[Tuple[float, float]] = []
    # value -> (p_comp, p_coll, p_pl)
    benchmarks: Dict[float, Tuple[float, float, float]] = {}
    # value -> config dict (used to reconstruct model for joint agent)
    configs_by_value: Dict[float, Dict[str, Any]] = {}
    sample_config: Dict[str, Any] | None = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue

        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        if sample_config is None:
            sample_config = config
        configs_by_value.setdefault(value, config)

        # Average price across firms for this run
        mean_prices = []
        i = 1
        while f"mean_price_p{i}" in stats:
            try:
                mean_prices.append(float(stats[f"mean_price_p{i}"]))
            except (TypeError, ValueError):
                mean_prices.append(float("nan"))
            i += 1
        avg_price = float(np.nanmean(np.array(mean_prices))) if mean_prices else float("nan")

        if mode == "self_self":
            prices_self.append((value, avg_price))
        elif mode == "platform_platform":
            prices_platform.append((value, avg_price))

        # Benchmarks from config.csv (same for all modes at a given value)
        try:
            p_comp = float(config.get("p_competitive", np.nan))
            p_coll = float(config.get("p_collusive", np.nan))
            m_val = float(config.get("m", np.nan))
            w_val = float(config.get("w", np.nan))
            p_pl = m_val / (2.0 * w_val) if np.isfinite(m_val) and np.isfinite(w_val) and w_val != 0 else float("nan")
        except (TypeError, ValueError):
            p_comp, p_coll, p_pl = float("nan"), float("nan"), float("nan")

        if value not in benchmarks:
            benchmarks[value] = (p_comp, p_coll, p_pl)

    if not prices_self and not prices_platform:
        raise ValueError(
            f"No self_self/platform_platform runs found for param '{param_name}' in {exp_dir}"
        )

    # Recompute joint-platform agent outcomes per parameter value
    for value, config in sorted(configs_by_value.items(), key=lambda x: x[0]):
        try:
            m_val = float(config["m"])
            w_val = float(config["w"])
            theta_val = float(config["theta"])
            c_val = float(config["c"])
            lam_val = float(config.get("lambda", config.get("lambda_", np.nan)))
        except KeyError:
            continue

        try:
            k_val = int(config.get("k", 15))
            memory_val = int(config.get("memory", 1))
            alpha_val = float(config.get("alpha", 0.1))
            beta_val = float(config.get("beta", 0.1 / 2500))
            delta_val = float(config.get("delta", 0.95))
            default_nsessions = int(config.get("num_sessions", 50))
        except (TypeError, ValueError):
            k_val, memory_val = 15, 1
            alpha_val, beta_val, delta_val = 0.1, 0.1 / 2500, 0.95
            default_nsessions = 50

        # Use a smaller, visualization-friendly number of sessions if the
        # caller does not override it. The full experiments in main.py may
        # use many sessions and a very large tmax, which is fine for offline
        # sweeps but can make interactive plotting painfully slow.
        #
        # Here we default to a modest number of sessions and clamp tmax/
        # tstable to smaller values so that run_joint_platform_agent returns
        # quickly when called from a notebook.
        n_sessions = joint_num_sessions or min(default_nsessions, 10)

        # Clamp tmax / tstable for the joint agent so plotting doesn't hang.
        try:
            tmax_val = int(config.get("tmax", 1e5))
        except (TypeError, ValueError):
            tmax_val = int(1e5)
        try:
            tstable_val = int(config.get("tstable", 5_000))
        except (TypeError, ValueError):
            tstable_val = 5_000

        # Further clamp to safe upper bounds for interactive use
        tmax_val = min(tmax_val, 200_000)
        tstable_val = min(tstable_val, 10_000)

        game_joint = LinearDuopolyModel(
            m=m_val,
            w=w_val,
            theta=theta_val,
            c=c_val,
            lambda_=lam_val,
            k=k_val,
            memory=memory_val,
            alpha=alpha_val,
            beta=beta_val,
            delta=delta_val,
            num_sessions=n_sessions,
            tmax=tmax_val,
            tstable=tstable_val,
            aprint=False,
            objective_mode="platform_platform",
        )

        jp = run_joint_platform_agent(game_joint, num_sessions=n_sessions)
        if jp.size > 0:
            joint_avg_price = float(np.mean(jp))
            joint_platform.append((value, joint_avg_price))

    # Helper to sort (x,y) points
    def _sort_points(points: List[Tuple[float, float]]):
        pts = sorted(points, key=lambda x: x[0])
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        return xs, ys

    xs_self, ys_self = _sort_points(prices_self) if prices_self else (np.array([]), np.array([]))
    xs_pl, ys_pl = _sort_points(prices_platform) if prices_platform else (np.array([]), np.array([]))
    xs_joint, ys_joint = _sort_points(joint_platform) if joint_platform else (np.array([]), np.array([]))

    bench_points = sorted(benchmarks.items(), key=lambda x: x[0])
    xs_bench = np.array([p[0] for p in bench_points])
    p_comp_arr = np.array([p[1][0] for p in bench_points])
    p_coll_arr = np.array([p[1][1] for p in bench_points])
    p_pl_arr = np.array([p[1][2] for p in bench_points])

    fig, ax = plt.subplots(figsize=(8, 5))

    if xs_self.size > 0:
        ax.plot(
            xs_self,
            ys_self,
            marker="o",
            linestyle="-",
            color="C0",
            label="Seller-led (self_self)",
        )

    if xs_pl.size > 0:
        ax.plot(
            xs_pl,
            ys_pl,
            marker="s",
            linestyle="-",
            color="C1",
            label="Platform-led (platform_platform, 2 agents)",
        )

    if xs_joint.size > 0:
        ax.plot(
            xs_joint,
            ys_joint,
            marker="^",
            linestyle="--",
            color="C4",
            label="Platform-led (platform_platform, 1 agents)",
        )

    # Benchmarks
    if xs_bench.size > 0:
        ax.plot(
            xs_bench,
            p_comp_arr,
            linestyle="--",
            color="black",
            label="Nash benchmark (p_competitive)",
        )
        ax.plot(
            xs_bench,
            p_coll_arr,
            linestyle=":",
            color="black",
            label="Collusive benchmark (p_collusive)",
        )
        ax.plot(
            xs_bench,
            p_pl_arr,
            linestyle="-.",
            color="grey",
            label="Platform-led benchmark (m/2w)",
        )

    # Threshold line
    if sample_config is not None:
        thresholds = _compute_thresholds_from_config(sample_config, param_name)
        for i, threshold in enumerate(thresholds):
            label = "theoretical threshold"
            if len(thresholds) > 1:
                label += f" {i+1}"
            ax.axvline(
                threshold,
                color="red",
                linestyle="--",
                linewidth=2.0,
                label=label,
            )

    ax.set_xlabel(param_name)
    ax.set_ylabel("price")
    ax.set_title(f"Prices vs {param_name}")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()

    if save:
        plots_dir = os.path.join(exp_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        filename = f"prices_with_benchmarks_joint_vs_{param_name}.png"
        fig_path = os.path.join(plots_dir, filename)
        fig.savefig(fig_path, dpi=200)

        figures_dir = os.path.join(exp_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)
        fig_path_figures = os.path.join(figures_dir, filename)
        fig.savefig(fig_path_figures, dpi=200)

    if show:
        plt.show()

    return fig


def plot_per_firm_prices_with_benchmarks_joint_platform(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    joint_num_sessions: int | None = None,
    save: bool = True,
    show: bool = False,
    show_benchmarks: bool = False,
) -> plt.Figure:
    """Plot average prices **separately for each firm** with benchmarks + joint platform.

    This is the asymmetric-seller analogue of
    ``plot_price_with_benchmarks_joint_platform``.

    For each swept parameter value, this function plots (on two subplots):

    - Seller-led (self_self): mean_price_p1 and mean_price_p2
    - Platform-led (platform_platform): mean_price_p1 and mean_price_p2
    - Joint platform agent (1 agent): recomputed using the saved config

    Benchmarks (from config.csv):
    - p_platform_i    (m_i/(2w)) per firm, if present; otherwise scalar

    Notes
    -----
    * Works for n=2 (duopoly). For asymmetric runs saved by this repo, the
      per-firm fields are saved as: m_1,m_2 and p_*_1,p_*_2.
    * The joint platform line is recomputed (not loaded) so you can choose
      a smaller ``joint_num_sessions`` for fast plotting.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]
    if not run_dirs:
        raise ValueError(f"No run directories found under {exp_dir}")

    # value -> list of (mode, mean_prices_array)
    prices_by_mode: dict[str, list[tuple[float, np.ndarray]]] = {}

    # value -> p_platform_vec shape (2,)
    platform_benchmarks: dict[float, np.ndarray] = {}

    # value -> config dict (used to reconstruct model for joint agent)
    configs_by_value: dict[float, dict[str, Any]] = {}

    # Track m-values if present (for annotation)
    m_by_value: dict[float, tuple[float, float]] = {}

    sample_config = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue

        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        configs_by_value.setdefault(value, config)
        
        if sample_config is None:
            sample_config = config

        # Record m_1, m_2 if available (asymmetric runs)
        try:
            if ("m_1" in config) and ("m_2" in config):
                m_by_value[value] = (float(config["m_1"]), float(config["m_2"]))
        except (TypeError, ValueError):
            pass

        # Collect per-firm mean prices (expects mean_price_p1, mean_price_p2)
        p1 = float(stats.get("mean_price_p1", np.nan))
        p2 = float(stats.get("mean_price_p2", np.nan))
        prices_by_mode.setdefault(mode, []).append((value, np.array([p1, p2], dtype=float)))

        # Benchmarks: we only plot per-firm platform benchmark p_platform_i.
        try:
            p_pl_s = float(config.get("p_platform", np.nan))
            p_pl_1 = float(config.get("p_platform_1", p_pl_s))
            p_pl_2 = float(config.get("p_platform_2", p_pl_s))
        except (TypeError, ValueError):
            continue

        if value not in platform_benchmarks:
            platform_benchmarks[value] = np.array([p_pl_1, p_pl_2], dtype=float)

    if not prices_by_mode:
        raise ValueError(f"No runs found matching param '{param_name}' in {exp_dir}")

    # Joint platform recomputation per value
    joint_platform: list[tuple[float, np.ndarray]] = []  # (value, [p1,p2])
    for value, config in sorted(configs_by_value.items(), key=lambda x: x[0]):
        # Only meaningful for duopoly
        try:
            N_val = int(config.get("n", 2))
        except (TypeError, ValueError):
            N_val = 2
        if N_val != 2:
            continue

        # Extract parameters to reconstruct the environment
        try:
            w_val = float(config["w"])
            theta_val = float(config["theta"])
            c_val = float(config["c"])
            lam_val = float(config.get("lambda", config.get("lambda_", np.nan)))
        except (KeyError, TypeError, ValueError):
            continue

        # Detect asymmetry
        asym = bool(config.get("asymmetry_case", False))
        if asym and ("m_1" in config) and ("m_2" in config):
            m_val = [float(config["m_1"]), float(config["m_2"]) ]
            game_joint = LinearOligopolyModel(
                n=2,
                asymmetry_case=True,
                m=m_val,
                w=w_val,
                theta=theta_val,
                c=c_val,
                lambda_=lam_val,
                k=int(config.get("k", 15)),
                memory=int(config.get("memory", 1)),
                alpha=float(config.get("alpha", 0.1)),
                beta=float(config.get("beta", 0.1 / 2500)),
                delta=float(config.get("delta", 0.95)),
                num_sessions=int(joint_num_sessions or min(int(config.get("num_sessions", 10)), 10)),
                tmax=min(int(config.get("tmax", 200_000)), 200_000),
                tstable=min(int(config.get("tstable", 10_000)), 10_000),
                aprint=False,
                objective_mode="platform_platform",
            )
        else:
            # Symmetric config: use LinearDuopolyModel for backward compatibility
            try:
                m_scalar = float(config["m"])
            except (KeyError, TypeError, ValueError):
                continue
            game_joint = LinearDuopolyModel(
                m=m_scalar,
                w=w_val,
                theta=theta_val,
                c=c_val,
                lambda_=lam_val,
                k=int(config.get("k", 15)),
                memory=int(config.get("memory", 1)),
                alpha=float(config.get("alpha", 0.1)),
                beta=float(config.get("beta", 0.1 / 2500)),
                delta=float(config.get("delta", 0.95)),
                num_sessions=int(joint_num_sessions or min(int(config.get("num_sessions", 10)), 10)),
                tmax=min(int(config.get("tmax", 200_000)), 200_000),
                tstable=min(int(config.get("tstable", 10_000)), 10_000),
                aprint=False,
                objective_mode="platform_platform",
            )

        jp = run_joint_platform_agent(game_joint, num_sessions=int(getattr(game_joint, "num_sessions", 10)))
        if jp.size == 0:
            continue
        joint_platform.append((value, np.mean(jp, axis=0).astype(float)))

    # Helper for sorting lists of (value, vec)
    def _sort_points(points: list[tuple[float, np.ndarray]]):
        pts = sorted(points, key=lambda x: x[0])
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.stack([p[1] for p in pts], axis=0)  # shape (T,2)
        return xs, ys

    # Prepare plot: two subplots (firm 1 / firm 2)
    # Use shared y-axis so levels are directly comparable across firms.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    ax1, ax2 = axes[0], axes[1]

    color_map = {
        "self_self": "C0",
        "platform_platform": "C1",
        "self_platform": "C2",
        "platform_joint": "C4",
    }

    label_map = {
        "self_self": "Seller-led (self_self)",
        "platform_platform": "Platform-led (platform_platform)",
        "self_platform": "Mixed (self_platform)",
        "platform_joint": "Platform-led joint (1 agent)",
    }

    # Plot mode lines
    # Only show seller-led and platform-led (omit mixed self_platform by default)
    for mode in ("self_self", "platform_platform"):
        if mode not in prices_by_mode:
            continue
        points = prices_by_mode[mode]
        xs, ys = _sort_points(points)
        ax1.plot(xs, ys[:, 0], marker="o", color=color_map.get(mode, None), label=label_map.get(mode, mode))
        ax2.plot(xs, ys[:, 1], marker="o", color=color_map.get(mode, None), label=label_map.get(mode, mode))

    # Plot joint platform lines (if recomputed)
    if joint_platform:
        xsj, ysj = _sort_points(joint_platform)
        ax1.plot(xsj, ysj[:, 0], marker="^", linestyle="--", color=color_map["platform_joint"], label=label_map["platform_joint"])
        ax2.plot(xsj, ysj[:, 1], marker="^", linestyle="--", color=color_map["platform_joint"], label=label_map["platform_joint"])

    # Plot platform benchmarks per firm (optional reference line).
    if show_benchmarks and platform_benchmarks:
        bench_points = sorted(platform_benchmarks.items(), key=lambda x: x[0])
        xs_b = np.array([p[0] for p in bench_points], dtype=float)
        p_pl_arr = np.stack([p[1] for p in bench_points], axis=0)  # (T,2)

        ax1.plot(
            xs_b,
            p_pl_arr[:, 0],
            linestyle="-.",
            color="grey",
            label="Platform benchmark (p_platform_1)",
        )
        ax2.plot(
            xs_b,
            p_pl_arr[:, 1],
            linestyle="-.",
            color="grey",
            label="Platform benchmark (p_platform_2)",
        )

    ax1.set_title("Firm 1 average price")
    ax2.set_title("Firm 2 average price")
    ax1.set_xlabel(param_name)
    ax2.set_xlabel(param_name)
    ax1.set_ylabel("price")
    ax2.set_ylabel("price")

    for ax in (ax1, ax2):
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)

    # Force identical y-limits (in addition to sharey=True) so exported
    # figures remain comparable even if matplotlib changes defaults.
    ymins = []
    ymaxs = []
    for ax in (ax1, ax2):
        y0, y1 = ax.get_ylim()
        ymins.append(y0)
        ymaxs.append(y1)
    y_min = float(np.min(ymins))
    y_max = float(np.max(ymaxs))
    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)

    # Add theoretical lambda thresholds if this is a lambda sweep
    if sample_config is not None and param_name in ("lambda", "lambda_"):
        thresholds = _compute_thresholds_from_config(sample_config, param_name)
        for i, threshold in enumerate(thresholds):
            label = f"λ_{i+1}"
            ax1.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=label, alpha=0.7)
            ax2.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=label, alpha=0.7)

    # Add figure-level annotation about m-values if present.
    if m_by_value:
        vals = sorted(m_by_value.items(), key=lambda x: x[0])
        m1s = np.array([v[1][0] for v in vals], dtype=float)
        m2s = np.array([v[1][1] for v in vals], dtype=float)
        if np.allclose(m1s, m1s[0]) and np.allclose(m2s, m2s[0]):
            m_note = f"m1={m1s[0]:.3g}, m2={m2s[0]:.3g}"
        else:
            m_note = (
                f"m1 range [{np.min(m1s):.3g}, {np.max(m1s):.3g}], "
                f"m2 range [{np.min(m2s):.3g}, {np.max(m2s):.3g}]"
            )
        fig.suptitle(f"{experiment_name} | {param_name} sweep | {m_note}", fontsize=11)
        # Make room for suptitle
        fig.tight_layout(rect=[0, 0, 1, 0.93])

    plt.tight_layout()

    if save:
        plots_dir = os.path.join(exp_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        filename = f"per_firm_prices_with_benchmarks_joint_vs_{param_name}.png"
        fig_path = os.path.join(plots_dir, filename)
        fig.savefig(fig_path, dpi=200)

        figures_dir = os.path.join(exp_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)
        fig_path_figures = os.path.join(figures_dir, filename)
        fig.savefig(fig_path_figures, dpi=200)

    if show:
        plt.show()

    return fig


def plot_per_firm_profits_joint_platform(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    joint_num_sessions: int | None = None,
    save: bool = True,
    show: bool = False,
) -> plt.Figure:
    """Plot average profits **separately for each firm** with joint platform, plus platform profit.

    This is the profit analogue of
    ``plot_per_firm_prices_with_benchmarks_joint_platform``.

    For each swept parameter value, this function plots (on three subplots):

    - Seller-led (self_self): mean_profit_p1, mean_profit_p2, and platform_profit
    - Platform-led (platform_platform): mean_profit_p1, mean_profit_p2, and platform_profit
    - Joint platform agent (1 agent): recomputed using the saved config

    Notes
    -----
    * Works for n=2 (duopoly). 
    * The joint platform line is recomputed (not loaded) so you can choose
      a smaller ``joint_num_sessions`` for fast plotting.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]
    if not run_dirs:
        raise ValueError(f"No run directories found under {exp_dir}")

    # value -> list of (mode, mean_profits_array), where array is [p1, p2, platform_profit]
    profits_by_mode: dict[str, list[tuple[float, np.ndarray]]] = {}

    # value -> config dict (used to reconstruct model for joint agent)
    configs_by_value: dict[float, dict[str, Any]] = {}

    # Track m-values if present (for annotation)
    m_by_value: dict[float, tuple[float, float]] = {}

    sample_config = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue

        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        configs_by_value.setdefault(value, config)
        
        if sample_config is None:
            sample_config = config

        # Record m_1, m_2 if available (asymmetric runs)
        try:
            if ("m_1" in config) and ("m_2" in config):
                m_by_value[value] = (float(config["m_1"]), float(config["m_2"]))
        except (TypeError, ValueError):
            pass

        # Collect per-firm mean profits and platform profit
        p1 = float(stats.get("mean_profit_p1", np.nan))
        p2 = float(stats.get("mean_profit_p2", np.nan))
        p_plat = float(stats.get("mean_platform_profit", np.nan))
        profits_by_mode.setdefault(mode, []).append((value, np.array([p1, p2, p_plat], dtype=float)))

    if not profits_by_mode:
        raise ValueError(f"No runs found matching param '{param_name}' in {exp_dir}")

    # Joint platform recomputation per value
    joint_platform: list[tuple[float, np.ndarray]] = []  # (value, [p1,p2])
    for value, config in sorted(configs_by_value.items(), key=lambda x: x[0]):
        # Only meaningful for duopoly
        try:
            N_val = int(config.get("n", 2))
        except (TypeError, ValueError):
            N_val = 2
        if N_val != 2:
            continue

        # Extract parameters to reconstruct the environment
        try:
            w_val = float(config["w"])
            theta_val = float(config["theta"])
            c_val = float(config["c"])
            lam_val = float(config.get("lambda", config.get("lambda_", np.nan)))
        except (KeyError, TypeError, ValueError):
            continue

        # Detect asymmetry
        asym = bool(config.get("asymmetry_case", False))
        if asym and ("m_1" in config) and ("m_2" in config):
            m_val = [float(config["m_1"]), float(config["m_2"]) ]
            game_joint = LinearOligopolyModel(
                n=2,
                asymmetry_case=True,
                m=m_val,
                w=w_val,
                theta=theta_val,
                c=c_val,
                lambda_=lam_val,
                k=int(config.get("k", 15)),
                memory=int(config.get("memory", 1)),
                alpha=float(config.get("alpha", 0.1)),
                beta=float(config.get("beta", 0.1 / 2500)),
                delta=float(config.get("delta", 0.95)),
                num_sessions=int(joint_num_sessions or min(int(config.get("num_sessions", 10)), 10)),
                tmax=min(int(config.get("tmax", 200_000)), 200_000),
                tstable=min(int(config.get("tstable", 10_000)), 10_000),
                aprint=False,
                objective_mode="platform_platform",
            )
        else:
            # Symmetric config: use LinearDuopolyModel for backward compatibility
            try:
                m_scalar = float(config["m"])
            except (KeyError, TypeError, ValueError):
                continue
            game_joint = LinearDuopolyModel(
                m=m_scalar,
                w=w_val,
                theta=theta_val,
                c=c_val,
                lambda_=lam_val,
                k=int(config.get("k", 15)),
                memory=int(config.get("memory", 1)),
                alpha=float(config.get("alpha", 0.1)),
                beta=float(config.get("beta", 0.1 / 2500)),
                delta=float(config.get("delta", 0.95)),
                num_sessions=int(joint_num_sessions or min(int(config.get("num_sessions", 10)), 10)),
                tmax=min(int(config.get("tmax", 200_000)), 200_000),
                tstable=min(int(config.get("tstable", 10_000)), 10_000),
                aprint=False,
                objective_mode="platform_platform",
            )

        jp_prices = run_joint_platform_agent(game_joint, num_sessions=int(getattr(game_joint, "num_sessions", 10)))
        if jp_prices.size == 0:
            continue
        
        # Calculate profits from the joint prices
        jp_profits_runs = []
        for i_s in range(jp_prices.shape[0]):
            prices = jp_prices[i_s]
            # _base_profits returns (profits, quantities)
            profits, q = game_joint._base_profits(prices)
            # Platform profit = lambda * (p1*q1 + p2*q2)
            plat_prof = float(game_joint.lambda_ * np.dot(prices, q))
            jp_profits_runs.append([profits[0], profits[1], plat_prof])
            
        joint_platform.append((value, np.mean(jp_profits_runs, axis=0).astype(float)))

    # Helper for sorting lists of (value, vec)
    def _sort_points(points: list[tuple[float, np.ndarray]]):
        pts = sorted(points, key=lambda x: x[0])
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.stack([p[1] for p in pts], axis=0)  # shape (T,2)
        return xs, ys

    # Prepare plot: three subplots (firm 1 / firm 2 / platform)
    # Use shared y-axis for the firms, but let platform profit scale freely.
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True)
    ax1, ax2, ax3 = axes[0], axes[1], axes[2]

    color_map = {
        "self_self": "C0",
        "platform_platform": "C1",
        "self_platform": "C2",
        "platform_joint": "C4",
    }

    label_map = {
        "self_self": "Seller-led (self_self)",
        "platform_platform": "Platform-led (platform_platform)",
        "self_platform": "Mixed (self_platform)",
        "platform_joint": "Platform-led joint (1 agent)",
    }

    # Plot mode lines
    # Only show seller-led and platform-led (omit mixed self_platform by default)
    for mode in ("self_self", "platform_platform"):
        if mode not in profits_by_mode:
            continue
        points = profits_by_mode[mode]
        xs, ys = _sort_points(points)
        ax1.plot(xs, ys[:, 0], marker="o", color=color_map.get(mode, None), label=label_map.get(mode, mode))
        ax2.plot(xs, ys[:, 1], marker="o", color=color_map.get(mode, None), label=label_map.get(mode, mode))
        ax3.plot(xs, ys[:, 2], marker="o", color=color_map.get(mode, None), label=label_map.get(mode, mode))

    # Plot joint platform lines (if recomputed)
    if joint_platform:
        xsj, ysj = _sort_points(joint_platform)
        ax1.plot(xsj, ysj[:, 0], marker="^", linestyle="--", color=color_map["platform_joint"], label=label_map["platform_joint"])
        ax2.plot(xsj, ysj[:, 1], marker="^", linestyle="--", color=color_map["platform_joint"], label=label_map["platform_joint"])
        ax3.plot(xsj, ysj[:, 2], marker="^", linestyle="--", color=color_map["platform_joint"], label=label_map["platform_joint"])

    ax1.set_title("Firm 1 average profit")
    ax2.set_title("Firm 2 average profit")
    ax3.set_title("Platform profit")
    ax1.set_xlabel(param_name)
    ax2.set_xlabel(param_name)
    ax3.set_xlabel(param_name)
    ax1.set_ylabel("profit")
    ax2.set_ylabel("profit")
    ax3.set_ylabel("profit")

    for ax in (ax1, ax2, ax3):
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)

    # Force identical y-limits ONLY for Firm 1 and Firm 2
    ymins = []
    ymaxs = []
    for ax in (ax1, ax2):
        y0, y1 = ax.get_ylim()
        ymins.append(y0)
        ymaxs.append(y1)
    y_min = float(np.min(ymins))
    y_max = float(np.max(ymaxs))
    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)
    
    # Optional: Plot theoretical lambda thresholds on the profit plots as well
    if sample_config is not None and param_name in ("lambda", "lambda_"):
        thresholds = _compute_thresholds_from_config(sample_config, param_name)
        for i, threshold in enumerate(thresholds):
            label = f"λ_{i+1}"
            ax1.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=label, alpha=0.7)
            ax2.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=label, alpha=0.7)
            ax3.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=label, alpha=0.7)

    # Add figure-level annotation about m-values if present.
    if m_by_value:
        vals = sorted(m_by_value.items(), key=lambda x: x[0])
        m1s = np.array([v[1][0] for v in vals], dtype=float)
        m2s = np.array([v[1][1] for v in vals], dtype=float)
        if np.allclose(m1s, m1s[0]) and np.allclose(m2s, m2s[0]):
            m_note = f"m1={m1s[0]:.3g}, m2={m2s[0]:.3g}"
        else:
            m_note = (
                f"m1 range [{np.min(m1s):.3g}, {np.max(m1s):.3g}], "
                f"m2 range [{np.min(m2s):.3g}, {np.max(m2s):.3g}]"
            )
        fig.suptitle(f"{experiment_name} | {param_name} sweep | {m_note}", fontsize=11)
        # Make room for suptitle
        fig.tight_layout(rect=[0, 0, 1, 0.93])

    plt.tight_layout()

    if save:
        plots_dir = os.path.join(exp_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        filename = f"per_firm_profits_joint_vs_{param_name}.png"
        fig_path = os.path.join(plots_dir, filename)
        fig.savefig(fig_path, dpi=200)

        figures_dir = os.path.join(exp_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)
        fig_path_figures = os.path.join(figures_dir, filename)
        fig.savefig(fig_path_figures, dpi=200)

    if show:
        plt.show()

    return fig


def plot_all_standard_metrics_for_experiment(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    save: bool = True,
    show: bool = False,
) -> Dict[str, plt.Figure]:
    """Convenience wrapper to plot all standard metrics for one experiment.

    This will generate six PNGs (if save=True):

        - mean_price_vs_<param>.png
        - mean_profit_vs_<param>.png
        - price_gain_vs_<param>.png
        - profit_gain_vs_<param>.png
        - platform_profit_vs_<param>.png
        - prices_with_benchmarks_vs_<param>.png

    and return a dict of {metric_name: figure} plus the benchmarks figure
    under the key "prices_with_benchmarks".
    """

    # Core metrics handled via plot_metric_vs_param; the special
    # "prices_with_benchmarks" figure is created separately below.
    metrics = ["mean_price", "mean_profit", "platform_profit"] #"price_gain", "profit_gain", 
    figs: Dict[str, plt.Figure] = {}
    for m in metrics:
        figs[m] = plot_metric_vs_param(
            experiments_root=experiments_root,
            experiment_name=experiment_name,
            param_name=param_name,
            metric=m,
            save=save,
            show=show,
        )

    # Additional figure: prices for self_self & platform_platform with Nash/coll benchmarks
    figs["prices_with_benchmarks"] = plot_price_with_benchmarks(
        experiments_root=experiments_root,
        experiment_name=experiment_name,
        param_name=param_name,
        save=save,
        show=show,
    )

    return figs


# =========================================================================
# Paper-ready figure generation
# =========================================================================

# Mapping from internal parameter names to nice LaTeX-style axis labels
_PARAM_LABELS = {
    "theta": r"Intra-platform substitution ($\theta$)",
    "w": r"Outside-option substitution ($w$)",
    "c": r"Marginal cost ($c$)",
    "m": r"Market size ($m$)",
    "lambda_": r"Commission rate ($\lambda$)",
}

# Mapping from internal parameter names to short file-safe names
_PARAM_FILE = {
    "theta": "theta",
    "w": "w",
    "c": "c",
    "m": "m",
    "lambda_": "lambda",
}


def plot_paper_figure(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    experiment_name_joint: str | None = None,
    joint_num_sessions: int = 50,
    save: bool = True,
    show: bool = False,
    figsize: Tuple[float, float] = (5.5, 4.0),
    output_dir: str | None = None,
    threshold_override: float | None = None,
    show_legend: bool = True,
    show_std: bool = True,
    std_alpha: float = 0.15,
    delta_collusion: float = 0.0,
) -> plt.Figure:
    """Generate a single paper-ready figure: price vs swept parameter.

    The vertical dashed threshold line uses the dynamic (repeated-game)
    formula with the supplied `delta_collusion`. Pass 0.0 (default) for
    the static Bertrand threshold; pass e.g. 0.5 for a threshold that
    accounts for residual tacit coordination among the seller-led
    Q-learning agents.

    Plots three simulation lines (no markers, clean style):
        - Seller-led (self_self)
        - Platform-led, per-firm agents (platform_platform)
        - Platform-led, joint agent (1 agent)

    Plus three analytical benchmarks as thin reference lines:
        - Competitive (Nash) price  p*
        - Collusive price           p^col
        - Platform-led benchmark    m/(2w)

    And a vertical dashed line at the theoretical threshold.

    Parameters
    ----------
    experiments_root : str
        Path to the root results directory.
    experiment_name : str
        Subdirectory for the per-firm-agent results (e.g. 'sweep_theta_oligopoly').
    param_name : str
        Swept parameter ('theta', 'w', 'c', 'm').
    experiment_name_joint : str | None
        If provided, load joint-agent results from this experiment instead
        of recomputing them.  If None, recompute on the fly.
    joint_num_sessions : int
        Number of sessions for the joint platform agent (if recomputed).
    save : bool
        Save figure as PDF and PNG.
    show : bool
        Call plt.show().
    figsize : tuple
        Figure dimensions in inches.
    output_dir : str | None
        Directory to save figures.  Defaults to <exp_dir>/paper_figures/.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]

    # ------------------------------------------------------------------
    # Collect data
    # ------------------------------------------------------------------
    # Each list now stores (value, mean_avg_price, mean_avg_std) where the
    # std is the cross-firm average of the across-session std of the
    # per-session, per-firm mean price.
    prices_self: List[Tuple[float, float, float]] = []
    prices_platform: List[Tuple[float, float, float]] = []
    joint_inline: List[Tuple[float, float, float]] = []
    benchmarks: Dict[float, Tuple[float, float, float]] = {}
    configs_by_value: Dict[float, Dict[str, Any]] = {}
    sample_config: Dict[str, Any] | None = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue
        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        if sample_config is None:
            sample_config = config
        configs_by_value.setdefault(value, config)

        # Average price across firms
        mean_prices = []
        i = 1
        while f"mean_price_p{i}" in stats:
            try:
                mean_prices.append(float(stats[f"mean_price_p{i}"]))
            except (TypeError, ValueError):
                mean_prices.append(float("nan"))
            i += 1
        avg_price = float(np.nanmean(mean_prices)) if mean_prices else float("nan")

        # Cross-firm mean of per-firm across-session std (an approximation
        # of the equilibrium price's run-to-run variability).
        std_prices = []
        i = 1
        while f"std_price_p{i}" in stats:
            try:
                std_prices.append(float(stats[f"std_price_p{i}"]))
            except (TypeError, ValueError):
                std_prices.append(float("nan"))
            i += 1
        avg_std = float(np.nanmean(std_prices)) if std_prices else float("nan")

        if mode == "self_self":
            prices_self.append((value, avg_price, avg_std))
        elif mode == "platform_platform":
            prices_platform.append((value, avg_price, avg_std))
        elif mode == "platform_joint":
            # Saved joint-platform-agent run from the same experiment.
            # Use it directly instead of recomputing on the fly below.
            joint_inline.append((value, avg_price, avg_std))

        # Benchmarks
        try:
            p_comp = float(config.get("p_competitive", np.nan))
            p_coll = float(config.get("p_collusive", np.nan))
            m_val = float(config.get("m", np.nan))
            w_val = float(config.get("w", np.nan))
            p_pl = m_val / (2.0 * w_val) if w_val != 0 else float("nan")
        except (TypeError, ValueError):
            p_comp, p_coll, p_pl = np.nan, np.nan, np.nan

        if value not in benchmarks:
            benchmarks[value] = (p_comp, p_coll, p_pl)

    # ------------------------------------------------------------------
    # Joint platform agent
    # ------------------------------------------------------------------
    # Resolution order:
    #   1. If saved `platform_joint` runs exist in the same experiment
    #      directory (preferred -- they were generated with the same
    #      session count and learning budget as the other regimes), use
    #      those.
    #   2. If `experiment_name_joint` is provided, load joint results
    #      from a separate experiment directory (legacy path).
    #   3. Otherwise, recompute the joint agent on the fly using
    #      `joint_num_sessions` (only for backward compatibility; this
    #      is slow and not recommended for paper figures).
    joint_platform: List[Tuple[float, float]] = list(joint_inline)

    if not joint_platform and experiment_name_joint is not None:
        # Load from saved results
        joint_dir = os.path.join(experiments_root, experiment_name_joint)
        if os.path.exists(joint_dir):
            for rd in os.listdir(joint_dir):
                rd_path = os.path.join(joint_dir, rd)
                if not os.path.isdir(rd_path):
                    continue
                try:
                    p_name, value, mode = _parse_run_dir_name(rd)
                except ValueError:
                    continue
                if p_name != param_name or mode != "platform_platform":
                    continue
                _, stats = _load_run_data(rd_path)
                mean_prices = []
                i = 1
                while f"mean_price_p{i}" in stats:
                    try:
                        mean_prices.append(float(stats[f"mean_price_p{i}"]))
                    except (TypeError, ValueError):
                        mean_prices.append(float("nan"))
                    i += 1
                std_prices = []
                i = 1
                while f"std_price_p{i}" in stats:
                    try:
                        std_prices.append(float(stats[f"std_price_p{i}"]))
                    except (TypeError, ValueError):
                        std_prices.append(float("nan"))
                    i += 1
                avg_std = float(np.nanmean(std_prices)) if std_prices else float("nan")
                if mean_prices:
                    joint_platform.append((value, float(np.nanmean(mean_prices)), avg_std))

    if not joint_platform and joint_num_sessions and joint_num_sessions > 0:
        # Recompute joint agent on the fly (legacy behaviour)
        for value, config in sorted(configs_by_value.items()):
            try:
                N_val = int(config.get("n", 2))
            except (TypeError, ValueError):
                N_val = 2
            try:
                m_val = float(config["m"])
                w_val = float(config["w"])
                theta_val = float(config["theta"])
                c_val = float(config["c"])
                lam_val = float(config.get("lambda", config.get("lambda_", 0.1)))
                k_val = int(config.get("k", 15))
                alpha_val = float(config.get("alpha", 0.1))
                beta_val = float(config.get("beta", 4e-5))
                delta_val = float(config.get("delta", 0.95))
            except (KeyError, TypeError, ValueError):
                continue

            common_kw = dict(
                m=m_val, w=w_val, theta=theta_val, c=c_val,
                lambda_=lam_val, k=k_val, memory=1,
                alpha=alpha_val, beta=beta_val, delta=delta_val,
                num_sessions=joint_num_sessions,
                tmax=min(int(config.get("tmax", 200_000)), 500_000),
                tstable=min(int(config.get("tstable", 10_000)), 50_000),
                aprint=False,
                objective_mode="platform_platform",
            )

            if N_val == 2:
                game_joint = LinearDuopolyModel(**common_kw)
                jp = run_joint_platform_agent(game_joint, num_sessions=joint_num_sessions)
            else:
                game_joint = LinearOligopolyModel(n=N_val, **common_kw)
                jp = run_joint_platform_agent_general(game_joint, num_sessions=joint_num_sessions)
            if jp.size > 0:
                # No saved per-session detail in the on-the-fly path -> std unknown.
                joint_platform.append((value, float(np.mean(jp)), float("nan")))

    # ------------------------------------------------------------------
    # Sort all data
    # ------------------------------------------------------------------
    def _sort(pts):
        # Each entry is (value, mean, std); for legacy 2-tuples we pad std=nan.
        normed = [(p[0], p[1], p[2] if len(p) > 2 else float("nan")) for p in pts]
        normed.sort(key=lambda x: x[0])
        return (
            np.array([p[0] for p in normed]),
            np.array([p[1] for p in normed]),
            np.array([p[2] for p in normed]),
        )

    empty3 = (np.array([]), np.array([]), np.array([]))
    xs_self, ys_self, sd_self     = _sort(prices_self)     if prices_self     else empty3
    xs_pl,   ys_pl,   sd_pl       = _sort(prices_platform) if prices_platform else empty3
    xs_joint, ys_joint, sd_joint  = _sort(joint_platform)  if joint_platform  else empty3

    bench_sorted = sorted(benchmarks.items())
    xs_b = np.array([b[0] for b in bench_sorted])
    p_comp_arr = np.array([b[1][0] for b in bench_sorted])
    p_coll_arr = np.array([b[1][1] for b in bench_sorted])
    p_pl_arr = np.array([b[1][2] for b in bench_sorted])

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.8,
        "figure.dpi": 150,
    })

    fig, ax = plt.subplots(figsize=figsize)

    # Simulation lines + optional ±1σ band (across simulation sessions).
    def _plot_line_with_band(xs, ys, sds, color, label):
        if xs.size == 0:
            return
        ax.plot(xs, ys, color=color, linestyle="-", label=label, zorder=5)
        if show_std and np.any(np.isfinite(sds)):
            sds_safe = np.where(np.isfinite(sds), sds, 0.0)
            ax.fill_between(xs, ys - sds_safe, ys + sds_safe,
                            color=color, alpha=std_alpha, linewidth=0, zorder=2)

    _plot_line_with_band(xs_self, ys_self, sd_self,
                         "#1f77b4", "Seller-led (decentralized)")
    _plot_line_with_band(xs_pl, ys_pl, sd_pl,
                         "#ff7f0e", "Platform-led (per-firm agents)")
    _plot_line_with_band(xs_joint, ys_joint, sd_joint,
                         "#9467bd", "Platform-led (joint agent)")

    # Analytical benchmarks — thin, subdued
    if xs_b.size > 0:
        ax.plot(xs_b, p_comp_arr, color="black", linestyle="--",
                linewidth=1.0, alpha=0.6, label=r"Competitive price $p^*$", zorder=3)
        ax.plot(xs_b, p_coll_arr, color="black", linestyle=":",
                linewidth=1.0, alpha=0.6, label=r"Collusive price $p^{\mathrm{col}}$", zorder=3)
        ax.plot(xs_b, p_pl_arr, color="gray", linestyle="-.",
                linewidth=1.0, alpha=0.6, label=r"Platform benchmark $m/(2w)$", zorder=3)

    # Lock axis limits to data range before drawing threshold/shading
    data_xlims = ax.get_xlim()
    data_ylims = ax.get_ylim()

    # Theoretical threshold
    thresholds = []
    if sample_config is not None:
        if threshold_override is not None:
            thresholds = [threshold_override]
        else:
            thresholds = _compute_thresholds_from_config(
                sample_config, param_name, delta_collusion=delta_collusion
            )
        for thresh in thresholds:
            if data_xlims[0] <= thresh <= data_xlims[1]:
                ax.axvline(thresh, color="#d62728", linestyle="--",
                           linewidth=1.2, alpha=0.8, label="Theoretical threshold", zorder=4)

    # Shading for anti/pro-competitive regions
    if thresholds:
        thresh_val = thresholds[0]
        if param_name in ("theta", "m"):
            ax.axvspan(max(thresh_val, data_xlims[0]), data_xlims[1], alpha=0.04, color="#d62728", zorder=1)
            ax.axvspan(data_xlims[0], min(thresh_val, data_xlims[1]), alpha=0.04, color="#2ca02c", zorder=1)
        elif param_name in ("w", "c"):
            ax.axvspan(max(thresh_val, data_xlims[0]), data_xlims[1], alpha=0.04, color="#2ca02c", zorder=1)
            ax.axvspan(data_xlims[0], min(thresh_val, data_xlims[1]), alpha=0.04, color="#d62728", zorder=1)

    ax.set_xlim(data_xlims)
    ax.set_ylim(data_ylims)

    # Labels
    xlabel = _PARAM_LABELS.get(param_name, param_name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Average equilibrium price")
    if show_legend:
        ax.legend(loc="best", framealpha=0.9, edgecolor="0.8")
    ax.grid(True, linestyle="-", linewidth=0.3, alpha=0.4)

    # Remove top/right spines for cleaner look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    if save:
        if output_dir is None:
            output_dir = os.path.join(exp_dir, "paper_figures")
        os.makedirs(output_dir, exist_ok=True)

        pname = _PARAM_FILE.get(param_name, param_name)
        for ext in ("pdf", "png"):
            fig.savefig(
                os.path.join(output_dir, f"price_vs_{pname}.{ext}"),
                dpi=300, bbox_inches="tight",
            )

    if show:
        plt.show()

    return fig


def plot_paper_partial_adoption_figure(
    experiments_root: str,
    experiment_name: str,
    param_name: str,
    save: bool = True,
    show: bool = False,
    figsize: Tuple[float, float] = (5.5, 4.0),
    output_dir: str | None = None,
    show_legend: bool = True,
    show_std: bool = True,
    std_alpha: float = 0.15,
    delta_collusion: float = 0.0,
    threshold_override: float | None = None,
) -> plt.Figure:
    """Paper-quality price figure focused on the partial-adoption case.

    Plots four simulation lines per swept parameter:
        - Seller-led (decentralized): all firms self-price (self_self mode).
        - Platform-led (joint agent): a single platform agent sets all firms'
          prices (platform_joint mode).
        - Delegated firm: under partial adoption (self_platform mode), the
          firm whose price is set by the platform (firm N -- the "last"
          firm; firm 2 in the duopoly case).
        - Non-delegated firm: under partial adoption, the firm(s) that
          continue to self-price (firms 1..N-1; firm 1 in the duopoly
          case). For N > 2 we report the cross-firm average.

    The three analytical benchmarks (competitive, collusive, platform) and
    the dynamic-delta threshold dashed line are drawn for context, just as
    in :func:`plot_paper_figure`.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]

    # ------------------------------------------------------------------
    # Collect data
    # ------------------------------------------------------------------
    prices_self: List[Tuple[float, float, float]] = []         # self_self,    cross-firm mean
    prices_joint: List[Tuple[float, float, float]] = []        # platform_joint, cross-firm mean
    prices_delegated: List[Tuple[float, float, float]] = []    # self_platform, firm N
    prices_nondelegated: List[Tuple[float, float, float]] = [] # self_platform, firms 1..N-1 mean
    benchmarks: Dict[float, Tuple[float, float, float]] = {}
    sample_config: Dict[str, Any] | None = None

    def _per_firm_prices(stats: Dict[str, Any]) -> List[float]:
        out: List[float] = []
        i = 1
        while f"mean_price_p{i}" in stats:
            try:
                out.append(float(stats[f"mean_price_p{i}"]))
            except (TypeError, ValueError):
                out.append(float("nan"))
            i += 1
        return out

    def _per_firm_stds(stats: Dict[str, Any]) -> List[float]:
        out: List[float] = []
        i = 1
        while f"std_price_p{i}" in stats:
            try:
                out.append(float(stats[f"std_price_p{i}"]))
            except (TypeError, ValueError):
                out.append(float("nan"))
            i += 1
        return out

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue
        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        if sample_config is None:
            sample_config = config

        means = _per_firm_prices(stats)
        stds = _per_firm_stds(stats)
        if not means:
            continue

        if mode == "self_self":
            avg = float(np.nanmean(means))
            sd = float(np.nanmean(stds)) if stds else float("nan")
            prices_self.append((value, avg, sd))
        elif mode == "platform_joint":
            avg = float(np.nanmean(means))
            sd = float(np.nanmean(stds)) if stds else float("nan")
            prices_joint.append((value, avg, sd))
        elif mode == "self_platform":
            # In self_platform mode the LAST firm (firm N) maximizes platform
            # revenue and therefore corresponds to the "delegated" firm.
            # Firms 1..N-1 self-price (non-delegated). For N=2 this means
            # delegated = p2, non-delegated = p1.
            delegated = means[-1]
            sd_delegated = stds[-1] if stds else float("nan")
            if len(means) > 1:
                non_delegated_vals = means[:-1]
                non_delegated_sds = stds[:-1] if stds else []
                non_delegated = float(np.nanmean(non_delegated_vals))
                sd_non_delegated = (
                    float(np.nanmean(non_delegated_sds)) if non_delegated_sds else float("nan")
                )
            else:
                non_delegated = float("nan")
                sd_non_delegated = float("nan")
            prices_delegated.append((value, delegated, sd_delegated))
            prices_nondelegated.append((value, non_delegated, sd_non_delegated))

        # Benchmarks for context lines
        try:
            p_comp = float(config.get("p_competitive", np.nan))
            p_coll = float(config.get("p_collusive", np.nan))
            m_val = float(config.get("m", np.nan))
            w_val = float(config.get("w", np.nan))
            p_pl = m_val / (2.0 * w_val) if w_val != 0 else float("nan")
        except (TypeError, ValueError):
            p_comp, p_coll, p_pl = np.nan, np.nan, np.nan

        if value not in benchmarks:
            benchmarks[value] = (p_comp, p_coll, p_pl)

    # ------------------------------------------------------------------
    # Sort
    # ------------------------------------------------------------------
    def _sort(pts):
        normed = [(p[0], p[1], p[2] if len(p) > 2 else float("nan")) for p in pts]
        normed.sort(key=lambda x: x[0])
        return (
            np.array([p[0] for p in normed]),
            np.array([p[1] for p in normed]),
            np.array([p[2] for p in normed]),
        )

    empty3 = (np.array([]), np.array([]), np.array([]))
    xs_self, ys_self, sd_self = _sort(prices_self) if prices_self else empty3
    xs_joint, ys_joint, sd_joint = _sort(prices_joint) if prices_joint else empty3
    xs_dlg, ys_dlg, sd_dlg = _sort(prices_delegated) if prices_delegated else empty3
    xs_nd, ys_nd, sd_nd = _sort(prices_nondelegated) if prices_nondelegated else empty3

    bench_sorted = sorted(benchmarks.items())
    xs_b = np.array([b[0] for b in bench_sorted])
    p_comp_arr = np.array([b[1][0] for b in bench_sorted])
    p_coll_arr = np.array([b[1][1] for b in bench_sorted])
    p_pl_arr = np.array([b[1][2] for b in bench_sorted])

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.8,
        "figure.dpi": 150,
    })

    fig, ax = plt.subplots(figsize=figsize)

    def _plot_line_with_band(
        xs, ys, sds, color, label, linestyle="-",
        alpha=1.0, linewidth=None, zorder=5,
    ):
        if xs.size == 0:
            return
        ax.plot(xs, ys, color=color, linestyle=linestyle, label=label,
                alpha=alpha, linewidth=linewidth, zorder=zorder)
        if show_std and np.any(np.isfinite(sds)):
            sds_safe = np.where(np.isfinite(sds), sds, 0.0)
            ax.fill_between(xs, ys - sds_safe, ys + sds_safe,
                            color=color, alpha=std_alpha * alpha,
                            linewidth=0, zorder=zorder - 3)

    # Reference (full-adoption) regimes drawn in subdued style so the eye
    # focuses on the partial-adoption lines.
    _plot_line_with_band(xs_self, ys_self, sd_self,
                         "#1f77b4", "Seller-led (decentralized)",
                         alpha=0.45, linewidth=1.2, zorder=4)
    _plot_line_with_band(xs_joint, ys_joint, sd_joint,
                         "#9467bd", "Platform-led (joint agent)",
                         alpha=0.45, linewidth=1.2, zorder=4)
    # Partial-adoption lines drawn at full intensity.
    _plot_line_with_band(xs_dlg, ys_dlg, sd_dlg,
                         "#2ca02c", "Delegated firm (partial adoption)",
                         alpha=1.0, linewidth=2.0, zorder=6)
    _plot_line_with_band(xs_nd, ys_nd, sd_nd,
                         "#ff7f0e", "Non-delegated firm (partial adoption)",
                         alpha=1.0, linewidth=2.0, zorder=6)

    # Analytical benchmarks
    if xs_b.size > 0:
        ax.plot(xs_b, p_comp_arr, color="black", linestyle="--",
                linewidth=1.0, alpha=0.6, label=r"Competitive price $p^*$", zorder=3)
        ax.plot(xs_b, p_coll_arr, color="black", linestyle=":",
                linewidth=1.0, alpha=0.6, label=r"Collusive price $p^{\mathrm{col}}$", zorder=3)
        ax.plot(xs_b, p_pl_arr, color="gray", linestyle="-.",
                linewidth=1.0, alpha=0.6, label=r"Platform benchmark $m/(2w)$", zorder=3)

    data_xlims = ax.get_xlim()
    data_ylims = ax.get_ylim()

    # Two theoretical thresholds:
    #   * dynamic  -- evaluated at the supplied delta_collusion (red dashed,
    #                 matches the threshold drawn in the main price figures)
    #   * static   -- evaluated at delta = 0 (black dashed); this is the
    #                 threshold the theory predicts for the partial-adoption
    #                 crossover between the delegated and non-delegated firms.
    thresholds_dynamic: List[float] = []
    thresholds_static: List[float] = []
    if sample_config is not None:
        if threshold_override is not None:
            thresholds_dynamic = [threshold_override]
        else:
            thresholds_dynamic = _compute_thresholds_from_config(
                sample_config, param_name, delta_collusion=delta_collusion
            ) or []
        if abs(delta_collusion) > 1e-12:
            thresholds_static = _compute_thresholds_from_config(
                sample_config, param_name, delta_collusion=0.0
            ) or []

    drew_dynamic_label = False
    for thresh in thresholds_dynamic:
        if data_xlims[0] <= thresh <= data_xlims[1]:
            label = (r"Dynamic threshold ($\delta = "
                     f"{delta_collusion:g}$)") if not drew_dynamic_label else None
            ax.axvline(thresh, color="#d62728", linestyle="--",
                       linewidth=1.2, alpha=0.8, label=label, zorder=4)
            drew_dynamic_label = True

    drew_static_label = False
    for thresh in thresholds_static:
        if data_xlims[0] <= thresh <= data_xlims[1]:
            label = r"Static threshold ($\delta = 0$)" if not drew_static_label else None
            ax.axvline(thresh, color="black", linestyle="--",
                       linewidth=1.2, alpha=0.8, label=label, zorder=4)
            drew_static_label = True

    if thresholds_dynamic:
        thresh_val = thresholds_dynamic[0]
        if param_name in ("theta", "m"):
            ax.axvspan(max(thresh_val, data_xlims[0]), data_xlims[1], alpha=0.04, color="#d62728", zorder=1)
            ax.axvspan(data_xlims[0], min(thresh_val, data_xlims[1]), alpha=0.04, color="#2ca02c", zorder=1)
        elif param_name in ("w", "c"):
            ax.axvspan(max(thresh_val, data_xlims[0]), data_xlims[1], alpha=0.04, color="#2ca02c", zorder=1)
            ax.axvspan(data_xlims[0], min(thresh_val, data_xlims[1]), alpha=0.04, color="#d62728", zorder=1)

    ax.set_xlim(data_xlims)
    ax.set_ylim(data_ylims)

    xlabel = _PARAM_LABELS.get(param_name, param_name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Average equilibrium price")
    if show_legend:
        ax.legend(loc="best", framealpha=0.9, edgecolor="0.8")
    ax.grid(True, linestyle="-", linewidth=0.3, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    if save:
        if output_dir is None:
            output_dir = os.path.join(exp_dir, "paper_figures")
        os.makedirs(output_dir, exist_ok=True)
        pname = _PARAM_FILE.get(param_name, param_name)
        for ext in ("pdf", "png"):
            fig.savefig(
                os.path.join(output_dir, f"partial_adoption_vs_{pname}.{ext}"),
                dpi=300, bbox_inches="tight",
            )

    if show:
        plt.show()

    return fig


def plot_paper_profit_summary(
    experiments_root: str,
    experiment_name: str,
    param_name: str = "theta",
    experiment_name_joint: str | None = None,
    joint_num_sessions: int = 50,
    save: bool = True,
    show: bool = False,
    figsize: Tuple[float, float] = (10.0, 3.8),
    output_dir: str | None = None,
    show_std: bool = True,
    std_alpha: float = 0.15,
    delta_collusion: float = 0.0,
) -> plt.Figure:
    """Compact 1x2 profit summary: seller profit and platform revenue vs param.

    Panel (a): average seller profit under seller-led vs platform-led (joint).
    Panel (b): platform revenue under seller-led vs platform-led (joint).

    The vertical dashed threshold uses the dynamic (repeated-game)
    formula with the supplied `delta_collusion`. Pass 0.0 (default) for
    the static Bertrand threshold.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]

    # ------------------------------------------------------------------
    # Collect data from per-firm experiments
    # ------------------------------------------------------------------
    # Each list stores (value, mean, std). For the platform-revenue lists
    # we don't have a saved std (only `mean_platform_profit` is stored), so
    # we record std=NaN there.
    profit_self: List[Tuple[float, float, float]] = []
    platform_rev_self: List[Tuple[float, float, float]] = []
    profit_platform: List[Tuple[float, float, float]] = []
    platform_rev_platform: List[Tuple[float, float, float]] = []
    joint_profit_inline: List[Tuple[float, float, float]] = []
    joint_plat_rev_inline: List[Tuple[float, float, float]] = []
    configs_by_value: Dict[float, Dict[str, Any]] = {}
    sample_config: Dict[str, Any] | None = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue
        if p_name != param_name:
            continue

        config, stats = _load_run_data(rd)
        if sample_config is None:
            sample_config = config
        configs_by_value.setdefault(value, config)

        # Average seller profit across firms
        mean_profits = []
        std_profits = []
        i = 1
        while f"mean_profit_p{i}" in stats:
            try:
                mean_profits.append(float(stats[f"mean_profit_p{i}"]))
            except (TypeError, ValueError):
                mean_profits.append(float("nan"))
            try:
                std_profits.append(float(stats.get(f"std_profit_p{i}", np.nan)))
            except (TypeError, ValueError):
                std_profits.append(float("nan"))
            i += 1
        avg_profit = float(np.nanmean(mean_profits)) if mean_profits else float("nan")
        avg_profit_std = float(np.nanmean(std_profits)) if std_profits else float("nan")

        # Platform revenue (no saved std for the cross-session variability;
        # we leave the band off for this panel).
        try:
            plat_rev = float(stats.get("mean_platform_profit", np.nan))
        except (TypeError, ValueError):
            plat_rev = float("nan")
        plat_rev_std = float("nan")

        if mode == "self_self":
            profit_self.append((value, avg_profit, avg_profit_std))
            platform_rev_self.append((value, plat_rev, plat_rev_std))
        elif mode == "platform_platform":
            profit_platform.append((value, avg_profit, avg_profit_std))
            platform_rev_platform.append((value, plat_rev, plat_rev_std))
        elif mode == "platform_joint":
            # Saved joint-platform-agent run from the same experiment.
            joint_profit_inline.append((value, avg_profit, avg_profit_std))
            joint_plat_rev_inline.append((value, plat_rev, plat_rev_std))

    # ------------------------------------------------------------------
    # Joint platform agent profits
    # ------------------------------------------------------------------
    # Resolution order (mirrors plot_paper_figure):
    #   1. Saved `platform_joint` cells in the same experiment dir.
    #   2. A separate `experiment_name_joint` directory (legacy).
    #   3. On-the-fly recompute (only if joint_num_sessions > 0; n=2 only).
    joint_profit: List[Tuple[float, float]] = list(joint_profit_inline)
    joint_plat_rev: List[Tuple[float, float]] = list(joint_plat_rev_inline)

    if not joint_profit and experiment_name_joint is not None:
        joint_dir = os.path.join(experiments_root, experiment_name_joint)
        if os.path.exists(joint_dir):
            for rd in os.listdir(joint_dir):
                rd_path = os.path.join(joint_dir, rd)
                if not os.path.isdir(rd_path):
                    continue
                try:
                    p_name, value, mode = _parse_run_dir_name(rd)
                except ValueError:
                    continue
                if p_name != param_name or mode != "platform_platform":
                    continue
                _, stats = _load_run_data(rd_path)
                mean_profits = []
                i = 1
                while f"mean_profit_p{i}" in stats:
                    try:
                        mean_profits.append(float(stats[f"mean_profit_p{i}"]))
                    except (TypeError, ValueError):
                        mean_profits.append(float("nan"))
                    i += 1
                std_profits = []
                i = 1
                while f"std_profit_p{i}" in stats:
                    try:
                        std_profits.append(float(stats[f"std_profit_p{i}"]))
                    except (TypeError, ValueError):
                        std_profits.append(float("nan"))
                    i += 1
                avg_std = float(np.nanmean(std_profits)) if std_profits else float("nan")
                if mean_profits:
                    joint_profit.append((value, float(np.nanmean(mean_profits)), avg_std))
                try:
                    joint_plat_rev.append((value, float(stats.get("mean_platform_profit", np.nan)), float("nan")))
                except (TypeError, ValueError):
                    pass

    if not joint_profit and joint_num_sessions and joint_num_sessions > 0:
        # Recompute joint agent on the fly (legacy fallback; n=2 only)
        for value, config in sorted(configs_by_value.items()):
            try:
                N_val = int(config.get("n", 2))
            except (TypeError, ValueError):
                N_val = 2
            if N_val != 2:
                continue
            try:
                m_val = float(config["m"])
                w_val = float(config["w"])
                theta_val = float(config["theta"])
                c_val = float(config["c"])
                lam_val = float(config.get("lambda", config.get("lambda_", 0.1)))
                k_val = int(config.get("k", 15))
                alpha_val = float(config.get("alpha", 0.1))
                beta_val = float(config.get("beta", 4e-5))
                delta_val = float(config.get("delta", 0.95))
            except (KeyError, TypeError, ValueError):
                continue

            game_joint = LinearDuopolyModel(
                m=m_val, w=w_val, theta=theta_val, c=c_val,
                lambda_=lam_val, k=k_val, memory=1,
                alpha=alpha_val, beta=beta_val, delta=delta_val,
                num_sessions=joint_num_sessions,
                tmax=min(int(config.get("tmax", 200_000)), 500_000),
                tstable=min(int(config.get("tstable", 10_000)), 50_000),
                aprint=False,
                objective_mode="platform_platform",
            )
            jp_result = run_joint_platform_agent(game_joint, num_sessions=joint_num_sessions)
            if jp_result.size > 0:
                # jp_result shape: (num_sessions, 2) — per-session (p1, p2)
                # Compute profit per session, then average
                session_seller_profits = []
                session_plat_revs = []
                for sess_prices in jp_result:
                    p1, p2 = float(sess_prices[0]), float(sess_prices[1])
                    # Normalized demand: q_i = m/N - (w/N)*p_i + (θ/N)*(p_j - p_i)
                    q1 = m_val / N_val - (w_val / N_val) * p1 + (theta_val / N_val) * (p2 - p1)
                    q2 = m_val / N_val - (w_val / N_val) * p2 + (theta_val / N_val) * (p1 - p2)
                    sp1 = q1 * ((1 - lam_val) * p1 - c_val)
                    sp2 = q2 * ((1 - lam_val) * p2 - c_val)
                    session_seller_profits.append((sp1 + sp2) / 2.0)
                    session_plat_revs.append(lam_val * (p1 * q1 + p2 * q2))
                joint_profit.append((value, float(np.mean(session_seller_profits)), float("nan")))
                joint_plat_rev.append((value, float(np.mean(session_plat_revs)), float("nan")))

    # ------------------------------------------------------------------
    # Sort
    # ------------------------------------------------------------------
    def _sort(pts):
        # Each entry is (value, mean, std); legacy 2-tuples are padded.
        normed = [(p[0], p[1], p[2] if len(p) > 2 else float("nan")) for p in pts]
        normed.sort(key=lambda x: x[0])
        return (
            np.array([p[0] for p in normed]),
            np.array([p[1] for p in normed]),
            np.array([p[2] for p in normed]),
        )

    empty3 = (np.array([]), np.array([]), np.array([]))
    xs_self_pr, ys_self_pr, sd_self_pr     = _sort(profit_self)         if profit_self          else empty3
    xs_self_rv, ys_self_rv, sd_self_rv     = _sort(platform_rev_self)   if platform_rev_self    else empty3
    xs_pl_pr,   ys_pl_pr,   sd_pl_pr       = _sort(profit_platform)     if profit_platform      else empty3
    xs_pl_rv,   ys_pl_rv,   sd_pl_rv       = _sort(platform_rev_platform) if platform_rev_platform else empty3
    xs_joint_pr, ys_joint_pr, sd_joint_pr  = _sort(joint_profit)        if joint_profit         else empty3
    xs_joint_rv, ys_joint_rv, sd_joint_rv  = _sort(joint_plat_rev)      if joint_plat_rev       else empty3

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.8,
        "figure.dpi": 150,
    })

    fig, (ax_profit, ax_rev) = plt.subplots(1, 2, figsize=figsize)

    def _plot_panel_with_band(ax, xs, ys, sds, color, label):
        if xs.size == 0:
            return
        ax.plot(xs, ys, color=color, linestyle="-", label=label, zorder=5)
        if show_std and np.any(np.isfinite(sds)):
            sds_safe = np.where(np.isfinite(sds), sds, 0.0)
            ax.fill_between(xs, ys - sds_safe, ys + sds_safe,
                            color=color, alpha=std_alpha, linewidth=0, zorder=2)

    # --- Panel (a): Seller profit ---
    _plot_panel_with_band(ax_profit, xs_self_pr,  ys_self_pr,  sd_self_pr,  "#1f77b4", "Seller-led")
    _plot_panel_with_band(ax_profit, xs_pl_pr,    ys_pl_pr,    sd_pl_pr,    "#ff7f0e", "Platform-led (per-firm agents)")
    _plot_panel_with_band(ax_profit, xs_joint_pr, ys_joint_pr, sd_joint_pr, "#9467bd", "Platform-led (joint agent)")

    # --- Panel (b): Platform revenue ---
    # No saved cross-session std for `mean_platform_profit`, so the band
    # is suppressed for this panel even when show_std is True.
    _plot_panel_with_band(ax_rev, xs_self_rv,  ys_self_rv,  sd_self_rv,  "#1f77b4", "Seller-led")
    _plot_panel_with_band(ax_rev, xs_pl_rv,    ys_pl_rv,    sd_pl_rv,    "#ff7f0e", "Platform-led (per-firm agents)")
    _plot_panel_with_band(ax_rev, xs_joint_rv, ys_joint_rv, sd_joint_rv, "#9467bd", "Platform-led (joint agent)")

    # Threshold and shading on both panels
    if sample_config is not None:
        thresholds = _compute_thresholds_from_config(
            sample_config, param_name, delta_collusion=delta_collusion
        )
        if thresholds:
            for ax in (ax_profit, ax_rev):
                for thresh in thresholds:
                    ax.axvline(thresh, color="#d62728", linestyle="--",
                               linewidth=1.2, alpha=0.8, zorder=4)
                thresh_val = thresholds[0]
                xlims = ax.get_xlim()
                ylims = ax.get_ylim()
                if param_name in ("theta", "m"):
                    ax.axvspan(thresh_val, xlims[1], alpha=0.04, color="#d62728", zorder=1)
                    ax.axvspan(xlims[0], thresh_val, alpha=0.04, color="#2ca02c", zorder=1)
                elif param_name in ("w", "c"):
                    ax.axvspan(thresh_val, xlims[1], alpha=0.04, color="#2ca02c", zorder=1)
                    ax.axvspan(xlims[0], thresh_val, alpha=0.04, color="#d62728", zorder=1)
                ax.set_ylim(ylims)

    # Labels and styling
    xlabel = _PARAM_LABELS.get(param_name, param_name)
    ax_profit.set_xlabel(xlabel)
    ax_profit.set_ylabel("Average seller profit")
    ax_profit.set_title("(a) Seller Profit", fontsize=11, fontweight="normal")
    ax_profit.legend(loc="best", framealpha=0.9, edgecolor="0.8")
    ax_profit.grid(True, linestyle="-", linewidth=0.3, alpha=0.4)
    ax_profit.spines["top"].set_visible(False)
    ax_profit.spines["right"].set_visible(False)

    ax_rev.set_xlabel(xlabel)
    ax_rev.set_ylabel("Platform revenue")
    ax_rev.set_title("(b) Platform Revenue", fontsize=11, fontweight="normal")
    ax_rev.legend(loc="best", framealpha=0.9, edgecolor="0.8")
    ax_rev.grid(True, linestyle="-", linewidth=0.3, alpha=0.4)
    ax_rev.spines["top"].set_visible(False)
    ax_rev.spines["right"].set_visible(False)

    fig.tight_layout()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    if save:
        if output_dir is None:
            output_dir = os.path.join(exp_dir, "paper_figures")
        os.makedirs(output_dir, exist_ok=True)

        pname = _PARAM_FILE.get(param_name, param_name)
        for ext in ("pdf", "png"):
            fig.savefig(
                os.path.join(output_dir, f"profit_summary_vs_{pname}.{ext}"),
                dpi=300, bbox_inches="tight",
            )

    if show:
        plt.show()

    return fig


def save_standalone_legend(
    output_path: str,
    figsize: Tuple[float, float] = (8.0, 0.5),
) -> plt.Figure:
    """Save a standalone legend figure matching plot_paper_figure style."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "legend.fontsize": 9,
        "lines.linewidth": 1.8,
        "figure.dpi": 150,
    })

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()

    # Simulation lines
    ax.plot([], [], color="#1f77b4", linestyle="-", linewidth=1.8,
            label="Seller-led (decentralized)")
    ax.plot([], [], color="#ff7f0e", linestyle="-", linewidth=1.8,
            label="Platform-led (per-firm agents)")
    ax.plot([], [], color="#9467bd", linestyle="-", linewidth=1.8,
            label="Platform-led (joint agent)")
    # Benchmark lines
    ax.plot([], [], color="black", linestyle="--", linewidth=1.0, alpha=0.6,
            label=r"Competitive price $p^*$")
    ax.plot([], [], color="black", linestyle=":", linewidth=1.0, alpha=0.6,
            label=r"Collusive price $p^{\mathrm{col}}$")
    ax.plot([], [], color="gray", linestyle="-.", linewidth=1.0, alpha=0.6,
            label=r"Platform benchmark $m/(2w)$")
    ax.plot([], [], color="#d62728", linestyle="--", linewidth=1.2, alpha=0.8,
            label="Theoretical threshold")

    ax.legend(loc="center", ncol=4, frameon=True, framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        path = output_path.rsplit(".", 1)[0] + f".{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")

    return fig


def save_standalone_partial_adoption_legend(
    output_path: str,
    figsize: Tuple[float, float] = (10.0, 0.7),
) -> plt.Figure:
    """Standalone legend matching plot_paper_partial_adoption_figure style.

    Includes the four simulation lines (seller-led + joint-platform in
    subdued style, delegated + non-delegated in highlighted style), the
    three analytical benchmarks, and both the dynamic and static
    threshold markers.
    """
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "legend.fontsize": 9,
        "lines.linewidth": 1.8,
        "figure.dpi": 150,
    })

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()

    # Reference (full-adoption) regimes -- subdued, matching the in-figure style.
    ax.plot([], [], color="#1f77b4", linestyle="-", linewidth=1.2, alpha=0.45,
            label="Seller-led (decentralized)")
    ax.plot([], [], color="#9467bd", linestyle="-", linewidth=1.2, alpha=0.45,
            label="Platform-led (joint agent)")
    # Partial-adoption lines -- highlighted.
    ax.plot([], [], color="#2ca02c", linestyle="-", linewidth=2.0,
            label="Delegated firm (partial adoption)")
    ax.plot([], [], color="#ff7f0e", linestyle="-", linewidth=2.0,
            label="Non-delegated firm (partial adoption)")
    # Benchmark lines.
    ax.plot([], [], color="black", linestyle="--", linewidth=1.0, alpha=0.6,
            label=r"Competitive price $p^*$")
    ax.plot([], [], color="black", linestyle=":", linewidth=1.0, alpha=0.6,
            label=r"Collusive price $p^{\mathrm{col}}$")
    ax.plot([], [], color="gray", linestyle="-.", linewidth=1.0, alpha=0.6,
            label=r"Platform benchmark $m/(2w)$")
    # Thresholds.
    ax.plot([], [], color="#d62728", linestyle="--", linewidth=1.2, alpha=0.8,
            label=r"Dynamic threshold ($\delta = 0.5$)")
    ax.plot([], [], color="black", linestyle="--", linewidth=1.2, alpha=0.8,
            label=r"Static threshold ($\delta = 0$)")

    ax.legend(loc="center", ncol=3, frameon=True, framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        path = output_path.rsplit(".", 1)[0] + f".{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")

    return fig


# ======================================================================
# Asymmetric duopoly: per-firm price vs lambda
# ======================================================================

def plot_paper_asymmetric_lambda(
    experiments_root: str,
    experiment_name: str,
    save: bool = True,
    show: bool = False,
    figsize: Tuple[float, float] = (10.0, 4.0),
    output_dir: str | None = None,
    minimal: bool = False,
    x_range: Tuple[float, float] | None = None,
    output_basename: str = "asymmetric_price_vs_lambda",
) -> plt.Figure:
    """Paper-quality 2-panel figure for the asymmetric duopoly lambda sweep.

    Panel (a): Firm 1 (high-demand, m_H) prices vs lambda.
    Panel (b): Firm 2 (low-demand, m_L) prices vs lambda.

    By default, each panel shows seller-led simulation, platform-led
    (per-firm) simulation, per-firm analytical benchmarks (competitive,
    collusive, platform), and the two theoretical thresholds
    lambda_1, lambda_2.

    Parameters
    ----------
    minimal : bool, optional (default False)
        If True, suppress the per-firm benchmark lines (competitive,
        collusive, platform) and the lambda_1 / lambda_2 vertical
        thresholds together with the three-region shading. Only the
        seller-led and platform-led simulation lines are drawn.
    x_range : (float, float) | None, optional
        If given, restrict the plotted x-axis (lambda) range to this
        interval. Useful with minimal=True to focus on the crossing
        region.
    output_basename : str, optional
        Base name (without extension) used when ``save=True`` for the
        saved PDF/PNG files. Default ``asymmetric_price_vs_lambda``.
    """

    exp_dir = os.path.join(experiments_root, experiment_name)
    if not os.path.exists(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_dirs = [
        os.path.join(exp_dir, d)
        for d in os.listdir(exp_dir)
        if os.path.isdir(os.path.join(exp_dir, d))
    ]

    # ------------------------------------------------------------------
    # Collect data
    # ------------------------------------------------------------------
    # Per-firm prices keyed by (mode, firm_index)
    prices: Dict[str, List[Tuple[float, float]]] = {
        "self_self_p1": [], "self_self_p2": [],
        "platform_platform_p1": [], "platform_platform_p2": [],
    }
    bench_comp1: List[Tuple[float, float]] = []
    bench_comp2: List[Tuple[float, float]] = []
    bench_coll1: List[Tuple[float, float]] = []
    bench_coll2: List[Tuple[float, float]] = []
    bench_plat1: List[Tuple[float, float]] = []
    bench_plat2: List[Tuple[float, float]] = []
    sample_config: Dict[str, Any] | None = None

    for rd in run_dirs:
        dir_name = os.path.basename(rd)
        try:
            p_name, value, mode = _parse_run_dir_name(dir_name)
        except ValueError:
            continue
        if p_name != "lambda_":
            continue

        config, stats = _load_run_data(rd)
        if sample_config is None:
            sample_config = config

        try:
            p1 = float(stats["mean_price_p1"])
            p2 = float(stats["mean_price_p2"])
        except (KeyError, TypeError, ValueError):
            continue

        if mode == "self_self":
            prices["self_self_p1"].append((value, p1))
            prices["self_self_p2"].append((value, p2))
            # Collect per-firm benchmarks (same for all modes at same lambda)
            try:
                bench_comp1.append((value, float(config["p_competitive_1"])))
                bench_comp2.append((value, float(config["p_competitive_2"])))
                bench_coll1.append((value, float(config["p_collusive_1"])))
                bench_coll2.append((value, float(config["p_collusive_2"])))
                bench_plat1.append((value, float(config["p_platform_1"])))
                bench_plat2.append((value, float(config["p_platform_2"])))
            except (KeyError, TypeError, ValueError):
                pass
        elif mode == "platform_platform":
            prices["platform_platform_p1"].append((value, p1))
            prices["platform_platform_p2"].append((value, p2))

    # ------------------------------------------------------------------
    # Sort
    # ------------------------------------------------------------------
    def _sort(pts):
        pts = sorted(pts, key=lambda x: x[0])
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    xs_ss1, ys_ss1 = _sort(prices["self_self_p1"]) if prices["self_self_p1"] else (np.array([]), np.array([]))
    xs_ss2, ys_ss2 = _sort(prices["self_self_p2"]) if prices["self_self_p2"] else (np.array([]), np.array([]))
    xs_pp1, ys_pp1 = _sort(prices["platform_platform_p1"]) if prices["platform_platform_p1"] else (np.array([]), np.array([]))
    xs_pp2, ys_pp2 = _sort(prices["platform_platform_p2"]) if prices["platform_platform_p2"] else (np.array([]), np.array([]))

    xs_bc1, ys_bc1 = _sort(bench_comp1) if bench_comp1 else (np.array([]), np.array([]))
    xs_bc2, ys_bc2 = _sort(bench_comp2) if bench_comp2 else (np.array([]), np.array([]))
    xs_bl1, ys_bl1 = _sort(bench_coll1) if bench_coll1 else (np.array([]), np.array([]))
    xs_bl2, ys_bl2 = _sort(bench_coll2) if bench_coll2 else (np.array([]), np.array([]))
    xs_bp1, ys_bp1 = _sort(bench_plat1) if bench_plat1 else (np.array([]), np.array([]))
    xs_bp2, ys_bp2 = _sort(bench_plat2) if bench_plat2 else (np.array([]), np.array([]))

    # ------------------------------------------------------------------
    # Thresholds
    # ------------------------------------------------------------------
    thresholds = []
    if sample_config is not None:
        thresholds = _compute_thresholds_from_config(sample_config, "lambda_") or []

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.8,
        "figure.dpi": 150,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    for ax, firm_label, xs_ss, ys_ss, xs_pp, ys_pp, xs_bc, ys_bc, xs_bl, ys_bl, xs_bp, ys_bp, panel in [
        (ax1, r"Firm 1 ($m_H$)", xs_ss1, ys_ss1, xs_pp1, ys_pp1,
         xs_bc1, ys_bc1, xs_bl1, ys_bl1, xs_bp1, ys_bp1, "(a)"),
        (ax2, r"Firm 2 ($m_L$)", xs_ss2, ys_ss2, xs_pp2, ys_pp2,
         xs_bc2, ys_bc2, xs_bl2, ys_bl2, xs_bp2, ys_bp2, "(b)"),
    ]:
        # Analytical benchmarks (suppressed in minimal mode)
        if not minimal:
            if xs_bc.size > 0:
                ax.plot(xs_bc, ys_bc, color="black", linestyle="--",
                        linewidth=1.0, alpha=0.6, label=r"Competitive $p^*_i$", zorder=3)
            if xs_bl.size > 0:
                ax.plot(xs_bl, ys_bl, color="black", linestyle=":",
                        linewidth=1.0, alpha=0.6, label=r"Collusive $p^{\mathrm{col}}_i$", zorder=3)
            if xs_bp.size > 0:
                ax.plot(xs_bp, ys_bp, color="gray", linestyle="-.",
                        linewidth=1.0, alpha=0.6, label=r"Platform $p^{PL}_i$", zorder=3)

        # Simulation lines (filtered to x_range if requested)
        def _filter(xs, ys):
            if x_range is None or xs.size == 0:
                return xs, ys
            mask = (xs >= x_range[0]) & (xs <= x_range[1])
            return xs[mask], ys[mask]

        xs_ss_p, ys_ss_p = _filter(xs_ss, ys_ss)
        xs_pp_p, ys_pp_p = _filter(xs_pp, ys_pp)
        if xs_ss_p.size > 0:
            ax.plot(xs_ss_p, ys_ss_p, color="#1f77b4", linestyle="-",
                    label="Seller-led", zorder=5)
        if xs_pp_p.size > 0:
            ax.plot(xs_pp_p, ys_pp_p, color="#ff7f0e", linestyle="-",
                    label="Platform-led (per-firm)", zorder=5)

        # Thresholds and three-region shading (suppressed in minimal mode)
        if not minimal and len(thresholds) >= 2:
            ax.axvline(thresholds[0], color="#d62728", linestyle="--",
                       linewidth=1.2, alpha=0.8, label=r"$\lambda_1$", zorder=4)
            ax.axvline(thresholds[1], color="#2ca02c", linestyle="--",
                       linewidth=1.2, alpha=0.8, label=r"$\lambda_2$", zorder=4)
            xlims = ax.get_xlim()
            ylims = ax.get_ylim()
            lam1, lam2 = thresholds[0], thresholds[1]
            ax.axvspan(xlims[0], lam1, alpha=0.04, color="#d62728", zorder=1)
            ax.axvspan(lam1, lam2, alpha=0.04, color="#ff7f0e", zorder=1)
            ax.axvspan(lam2, xlims[1], alpha=0.04, color="#2ca02c", zorder=1)
            ax.set_ylim(ylims)

        if x_range is not None:
            ax.set_xlim(x_range)

        ax.set_xlabel(r"Commission rate ($\lambda$)")
        ax.set_ylabel("Equilibrium price")
        ax.set_title(f"{panel} {firm_label}", fontsize=11, fontweight="normal")
        ax.legend(loc="best", framealpha=0.9, edgecolor="0.8")
        ax.grid(True, linestyle="-", linewidth=0.3, alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    if save:
        if output_dir is None:
            output_dir = os.path.join(exp_dir, "paper_figures")
        os.makedirs(output_dir, exist_ok=True)

        for ext in ("pdf", "png"):
            fig.savefig(
                os.path.join(output_dir, f"{output_basename}.{ext}"),
                dpi=300, bbox_inches="tight",
            )

    if show:
        plt.show()

    return fig
