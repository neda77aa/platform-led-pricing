"""Experimental runner for the linear duopoly Q-learning model.

This module is a simplified, duopoly-specific analogue of
`ConvResults_gamma_lambda.py`. It is designed to:

* Run Q-learning for the `LinearDuopolyModel` for a grid of parameter
  values (e.g. sweeping m, w, c, or theta while keeping others fixed).
* Consider **three objective regimes** for each parameter point:
*     1. Seller-led pricing      (objective_mode="self_self")
*     2. Mixed                   (objective_mode="self_platform")
*     3. Platform-led pricing    (objective_mode="platform_platform")
* Save the configuration, per-session summaries, and cycle statistics
  into a directory structure under `../Results/duopoly_experiments`.

The functions here are meant to be called from `main.py`, in particular
from the sweep-style experiments (sweep_m, sweep_w, sweep_c, sweep_theta).
"""

import os
from datetime import datetime
from typing import Iterable, Dict, Any

import numpy as np
import pandas as pd
import multiprocessing as mp
import secrets
import random

from input.init import LinearDuopolyModel, LinearOligopolyModel
from input.qlearning import (
    run_sessions,
    run_joint_platform_agent,
    run_joint_platform_agent_general,
)


class DuopolyExperimentSaver:
    """Helper class to organize saving of duopoly experiments.

    Directory layout:

        ../Results/duopoly_experiments/
            <experiment_name>/
                <param>_<value>_obj_<objective_mode>/
                    config.csv
                    session_summaries.csv
                    cycle_statistics.csv
                    session_details.npz
    """

    DEFAULT_BASE_DIR = "../Results/duopoly_experiments"

    def __init__(self, experiment_name: str, base_dir: str | None = None):
        self.base_dir = base_dir if base_dir is not None else self.DEFAULT_BASE_DIR
        self.experiment_name = experiment_name
        self.experiment_dir = os.path.join(self.base_dir, experiment_name)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(self.experiment_dir, exist_ok=True)

    @staticmethod
    def _format_value_for_dir(value) -> str:
        """Format a swept parameter value for directory naming.

        Backward compatible for floats, but also supports tuple/list/np arrays
        for asymmetric experiments (e.g., m = [mH, mL]).
        """

        # Scalars
        if isinstance(value, (int, float, np.floating, np.integer)):
            return str(float(value))

        # Arrays / sequences
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value, dtype=float).ravel()
            # Compact format: "8-4" rather than "[8. 4.]"
            return "-".join(f"{v:.6g}" for v in arr)

        # Fallback
        return str(value)

    def get_run_dir(self, param_name: str, value: float, objective_mode: str) -> str:
        """Create a directory for a specific (param, value, objective) triple."""
        value_str = self._format_value_for_dir(value)
        run_name = f"{param_name}_{value_str}_obj_{objective_mode}"
        run_dir = os.path.join(self.experiment_dir, run_name)
        os.makedirs(run_dir, exist_ok=True)
        return run_dir

    def run_already_exists(self, param_name: str, value: float, objective_mode: str) -> bool:
        """Check whether results for a given (param, value, objective) already exist.

        We use the presence of `cycle_statistics.csv` in the corresponding
        run directory as the indicator that this configuration has been
        successfully completed before. This convention now holds for
        both the decentralized regimes and the platform_joint regime.
        """

        value_str = self._format_value_for_dir(value)
        run_name = f"{param_name}_{value_str}_obj_{objective_mode}"
        run_dir = os.path.join(self.experiment_dir, run_name)
        stats_path = os.path.join(run_dir, "cycle_statistics.csv")
        return os.path.exists(stats_path)

    # ------------------------------------------------------------------
    # Saving helpers
    # ------------------------------------------------------------------

    def save_experiment_config(
        self,
        game,
        run_dir: str,
        param_name: str,
        value: float,
        objective_mode: str,
    ) -> None:
        """Save experiment configuration and key derived quantities."""

        config = {
            "param_name": param_name,
            # Use a stable string representation so lists/arrays (e.g. m=[mH,mL])
            # are preserved cleanly in CSV.
            "param_value": (
                self._format_value_for_dir(value)
                if isinstance(value, (list, tuple, np.ndarray))
                else value
            ),
            "objective_mode": objective_mode,
            "n": game.n,
            "m": game.m,
            "w": game.w,
            "theta": game.theta,
            "c": game.c,
            "lambda": game.lambda_,
            "k": game.k,
            "memory": game.memory,
            "alpha": game.alpha,
            "beta": game.beta,
            "delta": game.delta,
            "num_sessions": game.num_sessions,
            # Prices from theory
            "p_competitive": game.p_competitive,
            "p_collusive": game.p_collusive,
            "p_platform": getattr(game, "p_platform", np.nan),
        }

        # Asymmetric-seller flags/parameters (optional, backward compatible)
        config["asymmetry_case"] = bool(getattr(game, "asymmetry_case", False))

        # If the game provides per-firm market sizes m_i, store them.
        m_vec = getattr(game, "m_vec", None)
        if m_vec is not None:
            m_arr = np.asarray(m_vec, dtype=float).ravel()
            if m_arr.size == int(getattr(game, "n", len(m_arr))):
                for i in range(m_arr.size):
                    config[f"m_{i + 1}"] = float(m_arr[i])

        # If the game provides per-firm benchmark prices, store them too.
        for name in ("p_competitive_vec", "p_collusive_vec", "p_platform_vec"):
            vec = getattr(game, name, None)
            if vec is None:
                continue
            arr = np.asarray(vec, dtype=float).ravel()
            if arr.size != int(getattr(game, "n", arr.size)):
                continue
            prefix = name.replace("_vec", "")
            for i in range(arr.size):
                config[f"{prefix}_{i + 1}"] = float(arr[i])

        # Per-firm Nash vs cooperative profits based on own-profit objective.
        # Generalised to arbitrary n: store NashProfit_i / CoopProfit_i
        # for all firms i = 1..n so that downstream code (e.g. visualisation)
        # can loop over however many firms exist.
        for i in range(int(getattr(game, "n", 2))):
            config[f"NashProfit_{i + 1}"] = game.NashProfits[i]
            config[f"CoopProfit_{i + 1}"] = game.CoopProfits[i]

        df = pd.DataFrame([config])
        df.to_csv(os.path.join(run_dir, "config.csv"), index=False)

    def save_session_results(self, game: LinearDuopolyModel, run_dir: str) -> None:
        """Save per-session summaries including cycle paths as strings.

        For each firm i and each session s we now store **both**:

        - `cycle_prices_p{i}`       : comma-separated indices into `game.A`.
        - `cycle_prices_level_p{i}` : comma-separated actual price levels,
                                      i.e. `game.A[indices]`.

        This makes it easy to inspect either the discrete indices or the
        actual prices directly from the saved CSV.
        """

        os.makedirs(run_dir, exist_ok=True)

        session_summaries: Dict[str, Any] = {
            "session_id": list(range(game.num_sessions)),
            "converged": game.converged,
            "time_to_convergence": game.time_to_convergence,
            "cycle_length": np.where(game.converged, game.cycle_length, np.nan),
        }

        # Add cycle prices and profits for each player as comma-separated strings
        for i_player in range(game.n):
            player_num = i_player + 1
            prices_list = []
            prices_level_list = []
            profits_list = []
            platform_profits_list = []
            consumer_surplus_list = []

            for i_session in range(game.num_sessions):
                L = game.cycle_length[i_session]
                prices = game.cycle_prices[i_player, :L, i_session]
                profits = game.cycle_profits[i_player, :L, i_session]
                cs = game.cycle_consumer_surplus[:L, i_session]
                platform_profits = game.cycle_platform_profit[:L, i_session]

                # Indices and corresponding actual price levels
                prices_str = ",".join(f"{p:.5g}" for p in prices)
                price_levels = np.asarray(game.A[np.asarray(prices, dtype=int)])
                prices_level_str = ",".join(f"{v:.5g}" for v in price_levels)
                profits_str = ",".join(f"{p:.5g}" for p in profits)
                cs_str = ",".join(f"{v:.5g}" for v in cs)
                platform_profits_str = ",".join(f"{v:.5g}" for v in platform_profits)

                prices_list.append(prices_str)
                prices_level_list.append(prices_level_str)
                profits_list.append(profits_str)
                platform_profits_list.append(platform_profits_str)
                consumer_surplus_list.append(cs_str)

            session_summaries[f"cycle_prices_p{player_num}"] = prices_list
            session_summaries[f"cycle_prices_level_p{player_num}"] = prices_level_list
            session_summaries[f"cycle_profits_p{player_num}"] = profits_list

        session_summaries["cycle_consumer_surplus"] = consumer_surplus_list
        session_summaries["cycle_platform_profit"] = platform_profits_list

        df_summaries = pd.DataFrame(session_summaries)
        df_summaries.to_csv(os.path.join(run_dir, "session_summaries.csv"), index=False)

        # Save full arrays for more detailed analysis if needed
        np.savez_compressed(
            os.path.join(run_dir, "session_details.npz"),
            cycle_states=game.cycle_states,
            cycle_prices=game.cycle_prices,
            cycle_profits=game.cycle_profits,
            cycle_consumer_surplus=game.cycle_consumer_surplus,
            cycle_platform_profit=game.cycle_platform_profit,
            index_strategies=game.index_strategies,
        )

    def save_cycle_statistics(self, game: LinearDuopolyModel, run_dir: str) -> None:
        """Save aggregate statistics across all sessions.

        We focus on mean profits and mean prices per firm, plus cycle
        lengths and convergence information.
        """

        os.makedirs(run_dir, exist_ok=True)

        mean_profits = np.zeros((game.n, game.num_sessions))
        mean_prices = np.zeros((game.n, game.num_sessions))
        mean_consumer_surplus = np.zeros(game.num_sessions)
        mean_platform_profit = np.zeros(game.num_sessions)

        for s in range(game.num_sessions):
            L = game.cycle_length[s]
            if L <= 0:
                continue

            mean_consumer_surplus[s] = np.mean(game.cycle_consumer_surplus[:L, s])
            mean_platform_profit[s] = np.mean(game.cycle_platform_profit[:L, s])

            for i in range(game.n):
                prof_slice = game.cycle_profits[i, :L, s]
                idx_slice = game.cycle_prices[i, :L, s].astype(int)
                price_vals = np.asarray(game.A[idx_slice])

                mean_profits[i, s] = np.mean(prof_slice)
                mean_prices[i, s] = np.mean(price_vals)

        # Aggregate statistics across sessions
        stats = {
            "mean_cycle_length": f"{np.nanmean(game.cycle_length):.5g}",
            "std_cycle_length": f"{np.nanstd(game.cycle_length):.5g}",
            "convergence_rate": f"{np.nanmean(game.converged):.5g}",
            "mean_convergence_time": f"{np.nanmean(game.time_to_convergence):.5g}",
            "mean_consumer_surplus": f"{np.nanmean(mean_consumer_surplus):.5g}",
            "mean_platform_profit": f"{np.nanmean(mean_platform_profit):.5g}",
        }

        for i in range(game.n):
            p = i + 1
            stats.update(
                {
                    f"mean_profit_p{p}": f"{np.nanmean(mean_profits[i]):.5g}",
                    f"std_profit_p{p}": f"{np.nanstd(mean_profits[i]):.5g}",
                    f"mean_price_p{p}": f"{np.nanmean(mean_prices[i]):.5g}",
                    f"std_price_p{p}": f"{np.nanstd(mean_prices[i]):.5g}",
                }
            )

        # ------------------------------------------------------------------
        # Price / profit gains (normalized), to mirror visualization logic
        # ------------------------------------------------------------------
        # These are averages over firms, computed at the run level so they
        # are available directly in cycle_statistics.csv.

        # We need theoretical benchmarks from the game instance.
        # For symmetric runs we use scalar benchmarks; for asymmetric runs
        # we prefer per-firm benchmark vectors if available.
        p_comp = float(game.p_competitive)
        p_coll = float(game.p_collusive)
        nash_profits = np.asarray(game.NashProfits, dtype=float)
        coop_profits = np.asarray(game.CoopProfits, dtype=float)

        # Mean over sessions for each firm
        mean_prices_over_sessions = np.nanmean(mean_prices, axis=1)  # shape (n,)
        mean_profits_over_sessions = np.nanmean(mean_profits, axis=1)  # shape (n,)

        # Price gain per firm:
        #   symmetric:  (mean_price_i - p_comp) / (p_coll - p_comp)
        #   asymmetric: (mean_price_i - p_comp_i) / (p_coll_i - p_comp_i)
        price_gain_avg = np.nan

        p_comp_vec = getattr(game, "p_competitive_vec", None)
        p_coll_vec = getattr(game, "p_collusive_vec", None)
        if p_comp_vec is not None and p_coll_vec is not None:
            p_comp_arr = np.asarray(p_comp_vec, dtype=float).ravel()
            p_coll_arr = np.asarray(p_coll_vec, dtype=float).ravel()
            if p_comp_arr.size == game.n and p_coll_arr.size == game.n:
                denom = p_coll_arr - p_comp_arr
                valid = np.abs(denom) > 1e-12
                gains = np.full_like(mean_prices_over_sessions, np.nan, dtype=float)
                gains[valid] = (mean_prices_over_sessions[valid] - p_comp_arr[valid]) / denom[valid]
                price_gain_avg = float(np.nanmean(gains))
        else:
            denom_price = p_coll - p_comp
            if abs(denom_price) > 1e-12:
                gains_price = (mean_prices_over_sessions - p_comp) / denom_price
                price_gain_avg = float(np.nanmean(gains_price))

        # Profit gain per firm: (mean_profit - NashProfit) / (CoopProfit - NashProfit)
        profit_gain_avg = np.nan
        denom_profit = coop_profits - nash_profits
        valid = np.abs(denom_profit) > 1e-12
        if np.any(valid):
            gains_profit = np.full_like(mean_profits_over_sessions, np.nan, dtype=float)
            gains_profit[valid] = (
                mean_profits_over_sessions[valid] - nash_profits[valid]
            ) / denom_profit[valid]
            profit_gain_avg = float(np.nanmean(gains_profit))

        stats["avg_price_gain"] = f"{price_gain_avg:.5g}" if price_gain_avg == price_gain_avg else "nan"
        stats["avg_profit_gain"] = f"{profit_gain_avg:.5g}" if profit_gain_avg == profit_gain_avg else "nan"

        df_stats = pd.DataFrame([stats])
        df_stats.to_csv(os.path.join(run_dir, "cycle_statistics.csv"), index=False)

    def save_platform_joint_summary(
        self,
        param_name: str,
        value: float,
        run_dir: str,
        game,
        final_prices: np.ndarray,
    ) -> None:
        """Save aggregate statistics for the joint platform agent (any N).

        This creates a `cycle_statistics.csv` file for the platform_joint
        regime that exposes the same columns as the decentralized regimes:

          - `mean_price_p{i}`, `std_price_p{i}`     (i = 1..N)
          - `mean_profit_p{i}`, `std_profit_p{i}`   (i = 1..N)
          - `mean_platform_profit`

        For the joint agent we treat each session's final price vector as
        a one-period "cycle" and aggregate (mean, std) across sessions.
        Profits are derived from the model's demand and own-profit formulas
        (Eq. 2 and Eq. 6 in the paper), evaluated at each session's final
        prices, so the saved profit columns are directly comparable to
        those of the decentralized runs.
        """

        os.makedirs(run_dir, exist_ok=True)

        n = int(getattr(game, "n", 2))
        lam = float(getattr(game, "lambda_", 0.1))
        c_marg = float(getattr(game, "c", 1.0))

        # Containers
        mean_per_firm_price = np.full(n, np.nan)
        std_per_firm_price = np.full(n, np.nan)
        mean_per_firm_profit = np.full(n, np.nan)
        std_per_firm_profit = np.full(n, np.nan)
        mean_platform = float("nan")

        if final_prices.size > 0:
            arr = np.asarray(final_prices, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)

            mean_per_firm_price = np.mean(arr, axis=0)
            std_per_firm_price = np.std(arr, axis=0)

            # Per-session firm profits and platform revenue, evaluated at
            # the same demand system used everywhere else (game.linear_demand).
            n_sessions = arr.shape[0]
            session_firm_profits = np.zeros((n_sessions, n), dtype=float)
            session_platform = np.zeros(n_sessions, dtype=float)
            for s in range(n_sessions):
                p_vec = arr[s, :n]
                q_vec = np.asarray(game.linear_demand(p_vec), dtype=float)
                session_firm_profits[s] = (1.0 - lam) * p_vec * q_vec - c_marg * q_vec
                # Use the model's compute_platform_reward so the asymmetric
                # participation penalty (unclipped demand) flows into the
                # saved joint-cell statistics consistently with training.
                session_platform[s] = float(game.compute_platform_reward(p_vec))

            mean_per_firm_profit = np.nanmean(session_firm_profits, axis=0)
            std_per_firm_profit = np.nanstd(session_firm_profits, axis=0)
            mean_platform = float(np.nanmean(session_platform))

        stats = {
            "mean_cycle_length": 1.0,
            "std_cycle_length": 0.0,
            "convergence_rate": 1.0,
            "mean_convergence_time": 0.0,
            "mean_consumer_surplus": float("nan"),
            "mean_platform_profit": mean_platform,
        }

        for i in range(n):
            p = i + 1
            stats[f"mean_profit_p{p}"] = float(mean_per_firm_profit[i])
            stats[f"std_profit_p{p}"] = float(std_per_firm_profit[i])
            stats[f"mean_price_p{p}"] = float(mean_per_firm_price[i])
            stats[f"std_price_p{p}"] = float(std_per_firm_price[i])

        stats["avg_price_gain"] = float("nan")
        stats["avg_profit_gain"] = float("nan")

        df = pd.DataFrame([stats])
        df.to_csv(os.path.join(run_dir, "cycle_statistics.csv"), index=False)

    def save_platform_joint_session_results(
        self,
        run_dir: str,
        final_prices: np.ndarray,
    ) -> None:
        """Save per-session summaries for the joint platform agent (any N).

        For the joint agent we record, for each session, the final price
        vector (p_1, ..., p_N) chosen by the platform. This is saved as
        `session_summaries.csv` with one row per session and columns
        `final_price_p{i}` for i = 1..N.
        """

        os.makedirs(run_dir, exist_ok=True)

        arr = np.asarray(final_prices, dtype=float)
        if arr.size == 0:
            df = pd.DataFrame({"session_id": []})
            df.to_csv(os.path.join(run_dir, "session_summaries.csv"), index=False)
            return

        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

        num_sessions, n = arr.shape
        cols = {"session_id": list(range(num_sessions))}
        for i in range(n):
            cols[f"final_price_p{i + 1}"] = arr[:, i]

        df = pd.DataFrame(cols)
        df.to_csv(os.path.join(run_dir, "session_summaries.csv"), index=False)


# ---------------------------------------------------------------------------
# High-level runner
# ---------------------------------------------------------------------------


def run_param_experiments(
    param_name: str,
    values: Iterable[float],
    base_params: Dict[str, Any],
    experiment_name: str,
    model_class=LinearDuopolyModel,
    results_root: str | None = None,
) -> None:
    """Run and save experiments for a sweep over one structural parameter.

    For each value in `values`, we run three environments with
    decentralized Q-learning agents plus one environment with a single
    joint platform agent:

        1. Seller-led       : objective_mode="self_self"
        2. Mixed            : objective_mode="self_platform"  (firm 1 self, firm 2 platform)
        3. Platform-led     : objective_mode="platform_platform"
        4. Platform-led joint: objective_mode="platform_joint" (single agent)

    For the first three we save full cycle statistics; for the joint
    agent we save a lightweight summary containing the mean (p1, p2)
    across sessions. All results share the same experiment_name.
    """

    saver = DuopolyExperimentSaver(experiment_name, base_dir=results_root)

    n_firms = int(base_params.get("n", 2))

    objective_modes = [
        "self_self",
        "self_platform",
        "platform_platform",
        "platform_joint",
    ]

    for v in values:
        for objective_mode in objective_modes:
            # Skip runs that already have saved results
            if saver.run_already_exists(param_name, v, objective_mode):
                print(
                    f"[run_param_experiments] Skipping existing run "
                    f"{param_name}={v}, objective_mode={objective_mode} in {experiment_name}"
                )
                continue

            params = base_params.copy()
            # Support both scalar sweeps (v is float) and asymmetric sweeps
            # (v may be a list/tuple/np array), e.g. m=[mH,mL].
            if isinstance(v, (int, float, np.floating, np.integer)):
                params[param_name] = float(v)
            else:
                params[param_name] = v

            if objective_mode == "platform_joint":
                # Single joint platform agent that picks the full price
                # vector. We always use LinearOligopolyModel here so that
                # asymmetry_case=True is honoured (LinearDuopolyModel is
                # symmetric-only and would silently ignore m=[mH,mL]).
                # The 2-firm Q-table helper run_joint_platform_agent only
                # uses generic methods (game.A, game.linear_demand,
                # game.compute_platform_reward) so it works with any
                # 2-firm game.
                joint_params = {k: val for k, val in params.items() if k != "n"}
                game_joint = LinearOligopolyModel(
                    n=n_firms, objective_mode="platform_platform", **joint_params
                )
                n_sessions = int(params.get("num_sessions", base_params.get("num_sessions", 50)))
                if n_firms == 2:
                    final_prices = run_joint_platform_agent(
                        game_joint, num_sessions=n_sessions
                    )
                else:
                    final_prices = run_joint_platform_agent_general(
                        game_joint, num_sessions=n_sessions
                    )

                run_dir = saver.get_run_dir(param_name, v, objective_mode)
                saver.save_experiment_config(
                    game_joint, run_dir, param_name, v, objective_mode
                )
                saver.save_platform_joint_session_results(run_dir, final_prices)
                saver.save_platform_joint_summary(
                    param_name, v, run_dir, game_joint, final_prices
                )
            else:
                # Generic N-firm case: instantiate the requested model
                # class (LinearDuopolyModel for n=2, LinearOligopolyModel
                # for n>=2) and run standard multi-agent Q-learning.
                game = model_class(objective_mode=objective_mode, **params)
                game = run_sessions(game)

                run_dir = saver.get_run_dir(param_name, v, objective_mode)
                saver.save_experiment_config(game, run_dir, param_name, v, objective_mode)
                saver.save_session_results(game, run_dir)
                saver.save_cycle_statistics(game, run_dir)


# ---------------------------------------------------------------------------
# Parallel runner
# ---------------------------------------------------------------------------


def _run_single_param_value(args):
    """Worker function for running one (param, value, objective) combo.

    This is used by `run_param_experiments_parallel`. It creates its own
    LinearDuopolyModel, runs all sessions sequentially via run_sessions,
    and saves results using DuopolyExperimentSaver.
    """

    param_name, value, base_params, experiment_name, objective_mode, model_class, results_root = args

    # Local copy of params for this worker
    params = base_params.copy()
    if isinstance(value, (int, float, np.floating, np.integer)):
        params[param_name] = float(value)
    else:
        params[param_name] = value

    # Unique random seed per worker
    seed = secrets.randbits(32)
    np.random.seed(seed)
    random.seed(seed)

    saver = DuopolyExperimentSaver(experiment_name, base_dir=results_root)

    if objective_mode == "platform_joint":
        # Joint platform agent for arbitrary N. We always use
        # LinearOligopolyModel (n=2 included) so that asymmetry_case=True
        # is honoured -- LinearDuopolyModel is symmetric-only and would
        # silently ignore m=[mH,mL]. The n=2 case still uses the smaller
        # Q-table helper run_joint_platform_agent for speed; that helper
        # only relies on game.A / game.linear_demand /
        # game.compute_platform_reward and works with any 2-firm game.
        n_firms = int(params.get("n", base_params.get("n", 2)))
        joint_params = {k: val for k, val in params.items() if k != "n"}

        game_joint = LinearOligopolyModel(
            n=n_firms, objective_mode="platform_platform", **joint_params
        )
        n_sessions = int(params.get("num_sessions", base_params.get("num_sessions", 50)))
        if n_firms == 2:
            final_prices = run_joint_platform_agent(game_joint, num_sessions=n_sessions)
        else:
            final_prices = run_joint_platform_agent_general(
                game_joint, num_sessions=n_sessions
            )

        run_dir = saver.get_run_dir(param_name, value, objective_mode)
        saver.save_experiment_config(
            game_joint, run_dir, param_name, value, objective_mode
        )
        saver.save_platform_joint_session_results(run_dir, final_prices)
        saver.save_platform_joint_summary(
            param_name, value, run_dir, game_joint, final_prices
        )
    else:
        # Generic N-firm run using the provided model class
        game = model_class(objective_mode=objective_mode, **params)
        game = run_sessions(game)

        run_dir = saver.get_run_dir(param_name, value, objective_mode)
        saver.save_experiment_config(game, run_dir, param_name, value, objective_mode)
        saver.save_session_results(game, run_dir)
        saver.save_cycle_statistics(game, run_dir)

    return run_dir


def run_param_experiments_parallel(
    param_name: str,
    values: Iterable[float],
    base_params: Dict[str, Any],
    experiment_name: str,
    num_processes: int | None = None,
    model_class=LinearDuopolyModel,
    results_root: str | None = None,
) -> None:
    """Parallel version of `run_param_experiments`.

    Parallelization is across (value, objective_mode) pairs: for each
    parameter value and for each of the three objective regimes

        - seller-led      (self_self)
        - mixed           (self_platform)
        - platform-led    (platform_platform)

    we spawn a worker process that constructs its own LinearDuopolyModel,
    runs all sessions for that configuration, and saves results.
    """

    if num_processes is None:
        num_processes = max(1, mp.cpu_count() - 2)

    print(
        f"Starting parallel duopoly experiments for {param_name} "
        f"over {list(values)} with {num_processes} processes"
    )

    saver = DuopolyExperimentSaver(experiment_name, base_dir=results_root)

    # Build argument list: one entry per (value, objective_mode).
    # For generic N-firm runs we only use self_self / self_platform /
    # platform_platform. The experimental platform_joint regime is
    # restricted to the 2-firm LinearDuopolyModel.

    args_list = []
    n_firms = int(base_params.get("n", 2))
    # Joint platform agent now runs for any N (uses run_joint_platform_agent
    # for n=2 and run_joint_platform_agent_general for n>=3), with the same
    # number of sessions as the decentralized regimes.
    objective_modes = [
        "self_self",
        "self_platform",
        "platform_platform",
        "platform_joint",
    ]

    for v in values:
        for objective_mode in objective_modes:
            if saver.run_already_exists(param_name, v, objective_mode):
                print(
                    f"[run_param_experiments_parallel] Skipping existing run "
                    f"{param_name}={v}, objective_mode={objective_mode} in {experiment_name}"
                )
                continue
            # Keep scalar values as float; allow asymmetric values as sequences.
            if isinstance(v, (int, float, np.floating, np.integer)):
                v_arg = float(v)
            else:
                v_arg = v
            args_list.append((param_name, v_arg, base_params, experiment_name, objective_mode, model_class, results_root))

    if not args_list:
        print("No new runs to execute; all requested configurations already exist.")
        return

    with mp.Pool(processes=num_processes) as pool:
        run_dirs = pool.map(_run_single_param_value, args_list)

    print("Completed parallel experiments. Results in:")
    for d in run_dirs:
        print("  ", d)
