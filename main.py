"""Main script for linear oligopoly Q-learning experiments.

This version is tailored to the duopoly paper you shared, but all
experiments are now implemented using `LinearOligopolyModel` with an
arbitrary number of firms n (with the duopoly as the special case n=2).

In particular:

* `trial_test` always uses `LinearOligopolyModel` with n set via the
  `--n` flag (default n=2).
* The sweep experiments (sweep_m, sweep_w, sweep_c, sweep_theta) run
  Q-learning for `LinearOligopolyModel` with arbitrary n and compare
  seller-led vs platform-led objectives.
* For any n ≥ 2, you can optionally save results using
  `ConvResults_duopoly`, which now supports the generalized
  `LinearOligopolyModel` while keeping the original duopoly-style
  directory structure and CSV formats for backward compatibility.

Available experiment modes (via `Desired_Experiment` in the code or the
`--experiment` CLI flag):

* "trial_test" : quick sanity check that the environment and Q-learning run.
* "sweep_m"    : vary market size m.
* "sweep_w"    : vary substitution with outside option w.
* "sweep_c"    : vary marginal cost c.
* "sweep_theta": vary within-platform substitution θ.
* "sweep_delta_m": asymmetric duopoly sweep over Δ = mH - mL holding m̄ fixed.

For each parameter value, we run three environments:

1. Seller-led pricing      (objective_mode="self_self")
2. Mixed                   (objective_mode="self_platform")
3. Platform-led pricing    (objective_mode="platform_platform", both firms maximize Π_PL)

and we compute average equilibrium prices from the post-convergence cycles.

You can control experiment choice, saving, and logging either by editing
this file or by passing command-line flags. This keeps the core logic
simple while allowing flexible experimentation from the terminal.
"""

import argparse
import os
import numpy as np
import pandas as pd
from multiprocessing import freeze_support
from typing import Optional

from input.init import LinearOligopolyModel
from input.qlearning import run_sessions
from input.ConvResults_duopoly import (
    run_param_experiments,
    run_param_experiments_parallel,
    DuopolyExperimentSaver,
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def compute_average_cycle_prices(game):
    """Compute average equilibrium prices for each firm across sessions.

    We use the prices observed in the detected post-convergence cycles:

        cycle_prices[i, t, s] = price index (in A) of firm i at period t, session s.

    For each session s, we average prices over the cycle length, convert
    indices to actual prices via game.A, then average across sessions.
    """
    avg_prices = []
    for i in range(game.n):
        per_session = []
        for s in range(game.num_sessions):
            L = int(game.cycle_length[s])
            if L <= 0:
                continue
            idxs = game.cycle_prices[i, :L, s].astype(int)
            if idxs.size == 0:
                continue
            per_session.append(np.mean(game.A[idxs]))
        if per_session:
            avg_prices.append(float(np.mean(per_session)))
        else:
            avg_prices.append(float("nan"))
    return np.array(avg_prices)


def classify_regime(m, w, theta, c, lambda_, N: int = 2):
    """Classify regime using the proposition's analytical threshold.

    Proposition (generalized to N sellers):

        Let
            LHS = m / (2 w)
            RHS = (c / (1 - λ)) * [ θ (N-1) / (w + θ (N-1)) ].

        - anti-competitive: p^PL > p^SL > p^SL_0  iff LHS > RHS
        - pro-competitive : p^PL < p^SL < p^SL_0  iff LHS < RHS
        - no effect       : equality.
    """
    lhs = m / (2.0 * w)
    if N <= 1:
        rhs = float("nan")
    else:
        rhs = (c / (1.0 - lambda_)) * (theta * (N - 1)) / (w + theta * (N - 1))

    eps = 1e-8
    if lhs > rhs + eps:
        return "anti-competitive", lhs, rhs
    if lhs < rhs - eps:
        return "pro-competitive", lhs, rhs
    return "no-effect", lhs, rhs


def run_trial_test(base_params, n_firms: int = 2):
    """Simple sanity-check run with fixed parameters for N firms.

    Uses seller-led pricing (objective_mode="self_self") and runs a small
    number of sessions to verify that the code executes and converges.

    This always uses LinearOligopolyModel with n = n_firms (including n=2),
    so the duopoly case is just the special N=2 instance of the generalized
    model.
    """
    print("Running trial_test with parameters:")
    for k, v in base_params.items():
        print(f"  {k} = {v}")

    params = base_params.copy()
    params["n"] = int(n_firms)
    game = LinearOligopolyModel(objective_mode="self_self", **params)

    print(f"Number of firms (n): {game.n}")
    game = run_sessions(game)

    avg_prices = compute_average_cycle_prices(game)
    print("\nTrial test completed.")
    print("Average equilibrium prices (seller-led, self_self):", avg_prices)


def _load_avg_prices_from_saved(
    param_name: str,
    value: float,
    experiment_name: str,
    objective_mode: str,
    results_root: str = "../Results/duopoly_experiments",
):
    """Load mean prices per firm from an existing cycle_statistics.csv if present.

    Returns
    -------
    np.ndarray | None
        Array of mean prices per firm, or None if no saved stats are found.
    """

    run_dir = os.path.join(
        results_root,
        experiment_name,
        f"{param_name}_{value}_obj_{objective_mode}",
    )
    stats_path = os.path.join(run_dir, "cycle_statistics.csv")
    if not os.path.exists(stats_path):
        return None

    try:
        df = pd.read_csv(stats_path)
    except Exception:
        return None
    if df.empty:
        return None
    row = df.iloc[0].to_dict()

    means = []
    i = 1
    while f"mean_price_p{i}" in row:
        try:
            means.append(float(row[f"mean_price_p{i}"]))
        except (TypeError, ValueError):
            pass
        i += 1

    if not means:
        return None
    return np.array(means, dtype=float)


def run_param_sweep(param_name, values, base_params,
                     objective_seller="self_self",
                     objective_platform="platform_platform",
                     experiment_name: Optional[str] = None,
                     use_saved_if_available: bool = False,
                     n_firms: int = 2):
    """Sweep one structural parameter and compare seller-led vs platform-led.

    Parameters
    ----------
    param_name : str
        One of 'm', 'w', 'c', 'theta'.
    values : iterable of floats
        Values to try for the chosen parameter.
    base_params : dict
        Baseline parameters for the oligopoly model; this dict is copied and
        only `param_name` is overwritten when sweeping.
    objective_seller : str
        Objective mode for seller-led case (default 'self_self').
    objective_platform : str
        Objective mode for platform-led case (default 'platform_platform').
    """
    print(f"\n=== Sweeping {param_name} over {list(values)} ===")
    results = []

    for v in values:
        params = base_params.copy()
        params[param_name] = float(v)

        # For regime classification we use a scalar market size.
        # If m is a vector (asymmetry_case=True), use its cross-firm average.
        m_for_regime = params.get("m", np.nan)
        try:
            if isinstance(m_for_regime, (list, tuple, np.ndarray)):
                m_for_regime = float(np.mean(np.asarray(m_for_regime, dtype=float)))
            else:
                m_for_regime = float(m_for_regime)
        except Exception:
            m_for_regime = float("nan")

        regime, lhs, rhs = classify_regime(
            m=m_for_regime,
            w=params["w"],
            theta=params["theta"],
            c=params["c"],
            lambda_=params["lambda_"],
            N=int(n_firms),
        )

        # Optionally load from existing results instead of re-simulating
        avg_sl = None
        avg_pl = None

        if use_saved_if_available and experiment_name is not None and n_firms == 2:
            avg_sl = _load_avg_prices_from_saved(
                param_name=param_name,
                value=v,
                experiment_name=experiment_name,
                objective_mode=objective_seller,
            )
            avg_pl = _load_avg_prices_from_saved(
                param_name=param_name,
                value=v,
                experiment_name=experiment_name,
                objective_mode=objective_platform,
            )

        # Seller-led pricing: each firm maximizes own profit
        if avg_sl is None:
            params_sl = params.copy()
            params_sl["n"] = int(n_firms)
            game_sl = LinearOligopolyModel(objective_mode=objective_seller, **params_sl)
            game_sl = run_sessions(game_sl)
            avg_sl = compute_average_cycle_prices(game_sl)

        # Platform-led pricing: both firms maximize platform profit Π_PL
        if avg_pl is None:
            params_pl = params.copy()
            params_pl["n"] = int(n_firms)
            game_pl = LinearOligopolyModel(objective_mode=objective_platform, **params_pl)
            game_pl = run_sessions(game_pl)
            avg_pl = compute_average_cycle_prices(game_pl)

        print(
            f"{param_name} = {v:.4g} | regime = {regime} (LHS={lhs:.3g}, RHS={rhs:.3g})\n"
            f"  avg prices seller-led       (self_self)        : {avg_sl}\n"
            f"  avg prices platform-led    (platform_platform): {avg_pl}\n"
        )

        results.append({
            "param": param_name,
            "value": float(v),
            "regime": regime,
            "lhs": lhs,
            "rhs": rhs,
            "avg_prices_seller": avg_sl,
            "avg_prices_platform": avg_pl,
        })

    return results


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args():
    """Parse command-line arguments for experiment control.

    All options are optional; if omitted, we fall back to the defaults
    defined in the __main__ block.
    """

    parser = argparse.ArgumentParser(
        description="Linear oligopoly Q-learning experiments (duopoly is n=2)",
    )

    parser.add_argument(
        "--experiment",
        "-e",
        choices=["trial_test", "sweep_m", "sweep_w", "sweep_c", "sweep_theta", "sweep_lambda", "sweep_delta_m", "sweep_mH_fixed_delta"],
        help="Which experiment to run (overrides Desired_Experiment in code)",
    )

    # ------------------------------
    # Asymmetric-duopoly controls
    # ------------------------------
    parser.add_argument(
        "--asymmetry-case",
        action="store_true",
        help=(
            "Enable asymmetric-seller case (currently supported for n=2) by "
            "passing m as a vector [mH, mL] into LinearOligopolyModel."
        ),
    )

    parser.add_argument(
        "--mbar",
        type=float,
        help=(
            "Average market size m̄ used in sweep_delta_m. "
            "If omitted, uses the baseline m0 computed in main.py."
        ),
    )

    parser.add_argument(
        "--delta-m",
        type=float,
        default=0.0,
        help=(
            "Asymmetry level Δ = mH - mL used when --asymmetry-case is set for "
            "non-delta sweeps (sweep_w / sweep_c / sweep_theta / sweep_m) and trial_test."
        ),
    )

    parser.add_argument(
        "--delta-m-min",
        type=float,
        default=0.0,
        help="Minimum Δ = mH - mL for sweep_delta_m.",
    )

    parser.add_argument(
        "--delta-m-max",
        type=float,
        default=0.0,
        help=(
            "Maximum Δ = mH - mL for sweep_delta_m. "
            "If 0 (default), we use m̄ as a conservative upper bound."
        ),
    )

    parser.add_argument(
        "--delta-m-points",
        type=int,
        default=10,
        help="# of Δ grid points for sweep_delta_m.",
    )

    parser.add_argument(
        "--mH-min",
        type=float,
        default=0.0,
        help="Minimum mH for sweep_mH_fixed_delta.",
    )

    parser.add_argument(
        "--mH-max",
        type=float,
        default=10.0,
        help="Maximum mH for sweep_mH_fixed_delta.",
    )

    parser.add_argument(
        "--mH-points",
        type=int,
        default=10,
        help="# of grid points for sweep_mH_fixed_delta.",
    )

    # ------------------------------
    # Optional runtime overrides (handy for quick tests)
    # ------------------------------
    parser.add_argument("--num-sessions", type=int, help="Override base num_sessions")
    parser.add_argument("--tmax", type=int, help="Override base tmax")
    parser.add_argument("--tstable", type=int, help="Override base tstable")
    parser.add_argument("--k", type=int, help="Override price grid size k")
    parser.add_argument("--alpha", type=float, help="Override Q-learning learning rate alpha")
    parser.add_argument("--beta", type=float, help="Override exploration-decay rate beta")
    parser.add_argument("--delta", type=float, help="Override Q-learning discount factor delta")

    parser.add_argument(
        "--lambda-min",
        type=float,
        default=0.0,
        help="Minimum lambda for sweep_lambda.",
    )

    parser.add_argument(
        "--lambda-max",
        type=float,
        default=0.6,
        help="Maximum lambda for sweep_lambda.",
    )

    parser.add_argument(
        "--lambda-points",
        type=int,
        default=20,
        help="# of grid points for sweep_lambda.",
    )

    parser.add_argument(
        "--experiment-name",
        "-n",
        help=(
            "Optional custom name for this run. "
            "If provided together with --save-results, results will be saved "
            "under ../Results/duopoly_experiments/<experiment_name> instead "
            "of the default sweep_*_baseline1."
        ),
    )

    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save full experiment results using ConvResults_duopoly",
    )

    parser.add_argument(
        "--results-root",
        type=str,
        default=None,
        help=(
            "Override the directory under which all experiment subfolders "
            "are written. Defaults to ../Results/duopoly_experiments."
        ),
    )

    parser.add_argument(
        "--parallel-save",
        action="store_true",
        help="If saving, use the parallel runner instead of sequential",
    )

    parser.add_argument(
        "--with-sweep-preview",
        action="store_true",
        help=(
            "If set, run the quick in-memory run_param_sweep console preview "
            "before saving full experiment results. By default this preview "
            "is skipped and only the saving runs."
        ),
    )

    parser.add_argument(
        "--aprint",
        action="store_true",
        help="Enable per-session Q-learning logging (overrides base_params['aprint'])",
    )

    parser.add_argument(
        "--n",
        type=int,
        default=2,
        help=(
            "Number of firms. All experiments (trial_test and sweeps) use "
            "LinearOligopolyModel with this n. For any n≥2, you may also use "
            "--save-results to invoke ConvResults_duopoly, which now supports "
            "the generalized N-firm model while keeping the original duopoly "
            "directory structure and CSV schema."
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    freeze_support()

    args = parse_args()

    # Choose which experiment to run:
    # 'trial_test', 'sweep_m', 'sweep_w', 'sweep_c', 'sweep_theta'
    Desired_Experiment = args.experiment or "trial_test"

    # Baseline parameters (you can adjust these as needed)
    aprint_flag = args.aprint  # True if flag passed, False otherwise
    num_firms = int(getattr(args, "n", 2) or 2)

    # We define the baseline market size m so that the platform-led price
    # m/(2w) equals the midpoint between the competitive and collusive
    # prices, holding (c, w, theta, lambda) fixed. Analytically this
    # condition implies
    #
    #     m* = c * w * (3*theta + 4*w) / (theta * (1 - lambda)).
    #
    # We first choose baseline values for (c, w, theta, lambda_), then
    # compute m_baseline from this formula.

    c0 = 1.0
    w0 = 0.5
    theta0 = 0.5
    lambda0 = 0.1   # matches the baseline used in the original saved sweeps

    m0 = c0 * w0 * (3.0 * theta0 * (num_firms - 1) + 4.0 * w0) / (theta0 * (num_firms - 1) * (1.0 - lambda0))
    print(f"Baseline market size m0 computed as: {m0:.4g}")
    
    base_params = dict(
        m=m0,
        w=w0,
        theta=theta0,
        c=c0,
        lambda_=lambda0,      # platform share λ
        k=15,
        memory=1,
        alpha=0.1,
        beta=0.1 / 2500,
        delta=0.95,
        num_sessions=100,
        aprint=aprint_flag,   # default False unless --aprint flag is passed
    )

    # --------------------------------------------------------------
    # Optional: enable asymmetric sellers (mH != mL) for any sweep.
    # --------------------------------------------------------------
    # For experiments other than sweep_delta_m (which already constructs
    # m=[mH,mL] per point), we interpret --asymmetry-case as: keep a fixed
    # asymmetry Δ=mH-mL (from --delta-m) and a fixed average m̄ (from --mbar
    # or baseline m0), and sweep the chosen parameter (w/c/theta/m) holding
    # that asymmetric m-vector fixed.
    if args.asymmetry_case and Desired_Experiment != "sweep_delta_m":
        if num_firms != 2:
            raise ValueError("--asymmetry-case currently supported only for n=2.")

        mbar_fixed = float(args.mbar) if args.mbar is not None else float(base_params["m"])
        d_fixed = float(getattr(args, "delta_m", 0.0) or 0.0)
        m_h = mbar_fixed + 0.5 * d_fixed
        m_l = max(0.0, mbar_fixed - 0.5 * d_fixed)

        base_params["m"] = [float(m_h), float(m_l)]
        base_params["asymmetry_case"] = True

    # Apply optional CLI overrides for quick experimentation
    if args.num_sessions is not None:
        base_params["num_sessions"] = int(args.num_sessions)
    if args.tmax is not None:
        base_params["tmax"] = int(args.tmax)
    if args.tstable is not None:
        base_params["tstable"] = int(args.tstable)
    if args.k is not None:
        base_params["k"] = int(args.k)
    if args.alpha is not None:
        base_params["alpha"] = float(args.alpha)
    if args.beta is not None:
        base_params["beta"] = float(args.beta)
    if args.delta is not None:
        base_params["delta"] = float(args.delta)

    # Controls for saving full experiment results using ConvResults_duopoly
    SAVE_RESULTS = args.save_results
    USE_PARALLEL_SAVE = args.parallel_save
    CUSTOM_EXPERIMENT_NAME = args.experiment_name
    USE_SWEEP_PREVIEW = args.with_sweep_preview
    RESULTS_ROOT = args.results_root

    if Desired_Experiment == "trial_test":
        # For n_firms = 2, this uses LinearDuopolyModel; for n_firms != 2,
        # it uses LinearOligopolyModel with n = n_firms.
        run_trial_test(base_params, n_firms=num_firms)

    elif Desired_Experiment == "sweep_m":
        # Sweep m around the analytical baseline m0 where m/(2w) equals
        # the midpoint between competitive and collusive prices.
        # We start the sweep at 0.3*m0 so the threshold m^dagger sits
        # well inside the swept range for both N=2 and N=3.
        m_values = np.linspace(0.3 * base_params["m"], 2.0 * base_params["m"], 20)
        exp_name = CUSTOM_EXPERIMENT_NAME or "sweep_m_midpoint_baseline"
        # Optional quick console preview; controlled by --with-sweep-preview
        if USE_SWEEP_PREVIEW:
            run_param_sweep(
                "m",
                m_values,
                base_params,
                experiment_name=exp_name,
                use_saved_if_available=SAVE_RESULTS,
                n_firms=num_firms,
            )

        if SAVE_RESULTS:
            # For n_firms == 2 we recover the original duopoly behaviour;
            # for n_firms > 2 we use the generalized LinearOligopolyModel
            # but keep the same directory structure and CSV schema.
            model_class = LinearOligopolyModel
            if USE_PARALLEL_SAVE:
                run_param_experiments_parallel(
                    param_name="m",
                    values=m_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )
            else:
                run_param_experiments(
                    param_name="m",
                    values=m_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )

    elif Desired_Experiment == "sweep_w":
        # Sweep w in a band around its baseline value w0.
        w_values = np.linspace(0.5 * base_params["w"], 2.0 * base_params["w"], 20)
        exp_name = CUSTOM_EXPERIMENT_NAME or "sweep_w_midpoint_baseline"
        if USE_SWEEP_PREVIEW:
            run_param_sweep(
                "w",
                w_values,
                base_params,
                experiment_name=exp_name,
                use_saved_if_available=SAVE_RESULTS,
                n_firms=num_firms,
            )

        if SAVE_RESULTS:
            model_class = LinearOligopolyModel
            if USE_PARALLEL_SAVE:
                run_param_experiments_parallel(
                    param_name="w",
                    values=w_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )
            else:
                run_param_experiments(
                    param_name="w",
                    values=w_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )

    elif Desired_Experiment == "sweep_c":
        # Sweep c in a band around its baseline value c0.
        c_values = np.linspace(0.5 * base_params["c"], 2.0 * base_params["c"], 20)
        exp_name = CUSTOM_EXPERIMENT_NAME or "sweep_c_midpoint_baseline"
        if USE_SWEEP_PREVIEW:
            run_param_sweep(
                "c",
                c_values,
                base_params,
                experiment_name=exp_name,
                use_saved_if_available=SAVE_RESULTS,
                n_firms=num_firms,
            )

        if SAVE_RESULTS:
            model_class = LinearOligopolyModel
            if USE_PARALLEL_SAVE:
                run_param_experiments_parallel(
                    param_name="c",
                    values=c_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )
            else:
                run_param_experiments(
                    param_name="c",
                    values=c_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )

    elif Desired_Experiment == "sweep_theta":
        # Sweep theta in a band around its baseline value theta0.
        # The lower bound is reduced to 0.2*theta0 so that the threshold
        # theta^dagger (~0.17 for N=2, ~0.14 for N=3 at lambda=0.1) is
        # inside the swept range and the vertical threshold line shows.
        theta_values = np.linspace(0.2 * base_params["theta"], 2.0 * base_params["theta"], 20)
        exp_name = CUSTOM_EXPERIMENT_NAME or "sweep_theta_midpoint_baseline"
        if USE_SWEEP_PREVIEW:
            run_param_sweep(
                "theta",
                theta_values,
                base_params,
                experiment_name=exp_name,
                use_saved_if_available=SAVE_RESULTS,
                n_firms=num_firms,
            )

        if SAVE_RESULTS:
            model_class = LinearOligopolyModel
            if USE_PARALLEL_SAVE:
                run_param_experiments_parallel(
                    param_name="theta",
                    values=theta_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )
            else:
                run_param_experiments(
                    param_name="theta",
                    values=theta_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )

    elif Desired_Experiment == "sweep_lambda":
        # Sweep lambda from a min to max value to capture thresholds.
        # Default behavior overridden via CLI for finer control.
        l_min = float(getattr(args, "lambda_min", 0.0) or 0.0)
        l_max = float(getattr(args, "lambda_max", 0.6) or 0.6)
        l_pts = int(getattr(args, "lambda_points", 20) or 20)
        
        lambda_values = np.linspace(l_min, l_max, l_pts)
        exp_name = CUSTOM_EXPERIMENT_NAME or "sweep_lambda_asymmetric"
        if USE_SWEEP_PREVIEW:
            run_param_sweep(
                "lambda_",
                lambda_values,
                base_params,
                experiment_name=exp_name,
                use_saved_if_available=SAVE_RESULTS,
                n_firms=num_firms,
            )

        if SAVE_RESULTS:
            model_class = LinearOligopolyModel
            if USE_PARALLEL_SAVE:
                run_param_experiments_parallel(
                    param_name="lambda_",
                    values=lambda_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )
            else:
                run_param_experiments(
                    param_name="lambda_",
                    values=lambda_values,
                    base_params={**base_params, "n": num_firms},
                    experiment_name=exp_name,
                    model_class=model_class,
                    results_root=RESULTS_ROOT,
                )

    elif Desired_Experiment == "sweep_delta_m":
        # Asymmetric duopoly: sweep Δ = mH - mL holding average m̄ fixed.
        if num_firms != 2:
            raise ValueError("sweep_delta_m currently supports only n=2.")

        mbar = float(args.mbar) if args.mbar is not None else float(base_params["m"])
        dmin = float(args.delta_m_min)
        dmax = float(args.delta_m_max) if float(args.delta_m_max) > 0 else float(mbar)
        npts = int(args.delta_m_points)

        delta_values = np.linspace(dmin, dmax, npts)
        exp_name = CUSTOM_EXPERIMENT_NAME or "sweep_delta_m_asymmetric"

        def _m_vec_from_delta(delta_m: float):
            m_h = mbar + 0.5 * delta_m
            m_l = mbar - 0.5 * delta_m
            # Avoid negative market sizes
            m_l = max(0.0, m_l)
            return [float(m_h), float(m_l)]

        if USE_SWEEP_PREVIEW:
            print(f"\n=== Asymmetric sweep over Δ=mH-mL (m̄={mbar:.5g}) ===")
            for d in delta_values:
                m_vec = _m_vec_from_delta(float(d))
                params = {**base_params, "n": 2, "asymmetry_case": True, "m": m_vec}

                game_sl = LinearOligopolyModel(objective_mode="self_self", **params)
                game_sl = run_sessions(game_sl)
                avg_sl = compute_average_cycle_prices(game_sl)

                game_pl = LinearOligopolyModel(objective_mode="platform_platform", **params)
                game_pl = run_sessions(game_pl)
                avg_pl = compute_average_cycle_prices(game_pl)

                print(
                    f"Δ={d:.4g} (mH={m_vec[0]:.4g}, mL={m_vec[1]:.4g})\n"
                    f"  avg prices seller-led    : {avg_sl}\n"
                    f"  avg prices platform-led  : {avg_pl}\n"
                )

        if SAVE_RESULTS:
            saver = DuopolyExperimentSaver(exp_name)
            for d in delta_values:
                m_vec = _m_vec_from_delta(float(d))
                params = {**base_params, "n": 2, "asymmetry_case": True, "m": m_vec}

                for objective_mode in ["self_self", "self_platform", "platform_platform"]:
                    if saver.run_already_exists("delta_m", d, objective_mode):
                        print(
                            f"[sweep_delta_m] Skipping existing run Δ={d}, objective_mode={objective_mode} in {exp_name}"
                        )
                        continue

                    game = LinearOligopolyModel(objective_mode=objective_mode, **params)
                    game = run_sessions(game)

                    run_dir = saver.get_run_dir("delta_m", d, objective_mode)
                    saver.save_experiment_config(game, run_dir, "delta_m", d, objective_mode)
                    saver.save_session_results(game, run_dir)
                    saver.save_cycle_statistics(game, run_dir)

    elif Desired_Experiment == "sweep_mH_fixed_delta":
        # Asymmetric duopoly: sweep larger market size mH holding gap Δ = mH - mL fixed.
        if num_firms != 2:
            raise ValueError("sweep_mH_fixed_delta currently supports only n=2.")

        d_fixed = float(getattr(args, "delta_m", 1.0) or 1.0)
        # Prevent minimum mH from being less than delta_m to avoid negative mL
        mH_min = max(float(args.mH_min), d_fixed)
        mH_max = float(args.mH_max)
        npts = int(args.mH_points)

        mH_values = np.linspace(mH_min, mH_max, npts)
        exp_name = CUSTOM_EXPERIMENT_NAME or "sweep_mH_fixed_delta_asymmetric"

        def _m_vec_from_mH(m_h: float):
            m_l = m_h - d_fixed
            # Failsafe avoid negative market sizes
            m_l = max(0.0, m_l)
            return [float(m_h), float(m_l)]

        if USE_SWEEP_PREVIEW:
            print(f"\n=== Asymmetric sweep over mH (fixed Δ={d_fixed:.5g}) ===")
            for mh in mH_values:
                m_vec = _m_vec_from_mH(float(mh))
                params = {**base_params, "n": 2, "asymmetry_case": True, "m": m_vec}

                game_sl = LinearOligopolyModel(objective_mode="self_self", **params)
                game_sl = run_sessions(game_sl)
                avg_sl = compute_average_cycle_prices(game_sl)

                game_pl = LinearOligopolyModel(objective_mode="platform_platform", **params)
                game_pl = run_sessions(game_pl)
                avg_pl = compute_average_cycle_prices(game_pl)

                print(
                    f"mH={mh:.4g} (mL={m_vec[1]:.4g}, Δ={m_vec[0]-m_vec[1]:.4g})\n"
                    f"  avg prices seller-led    : {avg_sl}\n"
                    f"  avg prices platform-led  : {avg_pl}\n"
                )

        if SAVE_RESULTS:
            saver = DuopolyExperimentSaver(exp_name)
            for mh in mH_values:
                m_vec = _m_vec_from_mH(float(mh))
                params = {**base_params, "n": 2, "asymmetry_case": True, "m": m_vec}

                for objective_mode in ["self_self", "self_platform", "platform_platform"]:
                    if saver.run_already_exists("mH", mh, objective_mode):
                        print(
                            f"[sweep_mH_fixed_delta] Skipping existing run mH={mh}, objective_mode={objective_mode} in {exp_name}"
                        )
                        continue

                    game = LinearOligopolyModel(objective_mode=objective_mode, **params)
                    game = run_sessions(game)

                    run_dir = saver.get_run_dir("mH", mh, objective_mode)
                    saver.save_experiment_config(game, run_dir, "mH", mh, objective_mode)
                    saver.save_session_results(game, run_dir)
                    saver.save_cycle_statistics(game, run_dir)

    else:
        raise ValueError(f"Unknown Desired_Experiment: {Desired_Experiment}")