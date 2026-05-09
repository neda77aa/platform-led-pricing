"""Extend the existing c sweep with a few extra values past the upper end.

Reuses the same baseline parameters and learning hyperparameters as
`regen_paper_sweeps.sh` so the new runs land in the existing
`sweep_c_N{N}_v2/` directory and combine cleanly with the original
20-point sweep when the figures are regenerated.

Usage examples:
    python extend_c_sweep.py --n 2 --extra 2.0789,2.1579,2.2368
    python extend_c_sweep.py --n 2                # default: 3 extra values
    python extend_c_sweep.py --n 3                # warning: very slow per run
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from input.ConvResults_duopoly import run_param_experiments_parallel
from input.init import LinearOligopolyModel


RESULTS_ROOT = (
    "/Users/neda/Desktop/UBC/PHD/Platform_Led_Pricing/Results/paper_results"
)

# Match the regen_paper_sweeps.sh hyperparameters exactly.
HYPER = {
    2: dict(
        n=2,
        num_sessions=200,
        k=15,
        alpha=0.10,
        beta=4e-5,
        tmax=10_000_000,
        tstable=100_000,
    ),
    3: dict(
        n=3,
        num_sessions=200,
        k=15,
        alpha=0.10,
        beta=5e-6,
        tmax=40_000_000,
        tstable=200_000,
    ),
}

# Same baseline as main.py uses for the c sweep.
BASELINE = dict(
    w=0.5,
    theta=0.5,
    lambda_=0.1,
    aprint=False,
)


def baseline_m(n: int) -> float:
    """Recompute m_0 the same way main.py does (midpoint formula)."""
    c0 = 1.0
    w0 = BASELINE["w"]
    theta0 = BASELINE["theta"]
    lam0 = BASELINE["lambda_"]
    return c0 * w0 * (3 * theta0 * (n - 1) + 4 * w0) / (theta0 * (n - 1) * (1 - lam0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(2, 3), required=True)
    parser.add_argument(
        "--extra",
        default="2.0789473684210527,2.1578947368421053,2.236842105263158",
        help="Comma-separated extra c values to run.",
    )
    args = parser.parse_args()

    extra_values = [float(v) for v in args.extra.split(",")]
    n = args.n

    base_params = dict(BASELINE)
    base_params["c"] = 1.0  # placeholder; overwritten by the sweep value
    base_params["m"] = baseline_m(n)
    base_params.update(HYPER[n])

    exp_name = f"sweep_c_N{n}_v2"
    print(f"Extending {exp_name} with c values: {extra_values}")
    print(f"  baseline m_0 = {base_params['m']:.4f}")
    print(f"  hyperparameters = {HYPER[n]}")

    run_param_experiments_parallel(
        param_name="c",
        values=extra_values,
        base_params=base_params,
        experiment_name=exp_name,
        model_class=LinearOligopolyModel,
        results_root=RESULTS_ROOT,
    )


if __name__ == "__main__":
    main()
