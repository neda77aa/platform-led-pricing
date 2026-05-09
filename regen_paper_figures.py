"""Regenerate every paper figure (prices + profits) for N=2 and N=3.

Run this AFTER `regen_paper_sweeps.sh` has produced the v2 sweep directories
under  /Users/neda/Desktop/UBC/PHD/Platform_Led_Pricing/Results/paper_results/.

For each (N, param) the script regenerates two figures from the saved data:

  1. price_vs_<param>.{pdf,png}       (seller-led, per-firm platform, joint)
  2. profit_summary_vs_<param>.{pdf,png}  (panel a: per-firm profit;
                                           panel b: platform revenue)

Both figures load the joint platform agent's results from the saved
`<param>_<value>_obj_platform_joint/cycle_statistics.csv` cells -- nothing
is recomputed at plot time, so the output is deterministic.

Usage:
    python regen_paper_figures.py                # all (N x params), delta=0.5
    python regen_paper_figures.py --n 2          # only N=2
    python regen_paper_figures.py --n 3 --param c
    python regen_paper_figures.py --prices-only
    python regen_paper_figures.py --profits-only
    python regen_paper_figures.py --delta 0      # static (Bertrand) threshold
    python regen_paper_figures.py --delta 0.5    # dynamic threshold (default)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from input.visualization_duopoly import (
    plot_paper_figure,
    plot_paper_partial_adoption_figure,
    plot_paper_profit_summary,
    save_standalone_legend,
    save_standalone_partial_adoption_legend,
)


ROOT = "/Users/neda/Desktop/UBC/PHD/Platform_Led_Pricing/Results/paper_results"
SUFFIX = "v2"
ALL_PARAMS = ("theta", "w", "c", "m")

PAPER_FIG_DIR = {
    2: Path("../Platform_Led_Pricing_paper/figures").resolve(),
    3: Path("../Platform_Led_Pricing_paper/figures/N3").resolve(),
}


def regenerate(
    n: int,
    param: str,
    do_prices: bool,
    do_profits: bool,
    do_partial: bool,
    show_std: bool,
    delta_collusion: float,
) -> None:
    exp_name = f"sweep_{param}_N{n}_{SUFFIX}"
    out_dir = PAPER_FIG_DIR[n]
    out_dir.mkdir(parents=True, exist_ok=True)

    if do_prices:
        print(f"  N={n}  param={param}  PRICES   -> {out_dir}/price_vs_{param}.pdf")
        fig = plot_paper_figure(
            experiments_root=ROOT,
            experiment_name=exp_name,
            param_name=param,
            joint_num_sessions=0,    # use saved platform_joint cells, no recompute
            save=True,
            show=False,
            output_dir=str(out_dir),
            show_std=show_std,
            show_legend=(n != 3),    # N=3 panels share the standalone legend.pdf
            delta_collusion=delta_collusion,
        )
        plt.close(fig)

    if do_profits:
        print(f"  N={n}  param={param}  PROFITS  -> {out_dir}/profit_summary_vs_{param}.pdf")
        fig = plot_paper_profit_summary(
            experiments_root=ROOT,
            experiment_name=exp_name,
            param_name=param,
            joint_num_sessions=0,    # use saved platform_joint cells, no recompute
            save=True,
            show=False,
            output_dir=str(out_dir),
            show_std=show_std,
            delta_collusion=delta_collusion,
        )
        plt.close(fig)

    if do_partial:
        partial_dir = out_dir / "partial_adoption"
        partial_dir.mkdir(parents=True, exist_ok=True)
        print(f"  N={n}  param={param}  PARTIAL  -> {partial_dir}/partial_adoption_vs_{param}.pdf")
        fig = plot_paper_partial_adoption_figure(
            experiments_root=ROOT,
            experiment_name=exp_name,
            param_name=param,
            save=True,
            show=False,
            output_dir=str(partial_dir),
            show_std=show_std,
            show_legend=False,    # shared standalone legend.pdf is saved once per N
            delta_collusion=delta_collusion,
        )
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(2, 3), default=None,
                        help="Restrict to a single N (otherwise both)")
    parser.add_argument("--param", choices=ALL_PARAMS, default=None,
                        help="Restrict to a single parameter sweep")
    parser.add_argument("--prices-only", action="store_true",
                        help="Skip the profit-summary and partial-adoption figures")
    parser.add_argument("--profits-only", action="store_true",
                        help="Skip the price-vs-param and partial-adoption figures")
    parser.add_argument("--partial-adoption", action="store_true",
                        help="Also generate the partial-adoption figures "
                             "(price comparison with delegated/non-delegated firm "
                             "lines from saved obj_self_platform runs)")
    parser.add_argument("--no-std", action="store_true",
                        help="Disable the +/- 1 std shaded band around each line")
    parser.add_argument("--delta", type=float, default=0.5,
                        help="Repeated-game collusiveness parameter delta in [0, 1) "
                             "used for the theoretical-threshold red dashed line. "
                             "Default 0.5 (matches the residual tacit coordination "
                             "in the Q-learning seller-led runs); pass 0.0 to "
                             "recover the static Bertrand threshold.")
    args = parser.parse_args()

    if not (0.0 <= args.delta < 1.0):
        parser.error(f"--delta must lie in [0, 1); got {args.delta}")

    if args.prices_only and args.profits_only:
        parser.error("--prices-only and --profits-only are mutually exclusive")

    do_prices = not args.profits_only
    do_profits = not args.prices_only
    do_partial = args.partial_adoption

    Ns = (args.n,) if args.n else (2, 3)
    params = (args.param,) if args.param else ALL_PARAMS

    show_std = not args.no_std
    print("Regenerating paper figures from saved sweeps")
    print(f"  experiments_root = {ROOT}")
    print(f"  suffix           = {SUFFIX}")
    print(f"  prices           = {do_prices}")
    print(f"  profits          = {do_profits}")
    print(f"  partial adoption = {do_partial}")
    print(f"  std bands        = {show_std}")
    print(f"  delta (threshold)= {args.delta}  ({'static Bertrand' if args.delta == 0.0 else 'dynamic / partial collusion'})")
    for n in Ns:
        for p in params:
            regenerate(n, p, do_prices, do_profits, do_partial, show_std, args.delta)

        # The N=3 panels share a standalone legend.pdf; N=2 panels keep
        # their own in-panel legends, so no shared legend is needed there.
        if do_prices and n == 3:
            out_dir = PAPER_FIG_DIR[n]
            out_dir.mkdir(parents=True, exist_ok=True)
            legend_path = out_dir / "legend.pdf"
            print(f"  N={n}  LEGEND   -> {legend_path}")
            fig = save_standalone_legend(str(legend_path))
            plt.close(fig)

        # Partial-adoption panels share a separate standalone legend
        # (saved alongside the figures in figures/.../partial_adoption/).
        if do_partial:
            out_dir = PAPER_FIG_DIR[n]
            partial_dir = out_dir / "partial_adoption"
            partial_dir.mkdir(parents=True, exist_ok=True)
            legend_path = partial_dir / "legend.pdf"
            print(f"  N={n}  PARTIAL LEGEND -> {legend_path}")
            fig = save_standalone_partial_adoption_legend(str(legend_path))
            plt.close(fig)

    print("\nDone.")


if __name__ == "__main__":
    main()
