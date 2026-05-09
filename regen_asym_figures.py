"""Regenerate per-firm asymmetric-duopoly figures (price + profit) for
one or more saved experiments.

These are the two-panel "Firm 1 vs Firm 2" figures from
Visualizing_Results.ipynb -- per-firm prices with theoretical Nash /
collusive / platform benchmarks plus the joint-platform-agent line, and
per-firm profits with platform revenue.

Usage:
    # one experiment
    python regen_asym_figures.py \
        --experiment sweep_lambda_mH5_mL3_lowdelta \
        --param lambda_

    # several at once (e.g. delta=0.5 and delta=0.75 sweeps)
    python regen_asym_figures.py \
        --experiment sweep_lambda_mH5_mL3_lowdelta \
        --experiment sweep_lambda_mH5_mL3_delta075 \
        --param lambda_

    # custom results root / output directory
    python regen_asym_figures.py \
        --root /path/to/Results/paper_results \
        --output-dir ../Platform_Led_Pricing_paper/figures \
        --experiment sweep_lambda_mH5_mL3_lowdelta \
        --param lambda_
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from input.visualization_duopoly import (
    plot_per_firm_prices_with_benchmarks_joint_platform,
    plot_per_firm_profits_joint_platform,
    plot_paper_asymmetric_lambda,
)


DEFAULT_ROOT = "/Users/neda/Desktop/UBC/PHD/Platform_Led_Pricing/Results/paper_results"
DEFAULT_OUTPUT = "/Users/neda/Desktop/UBC/PHD/Platform_Led_Pricing/Platform_Led_Pricing_paper/figures"


def _save_fig(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  wrote {path.name}")


def regenerate(experiment: str, param: str, root: str, output_dir: str,
               joint_num_sessions: int, show_benchmarks: bool,
               figures: set[str]) -> None:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Asymmetric figures for {experiment} (param={param}) ===")
    print(f"  generating: {sorted(figures)}")

    # We let the helpers build the figures, then save them ourselves directly
    # to the paper figures directory with experiment-tagged names (the helpers'
    # built-in save writes to <exp>/plots and <exp>/figures and PNG-only,
    # which isn't what we want here).

    if "per-firm-prices" in figures:
        fig_p = plot_per_firm_prices_with_benchmarks_joint_platform(
            experiments_root=root,
            experiment_name=experiment,
            param_name=param,
            joint_num_sessions=joint_num_sessions,
            save=False,
            show=False,
            show_benchmarks=show_benchmarks,
        )
        _save_fig(fig_p, out, f"per_firm_prices_{experiment}")
        plt.close(fig_p)

    if "per-firm-profits" in figures:
        fig_pi = plot_per_firm_profits_joint_platform(
            experiments_root=root,
            experiment_name=experiment,
            param_name=param,
            joint_num_sessions=joint_num_sessions,
            save=False,
            show=False,
        )
        _save_fig(fig_pi, out, f"per_firm_profits_{experiment}")
        plt.close(fig_pi)

    # Paper-style 2-panel "asymmetric_price_vs_lambda" figure (only meaningful
    # when sweeping lambda, since the analytical thresholds are lambda_1, lambda_2).
    # We emit two versions:
    #   * full   : full lambda sweep with per-firm benchmark lines and
    #              lambda_1, lambda_2 thresholds drawn (archival).
    #   * minimal: lambda restricted to the [0.3, 0.7] crossing window with
    #              only the seller-led and platform-led simulation lines
    #              (paper figure used in the main text).
    def _share_ylims_and_drop_left_legend(fig):
        if len(fig.axes) >= 2:
            ymins, ymaxs = zip(*(ax.get_ylim() for ax in fig.axes))
            y_lo, y_hi = min(ymins), max(ymaxs)
            for ax in fig.axes:
                ax.set_ylim(y_lo, y_hi)
            left_legend = fig.axes[0].get_legend()
            if left_legend is not None:
                left_legend.remove()

    if "asym-lambda" in figures and param in ("lambda", "lambda_"):
        # Full version (with thresholds and benchmark lines)
        fig_full = plot_paper_asymmetric_lambda(
            experiments_root=root,
            experiment_name=experiment,
            save=False,
            show=False,
        )
        _share_ylims_and_drop_left_legend(fig_full)
        _save_fig(fig_full, out, f"asymmetric_price_vs_lambda_{experiment}")
        plt.close(fig_full)

        # Minimal version (no thresholds, no benchmarks, restricted x-range)
        fig_min = plot_paper_asymmetric_lambda(
            experiments_root=root,
            experiment_name=experiment,
            save=False,
            show=False,
            minimal=True,
            x_range=(0.3, 0.7),
        )
        _share_ylims_and_drop_left_legend(fig_min)
        _save_fig(fig_min, out, f"asymmetric_price_vs_lambda_{experiment}_minimal")
        plt.close(fig_min)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Results root directory")
    parser.add_argument("--experiment", action="append", required=True,
                        help="Experiment subdirectory (repeatable for multiple sweeps)")
    parser.add_argument("--param", required=True,
                        help="Swept parameter name (e.g., lambda_, theta, w, c, m)")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT,
                        help="Where to copy the figures (paper figures directory)")
    parser.add_argument("--joint-num-sessions", type=int, default=0,
                        help="0 = use saved platform_joint cells (recommended)")
    parser.add_argument("--show-benchmarks", action="store_true",
                        help="Overlay analytical Nash/collusive/platform benchmarks per firm")
    # Figure selection. Default = all three.
    ALL_FIGS = ("per-firm-prices", "per-firm-profits", "asym-lambda")
    parser.add_argument("--figures", nargs="+", choices=ALL_FIGS, default=None,
                        help=f"Subset of figures to regenerate (default: all of {ALL_FIGS})")
    parser.add_argument("--asym-only", action="store_true",
                        help="Shortcut for --figures asym-lambda")
    args = parser.parse_args()

    if args.asym_only:
        figures = {"asym-lambda"}
    elif args.figures is not None:
        figures = set(args.figures)
    else:
        figures = set(ALL_FIGS)

    for exp in args.experiment:
        regenerate(exp, args.param, args.root, args.output_dir,
                   args.joint_num_sessions, args.show_benchmarks, figures)

    print("\nDone.")


if __name__ == "__main__":
    main()
