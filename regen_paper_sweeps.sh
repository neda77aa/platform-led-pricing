#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Re-generate every symmetric paper sweep (N=2 and N=3) for variables
# theta, w, c, m. Each invocation runs a single (N, parameter) combination
# so you can verify them one at a time.
#
# What gets produced for each invocation:
#
#   ../Results/duopoly_experiments/sweep_<param>_N<N>_v2/
#       <param>_<value>_obj_self_self/...
#       <param>_<value>_obj_self_platform/...
#       <param>_<value>_obj_platform_platform/...
#       <param>_<value>_obj_platform_joint/...     <-- joint agent saved here
#
# All four regimes use the SAME number of sessions (SESS) so they are
# directly comparable. The joint platform agent is saved in the same
# directory tree, so the figure script loads it without recomputing.
#
# Usage examples:
#   bash regen_paper_sweeps.sh            # run everything (slow, ~hours)
#   bash regen_paper_sweeps.sh 2          # only N=2 (all 4 params)
#   bash regen_paper_sweeps.sh 3          # only N=3 (all 4 params)
#   bash regen_paper_sweeps.sh 2 theta    # only N=2, theta sweep
#   bash regen_paper_sweeps.sh 3 c        # only N=3, c sweep
# ---------------------------------------------------------------------------

set -euo pipefail
cd "$(dirname "$0")"

PYTHON=./venv/bin/python
[ -x "$PYTHON" ] || PYTHON=python   # fallback to system python

# Tunables ------------------------------------------------------------------
# Learning-budget knobs grow with N because the joint platform Q-table grows
# from k^N x k^N = ~50k entries (N=2) to ~11M entries (N=3, k=15). The right
# scaling is on `beta` (slower exploration decay -> more (s,a) coverage),
# NOT on `alpha` (per-update step size, independent of table size).
SESS_N2=200
SESS_N3=200

K_N2=15
K_N3=15                   # drop to 11 or 9 if joint line for N=3 still wobbles

ALPHA_N2=0.10
ALPHA_N3=0.10             # keep alpha fixed; do NOT scale with state space

BETA_N2=0.00004           # 4e-5  (default, half-life ~17k steps)
BETA_N3=0.000005          # 5e-6  (~8x slower exploration decay than N=2)

TMAX_N2=10000000          # 1e7
TMAX_N3=40000000          # 4e7  (matched to slower beta)
TSTABLE_N2=100000         # 1e5
TSTABLE_N3=200000         # 2e5
SUFFIX="v2"
ALL_PARAMS=(theta w c m)

# Where every sweep is saved. Each (N, param) run produces a subdirectory
#   $RESULTS_ROOT/sweep_<param>_N<N>_<SUFFIX>/<param>_<value>_obj_<mode>/
RESULTS_ROOT="/Users/neda/Desktop/UBC/PHD/Platform_Led_Pricing/Results/paper_results"
# ---------------------------------------------------------------------------

run_one () {
    local N=$1
    local PARAM=$2

    if [ "$N" -eq 2 ]; then
        local SESS=$SESS_N2
        local K=$K_N2
        local ALPHA=$ALPHA_N2
        local BETA=$BETA_N2
        local TMAX=$TMAX_N2
        local TSTABLE=$TSTABLE_N2
    else
        local SESS=$SESS_N3
        local K=$K_N3
        local ALPHA=$ALPHA_N3
        local BETA=$BETA_N3
        local TMAX=$TMAX_N3
        local TSTABLE=$TSTABLE_N3
    fi

    local EXP_NAME="sweep_${PARAM}_N${N}_${SUFFIX}"
    echo
    echo "============================================================"
    echo "  N=${N}  parameter=${PARAM}  experiment=${EXP_NAME}"
    echo "  sessions=${SESS}  k=${K}  alpha=${ALPHA}  beta=${BETA}"
    echo "  tmax=${TMAX}  tstable=${TSTABLE}"
    echo "============================================================"

    $PYTHON main.py \
        --experiment "sweep_${PARAM}" \
        --n "$N" \
        --num-sessions "$SESS" \
        --k "$K" \
        --alpha "$ALPHA" \
        --beta "$BETA" \
        --tmax "$TMAX" \
        --tstable "$TSTABLE" \
        --save-results \
        --parallel-save \
        --experiment-name "$EXP_NAME" \
        --results-root "$RESULTS_ROOT"
}

# Argument parsing ----------------------------------------------------------
N_ARG=${1:-all}
P_ARG=${2:-all}

if [ "$N_ARG" = "all" ]; then
    Ns=(2 3)
else
    Ns=("$N_ARG")
fi

if [ "$P_ARG" = "all" ]; then
    PARAMS=("${ALL_PARAMS[@]}")
else
    PARAMS=("$P_ARG")
fi

for N in "${Ns[@]}"; do
    for PARAM in "${PARAMS[@]}"; do
        run_one "$N" "$PARAM"
    done
done

echo
echo "Done. To regenerate the paper figures, run:"
echo "    $PYTHON regen_paper_figures.py"
