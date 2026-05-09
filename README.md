# Platform-Led Pricing — Simulation Code

Q-learning simulations and figure-generation pipeline for the paper
**"Platform-Led Pricing: Pro- or Anti-Competitive?"** (Du, Ning, & Ahmadi
Amiri).

The code (i) runs tabular Q-learning over a discrete price grid for an
$N$-firm linear-demand model on a platform, (ii) sweeps the structural
parameters $\theta, w, c, m$ and the commission rate $\lambda$ across
the configurations used in the paper, and (iii) regenerates every figure
in §5 of the paper from the saved sweep outputs.

---

## 1. Setup

Tested on Python 3.11 / macOS. From a fresh clone:

```bash
git clone https://github.com/neda77aa/qlearning-pricing-game.git
cd qlearning-pricing-game

python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Pick a directory where the simulation outputs will live and remember the
path; the regeneration scripts default to
`/Users/neda/Desktop/UBC/PHD/Platform_Led_Pricing/Results/paper_results`,
so either match that layout or edit the `RESULTS_ROOT` / `--root`
variables at the top of `regen_paper_sweeps.sh` and
`regen_paper_figures.py`.

---

## 2. Repository layout

```
Platform_code/
├── main.py                       # Sweep entry point (called by regen_paper_sweeps.sh)
├── regen_paper_sweeps.sh         # Runs every (N, parameter) sweep used in §5
├── regen_paper_figures.py        # Builds the price/profit/partial-adoption figures
├── regen_asym_figures.py         # Builds the asymmetric-duopoly figures (§5.7)
├── extend_c_sweep.py             # Adds extra c values to an existing sweep
├── input/
│   ├── init.py                   # LinearDuopolyModel + LinearOligopolyModel
│   ├── qlearning.py              # Tabular Q-learning loop + cycle detection
│   ├── ConvResults_duopoly.py    # Parallel sweep runner + per-cell saver
│   └── visualization_duopoly.py  # All paper-figure plotting code
├── requirements.txt
└── README.md
```

The `input/` modules are pure library code: `init.py` defines the
demand and reward functions of the model; `qlearning.py` runs the
learning loop and detects post-convergence price cycles;
`ConvResults_duopoly.py` parallelizes a parameter sweep over the four
objective regimes (`self_self`, `self_platform`, `platform_platform`,
`platform_joint`) and writes one subdirectory per cell;
`visualization_duopoly.py` reads the saved cells back and assembles
every figure in the paper.

---

## 3. Reproducing the paper results

The pipeline is two stages: **(a)** train the Q-learning agents and
save per-cell summaries to disk (slow, hours to days), **(b)** regenerate
every PDF figure from those summaries (fast, seconds).

### 3.1. Run the parameter sweeps (slow)

`regen_paper_sweeps.sh` drives `main.py` through every (N, parameter)
combination used in §5. It writes results into
`$RESULTS_ROOT/sweep_<param>_N<N>_v2/`, with one subdirectory per
(parameter value, objective mode) cell.

```bash
# everything used in the paper (§5.1–5.5 + §5.6 partial adoption)
bash regen_paper_sweeps.sh

# subsets:
bash regen_paper_sweeps.sh 2          # only N = 2
bash regen_paper_sweeps.sh 3          # only N = 3
bash regen_paper_sweeps.sh 2 c        # only the N = 2, marginal-cost sweep
bash regen_paper_sweeps.sh 3 theta    # only the N = 3, theta sweep
```

Each (N, parameter) call runs four objective regimes in parallel
(`self_self`, `self_platform`, `platform_platform`, `platform_joint`)
across 20 sweep values, with 200 sessions per cell. Hyperparameters
($\alpha$, $\beta$, $T_{\max}$, $T_{\text{stable}}$, $k$, $S$) are
hard-coded near the top of the shell script and match Table 1 of the
paper. The N=3 runs use a slower exploration decay
($\beta = 5\times 10^{-6}$) and a 4× larger learning budget than N=2
because the joint platform agent's state-action space grows from
$\sim 5\times 10^4$ entries at N=2 to $\sim 1.1\times 10^7$ at N=3.

The runner skips any cell whose result directory already exists, so you
can interrupt and resume safely.

`extend_c_sweep.py` is a small script that re-uses the same baseline
parameters to add extra cost values to an already-completed sweep —
used in §5.6 to extend the c sweep past the original upper bound and
make the partial-adoption crossing visible:

```bash
python extend_c_sweep.py --n 2     # adds c = 2.08, 2.16, 2.24 to sweep_c_N2_v2
```

### 3.2. Regenerate the price and profit figures

```bash
# defaults: prices + profits, dynamic threshold (delta = 0.5), no std bands
python regen_paper_figures.py --no-std

# common subsets
python regen_paper_figures.py --n 2 --param c                 # one panel
python regen_paper_figures.py --prices-only                   # skip profit figures
python regen_paper_figures.py --n 3 --partial-adoption        # also build §5.6 panels
python regen_paper_figures.py --delta 0                       # static (Bertrand) threshold
```

Outputs are written into
`../Platform_Led_Pricing_paper/figures/` (N=2) and
`../Platform_Led_Pricing_paper/figures/N3/` (N=3). The N=3 grid uses a
shared standalone legend (`legend.pdf`); the same convention applies to
the partial-adoption panels (`partial_adoption/legend.pdf`).

The `--delta` flag picks the value of the repeated-game collusiveness
parameter $\delta$ used to draw the analytical threshold line. The
paper uses $\delta = 0.5$ (the default) in the main sweeps, and the
partial-adoption figures (§5.6) draw both the dynamic ($\delta = 0.5$)
and static ($\delta = 0$) thresholds for comparison.

### 3.3. Regenerate the asymmetric-duopoly figures (§5.7)

```bash
python regen_asym_figures.py \
    --experiment sweep_lambda_mH5_mL3_newreward \
    --param lambda_ \
    --asym-only
```

This produces both versions of the asymmetric figure side by side:
- `asymmetric_price_vs_lambda_<exp>.pdf` — full $\lambda$ sweep with the per-firm benchmarks and the two analytical thresholds drawn (archival).
- `asymmetric_price_vs_lambda_<exp>_minimal.pdf` — restricted to $\lambda \in [0.3, 0.7]$ with only the seller-led and platform-led simulation lines (used as the primary §5.7 figure).

---

## 4. Notes for re-runs

- All sweep workers use Python's `multiprocessing` `spawn` method, so
  worker stdout is block-buffered. To watch session-by-session progress,
  prefix the command with `PYTHONUNBUFFERED=1` or change the script to
  invoke `python -u`.
- `multiprocessing` workers are pinned to ~10 processes; on machines
  with fewer cores, edit `num_processes` in
  `input/ConvResults_duopoly.run_param_experiments_parallel`.
- The N=3 joint-platform-agent code uses a flat $k^N \times k^N$
  Q-table (~91 MB at $k = 15$, $N = 3$). With 10 workers running in
  parallel this is ~1 GB of RAM at peak; reduce $k$ or the worker pool
  if memory-constrained.
- After a sweep finishes you can safely re-run any of the figure scripts
  multiple times; they only read the saved CSVs.

---

## 5. License

MIT (see `LICENSE`).
