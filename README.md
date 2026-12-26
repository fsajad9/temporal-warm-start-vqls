# Iteration-Matched Temporal Warm Starts for Variational Quantum Linear Solvers in Implicit Time Integration

Research code and numerical analysis accompanying the manuscript:

**Iteration-Matched Temporal Warm Starts for Variational Quantum Linear Solvers in Implicit Time Integration of Nonlinear and Fractional Differential Equations**  
Sajad Fathi Hafshejani

The code compares residual-certified variational quantum linear solvers used inside implicit Newton time integration, with random, within-step, sequential, and iteration-matched temporal parameter initialization. The numerical benchmarks include stiff and financial systems, manufactured fractional systems, and the Fisher–KPP reaction–diffusion equation. Quantum circuits use PennyLane StronglyEntanglingLayers, manual Adam and parameter-shift derivatives. A quantum-assisted Newton correction is verified against the original linear residual; unsuccessful corrections are reported rather than silently replaced by a classical linear solve. Separate classical integrations provide references.

This repository preserves the solver versions used for the respective experimental groups. It is not a quantum-speedup claim. Simulator wall times and circuit/measurement counts are distinct metrics.

## Installation

Python 3.11 is recommended, matching the original cluster runs.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The original run metadata records PennyLane 0.44.1 and NumPy 2.4.2; SciPy 1.17.1 was recorded in the classical validation. Plotting packages use compatible version ranges, not a claimed historical environment lock.

## Quick examples

List the experiment groups and case counts:

```bash
python run_case.py
python run_case.py G1 --list
python run_case.py G9 --index 0 --dry-run
```

Small end-to-end examples (run from the repository root):

```bash
# BDF2, stiff model, random initialization
python run_custom_v4.py --model stiff --scheme BDF2 --method fixed --fixed-eta 0.9 --h 0.02 --T 0.04 --seed 11 --custom-lr 0.03 --custom-budget 10000 --newton-maxiter 200 --out results_demo/random

# Same problem, iteration-matched temporal initialization
python run_custom_v4.py --model stiff --scheme BDF2 --method fixed_temporal --fixed-eta 0.9 --h 0.02 --T 0.04 --seed 11 --custom-lr 0.03 --custom-budget 10000 --newton-maxiter 200 --out results_demo/temporal

# Manufactured fractional GL benchmark (classical reference)
python run_custom_g13.py --regularity smooth --alpha 0.8 --h 0.02 --T 0.04 --method classical --out results_demo/fractional

# Classical Fisher–KPP direct-solver reference
python run_g15.py --dim 4 --method direct --h 0.02 --T 0.04 --out results_demo/fisher
```

The quick examples are smaller than the paper's experiments. Use the archived manifests for the reported settings.

## Numerical experiments

| Group | Experiment | Configurations | Original driver |
|---|---|---:|---|
| G1 | Principal paired statistical comparisons | 300 | run_custom_v4.py |
| G2 | Step-size sensitivity | 90 | run_custom_v4.py |
| G3 | Noise sensitivity (analytic expectations) | 150 | run_custom_v4.py |
| G4 | Fixed tolerances | 80 | run_custom_v4.py |
| G5 | Fractional orders | 60 | run_custom_v4.py |
| G6 | Fixed horizons | 96 | run_custom_v5.py |
| G7 | Within-step and temporal comparison | 144 | run_custom_v5.py |
| G8 | Temporal transfer diagnostics | 72 | run_custom_g89.py |
| G9 | Fisher–KPP VQLS scaling | 45 | run_custom_g89.py |
| G10 | Sequential initialization | 30 | run_custom_g10.py |
| G11 | Same-grid accuracy, reference and horizon analysis | Analysis | analyze_g11*.py, complete_g11_bdf.py |
| G12 | Controlled identical Newton systems, four initialization methods | 30 runs / 48,160 comparisons | run_custom_g12.py |
| G13 | Manufactured fractional GL experiments | 312 + 6 refinement | run_custom_g13.py |
| G14 | Controlled noise and finite-shot tomography | 330 | run_controlled_g14.py |
| G14-e2e | End-to-end fractional noise/shot experiments | 654 (including 6 classical) | run_e2e_g14.py |
| G15 | Classical sparse direct/GMRES Fisher–KPP scaling | 63 | run_g15.py |

Additional classical reference and smoke manifests are included. Exact archived group manifests were retained for G1–G9, G14 and G15. G10 manifests were restored from the archived per-job config JSON files; G12 and G13 manifests were reconstructed from the archived configurations/summary tables and the manuscript settings (their original scheduler wrappers were not recovered). The G13 refinement manifest uses the original six per-run configuration JSONs. These regenerated manifests are clearly distinguished in SOURCE_PROVENANCE.md.

For example, run one full case with:

```bash
python run_case.py G1 --index 0
python run_case.py G12 --index 0
python run_case.py G14 --index 0
```

Controlled G14 runs use the archived selected Newton systems in `manifests_g14/*_systems.npz`. If regenerating those fixtures from scratch, run all G12 cases first and then `python prepare_g14.py`. Keep the original and regenerated fixtures separate when comparing numerical results.

### Slurm (Digital Research Alliance of Canada)

Load your cluster's Python module and use an environment containing the packages above. The account and cluster partition are not hard-coded.

```bash
# Example environment (adapt to the cluster)
module load StdEnv/2023 python/3.11
export VQLS_VENV="$PWD/.venv"
mkdir -p logs
# Replace YOUR_ACCOUNT with your own account.
sbatch --account=YOUR_ACCOUNT --array=0-44 job.sbatch G9
# One batch of the principal suite
sbatch --account=YOUR_ACCOUNT --array=0-99 job.sbatch G1 0
sbatch --account=YOUR_ACCOUNT --array=0-99 job.sbatch G1 100
sbatch --account=YOUR_ACCOUNT --array=0-99 job.sbatch G1 200
```

The launcher uses a zero-based manifest index and optional offset. It does not impose an array throttle; the scheduler applies the site's resource and submission limits. The original V4/V5/G8–9 job scripts are also included for provenance (create their respective log directories before submitting). Long quantum experiments may use the complete 48-hour wall time. Do not execute the entire suite on a login node.

## Analysis and figures

The archived numerical summaries and figures underpinning the paper are organized in `analysis/section_62` through `analysis/section_66`. The following plot scripts use the included input data:

```bash
python analysis/section_62/plot_accuracy.py
python analysis/section_63/build_figures.py
python analysis/section_64/analyze.py data/temporal_transfer_data.zip
python analysis/section_65/make_figures.py
```

These commands write regenerated figures in the corresponding section directories. The included data for Section 6.6 support the archived scaling plots; the original G15 analysis script is `analyze_g15.py`. The full raw optimization histories of every experiment are not bundled. Run the appropriate group to produce its standard output directory, then use the corresponding original `analyze_g*.py` scripts. Section 6.4 includes the original diagnostic archive. The full master-run statistical analysis script reads the six named raw-result ZIP archives from a directory provided as its first argument; these full-size archives are not included here. Its already computed master/paired tables and figures are provided in `analysis/statistical_analysis`.

All archived run tables retain failures and timeouts where recorded; do not interpret scheduler completion as numerical convergence. In the Fisher–KPP comparison, exclude incomplete seeds from means and disclose the count.

## Repository notes

- Solver source files are copied from the archived experiments without algorithmic changes. The unified local/Slurm launcher, README, reconstructed manifests, dependency file, and repository metadata were added for sharing.
- The included archive is a source and selected-data release, not a bit-for-bit re-run of the entire cluster campaign. See SOURCE_PROVENANCE.md and VALIDATION.md.
- No publication DOI, acceptance status, or software license is asserted. The author should choose a license prior to public distribution and update CITATION.cff with publication information when available.
