# Source provenance

The target manuscript is *Iteration-Matched Temporal Warm Starts for Variational Quantum Linear Solvers in Implicit Time Integration of Nonlinear and Fractional Differential Equations*. No solver from the separate VQLS interior-point-method project is used.

| Archive retained from the original project | Files recovered |
|---|---|
| results_v4_summary.zip | Original V4 solver, cluster driver, experiment generator, Slurm script and V4 reduced manifests |
| results_v5_g89_current.zip | V5 solver, driver, generator, Slurm script and V5 manifests; G8/G9 Slurm script |
| temporal_transfer_data.zip | Original G8/G9 solver, patch/generator, G12 controlled solver and analysis; G8/G12 analysis data |
| scaling_g9_g15_light.zip | G10 solver and cluster driver; G8/G9 generator, driver and manifests; G15 final solver, generator, validation, analysis, driver and manifests |
| results_g10_light.zip | Recovered exact G10 run configuration JSONs, sorted by recorded task ID into two JSONL files |
| numerical_accuracy_data.zip | G11 analysis, G13 analysis and accuracy data, including six original refinement configs |
| robustness_g14_final.zip | G13 solver, G14 noise/objective/solver/tomography, controlled/e2e drivers, preparation, analysis, original manifests and selected systems |
| section62_final.zip – section66_final.zip | Archived figures, tables and section plot scripts |
| statistical_analysis.zip | Original master/paired-run statistical script, tables and plots |

Every recovered top-level experiment solver and its supporting quantum modules was kept byte-identical to the source archives. No new quantum optimizer or fallback was substituted.

Added files: run_case.py, job.sbatch, README.md, requirements.txt, CITATION.cff, .gitignore, SOURCE_PROVENANCE.md and VALIDATION.md. The G12 manifest (30 jobs) is reconstructed from the archived all_comparisons.csv's unique model, scheme, order, eta, seed and noise, with N=200 and h=0.02 confirmed by the recorded final time and step. The G13 manifest (312 jobs) is reconstructed from the archived supplementary manufactured-errors CSV and documented solver default settings. The six G13 refinement configs are original JSON configurations converted to JSONL. The original G10 JSONs were collected and sorted, not fabricated. Launcher functions for G12/G13 replace unrecovered scheduler wrappers, not the underlying numerical algorithms.

For portability, the Section 6.2 plotting script defaults to the included accuracy-data directory. The master statistical-analysis script accepts a raw-archive directory instead of hard-coding a local path. Figures and the selected numerical data were copied from the archives (see VALIDATION.md for validation scope). Full optimization histories for all experimental groups are not bundled because of their size; this is a source + selected analysis-data repository.
