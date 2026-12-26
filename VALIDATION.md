# Release validation

- All 44 Python files passed syntax parsing and compilation. All included Slurm scripts passed Bash syntax checks.
- Byte comparison against the retained experiment archives verified 38 top-level original Python scripts. See SOURCE_CHECKSUMS.csv.
- All JSONL manifests used by the new launcher parse successfully. The launcher constructs valid driver-file paths for 2,603 manifest entries, including smoke, references, and additional overlapping experiment groups. This is a configuration count, not a count of independent successful simulations.
- The original G14 controlled-target NPZ fixtures load with allow_pickle=False. They contain 400 stiff targets, 400 financial BDF2 targets, and 404 financial GL targets.
- A two-step, dimension-4 direct Fisher–KPP run completed with maximum nonlinear residual 3.64e-15. An additional two-step dimension-8 temporal GMRES smoke run was tested.
- The Section 6.2, 6.3, 6.4 and 6.5 figure scripts completed in the validation environment. Section 6.4 reproduced 36 temporal runs, 100,259 transfer diagnostics, zero bound violations, 39,872 predicted acceptances, and 75,981 eligible transferred directions. Its controlled comparison table contained 48,160 rows. Archived figures and CSV bytes were restored after the checks rather than replacing them with new files.
- The full quantum simulation campaign was not rerun. PennyLane is not installed in the validation environment; quantum runtime verification requires the documented Python 3.11/PennyLane environment. The original numerical outputs are archived observations, not newly generated results.
- Validation does not certify that all reconstructed G12/G13 scheduler settings are byte-identical to lost original JSONL files; their reported case grids and documented solver defaults were recovered from archived output and the manuscript.
- Test environment for the classical/plotting checks: Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8. This is distinct from the original cluster environment.
