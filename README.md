# Singular boundary value problems — code and data

**Neural and singularity-aware classical solvers for singular boundary value problems with fractional Frobenius exponents**

Khalid Tigma, Abderrahim Tazdayte, Mourad Chqondi and Hassane Allouche

Release 1.1.0 includes the collocation-grid experiments in Section 5.4. The benchmark compares a multilayer perceptron, Chebyshev KAN, fractional Jacobi KAN, rational KAN and Chebyshev collocation on seven problems. It also covers the first zero of the Lane–Emden function and estimation of the polytropic index.

## Recreate all tables and figures

Run these commands from the repository root with Python 3.12. The reference system used Python 3.12.7 on an Apple M4 Pro (CPU). No training or network access is needed after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-check.txt
python reproduce.py
python verify_outputs.py
```

For generation alone, install `requirements.txt`. The extra packages in `requirements-check.txt` support image comparison. The default output is `build/`. The verifier generates all files again in an empty temporary directory and compares the seven LaTeX bodies byte for byte, the six PNG images pixel by pixel and the six PDFs rendered at 300 dpi against the archived outputs. PDF timestamps are ignored. Different font libraries and platforms can affect pixel comparisons.

The LaTeX files contain table rows for insertion in the paper, whose headers, labels and captions supply the context. Table 1 is the fixed catalogue of test problems transcribed from the manuscript. Tables 2–7 are calculated from measurements. Figure 1 is a programmatically drawn diagram. The remaining plots use the archived observations. Historical filenames match the manuscript's graphics includes. The identifier P4_medjm_ex1_sqrt refers to the source of problem P4 in Mediterranean Journal of Mathematics (2019).

| Manuscript | Output stem | Inputs in results/ |
|---|---|---|
| Table 1 | tab_problems | test_problems.csv |
| Table 2 | tab_errors | all_results.csv |
| Table 3 | tab_capacity | all_results.csv, free_trial.csv, revision.csv |
| Table 4 | tab_single | all_results.csv, single_output.csv, grid.csv |
| Table 5 | tab_ansatz | all_results.csv |
| Table 6 | tab_budget | all_results.csv |
| Table 7 | tab_leroots | all_results.csv |
| Figure 1 | fig1_trial_nofps | Trial functions in code/make_figures.py |
| Figure 2 | fig2_errors_nofps | all_results.csv |
| Figure 3 | fig3_pointwise_nofps | curves.npz |
| Figure 4 | fig4_ansatz_nofps | all_results.csv |
| Figure 5 | fig5_param_inverse_v2 | all_results.csv, inverse_draws.csv |
| Figure 6 | fig6_cost_nofps | all_results.csv |

## Recompute selected results

```bash
python code/verify_sample.py results --quick
python code/verify_sample.py results
```

The quick test recomputes 57 classical measurements. The second command also trains five networks. Absolute errors are compared with tolerance 1e-15 plus 1e-6 times the archived error. Times are excluded. The test is sensitive to hardware, numerical libraries and thread counts. A mismatch on a different system merits inspection.

## Repeat the experiments

Use a fresh output folder. Allow several hours on a CPU. Training runs use six processes of two threads and double precision. New timings will differ. Network optimisation can vary across platforms. Rows may arrive in a different order because jobs run concurrently. Group by the measurement keys instead of comparing row numbers.

```bash
python code/run_all.py results_rerun
python code/run_free_trial.py results_rerun
python code/run_revision.py results_rerun
python code/run_inverse_draws.py results_rerun
python code/run_single_output.py results_rerun
python code/run_grid.py results_rerun
python code/grid_summary.py results_rerun > results_rerun/grid_summary.txt
python code/check_trial_identity.py > results_rerun/trial_identity.txt
python code/check_single_dense.py results_rerun
python code/check_robustness.py results_rerun --dense > results_rerun/robustness_summary.txt
python code/check_classical_details.py results_rerun
python reproduce.py --results results_rerun --out build/rerun
```

The retained observations come from the original campaign. Measurements outside this manuscript's scope were filtered out without recalculating the remaining values. The 467 main rows include 260 standard network fits, 39 larger-budget fits, 24 classical forward solves, 65 first-zero measurements, 7 family measurements and 72 initial inverse measurements. The extra files contain 75 free-trial and exponent checks, 171 complementary measurements, 60 single-output fits and 60 refined-grid repeats. For Figure 5(b) use inverse_draws.csv (4,080 estimates). Its 200 draws per configuration for each classical or surrogate estimator and 20 for the inverse PINN share noise vectors by draw index. The runtime in machine.json refers to the original main campaign.

For Table 7, the neural root search looks for sign changes on the grid from half the reference zero to the training endpoint. The medians exclude runs without a detected change. Missing error values for such runs are intentional.

### Wall-clock times on the reference machine

These timings refer to the original experiments on the Apple M4 Pro. The neural runs shared the CPU across six processes with two threads each. The classical solvers were timed separately on an otherwise idle machine.

| Experiment | Minutes |
|---|---:|
| Main campaign | 128 |
| Free trial function | 16 |
| Single output, 60 fits with points uniform in x | 12.3 |
| Refined evaluation grid for those 60 fits | 12.2 |
| Additional grid and residual-weight comparisons, 300 fits | 101 |
| Noise draws for the inverse problem | 6 |
| Remaining tests | 26 |

The 101 minutes cover the 300 new fits. The 60 control repeats also stored in grid.csv are outside that timing. Figures 4 and 6 and Table 5 use neural runs with collocation points uniform in x from the main campaign. Table 4 also includes the runs on the transformed grid.

## Collocation grids and residual weights (Section 5.4)

Each of the six configurations in `results/grid.csv` covers P4, P5 and P7, four architectures and seeds 0–4. There are 300 new fits and 60 control fits. The controls repeat the single-output fits on the original grid and record the final loss. The main table uses the original x-grid measurements and the unweighted s-grid experiments. Weighted comparisons are reported separately in the text.

* `trial` is plain (6), frob (9) or sinput (11). `grid` sets the 256 training points to x = L i/256 or x = L (i/256)^d for i = 1, …, 256.
* `measure` specifies the variable for averaging the squared residual. Equal grid and measure labels give equal weights. For (11) the two cross-checks use weights proportional to s^(d−1) on the s grid and s^(1−d) on the x grid, normalised to mean one.
* `err_max` is the maximum absolute error sampled on 2,001 equally spaced x points. `err_max_dense` and `x_max` give the maximum and its location on the refined evaluation grid described below. `loss` is the final mean squared residual with the indicated weighting. `ndof` counts trainable parameters and `time_s` records training time in seconds.

Run `python code/grid_summary.py results` to check the paired comparisons, medians, sensitivity to omitting one seed and dense-grid diagnostics without retraining. The archived summary uses the original CSV row order. Running `run_grid.py` on an existing output folder resumes incomplete runs. Use an empty folder for a fresh campaign.

## Additional checks

To inspect the archived results without training, copy the three inputs all_results.csv,
single_output.csv and single_dense.csv from results into a fresh folder and run
`python3 code/check_robustness.py FOLDER --dense`. Omit --dense to use just the first two files.

* trial_identity.txt tests the implemented trial function (11) with exact analytic coefficients.
  It checks values at 2,001 points and residuals at 255 interior points without training.
* single_dense.csv stores the 60 new runs of (11). original_grid and dense_grid are sampled
  maximum errors with identical weights on 2,001 uniform points and on the union of 20,001
  uniform points and 10,001 geometric points from 1e-14 L to L. x_peak is the location of
  the largest sampled error on the latter grid. The training points do not change.
* robustness.csv gives the four medians and the largest divided by the smallest. Each row
  either uses all seeds or omits the same seed across all architectures. For four observations
  the median averages the two middle values. plain, frob and single refer to the original
  measurements of (6), (9) and (11). rerun and dense use the new (11) evaluations.
  The script also compares the best plain error with the worst Frobenius error within each
  problem and architecture. The omission ranges describe sensitivity, not confidence intervals.
* degree_check.csv covers transformed Chebyshev collocation on P4, P5 and P7 at ten degrees.
* branch_check.csv uses solve_bvp on the regular equation for Y(t) = y(t^d) with 101 initial
  nodes, tolerance 1e-9 and at most 30,000 nodes. The initial profile is 1 + t exp(t^d)
  minus shift times sin(pi t), with shift 0 or 7. Extrema are sampled at 20,001 uniform
  points in t. These are numerical solutions, not an existence or uniqueness proof.
* inverse_signed.csv records both estimated indices (before taking absolute errors) for
  each of the 800 paired classical data sets. Draw indices repeat across configurations.
  The additional scripts do not change the values in Tables 2 to 7.

## Results files

`results/all_results.csv`, `results/free_trial.csv`, `results/revision.csv` and `results/single_output.csv` have one row per measurement:

| column | meaning |
|---|---|
| `block` | `classical`, `nn` (networks, standard budget), `tuned` (generous budget), `le_root`, `param_surrogate`, `inverse`, `free_trial`, `single_output`; in `revision.csv`: `supervised`, `soft`, `offgrid`, `inv_weight`, `timing_serial` |
| `problem` | `P1_wazwaz_ivp`, …, `P7_nonlin_cbrt`, `LE_n0`…`LE_n4`, `LE_family`, `n1.5_s0.0001`, … |
| `method` | `cheb_x`, `cheb_t`, `series_dop853`, `solve_bvp`, `mlp`, `kan`, `fkan`, `rkan`, … |
| `variant` | `naive` (plain trial function), `frob` (Frobenius trial function), `free` ('free' trial function), `sinput` (single output, input s); `sup_plain`, `sup_frob` (least-squares fits), `w0.01`, `w1`, `w100` (data weight multiplier) |
| `seed`, `param` | seed of the network; N, K, n or sigma depending on the block |
| `ndof` | number of unknowns (classical) or of parameters (networks) |
| `err_max`, `err_rel_l2` | maximum and relative L2 errors on 2001 equispaced points (for `le_root` and `inverse`: absolute error on xi_1 or n) |
| `err_aux` | `le_root`: 1 if no zero was found; `free_trial`: learned exponent gamma of the first fKAN layer; `supervised`, `soft`, `offgrid`: maximum error on the dense grid |
| `time_s` | Wall-clock time in seconds. Forward Chebyshev times are medians of five repetitions. Network training was timed under parallel load except for the serial check. |

## Licence

Original code: MIT (`LICENSE`). Data, figures and tables: CC BY 4.0 (`LICENSE-DATA.md`).

The rKAN implementation in `code/neural.py` draws on [Alireza Afzal Aghaei’s rKAN](https://github.com/alirezaafzalaghaei/rKAN). The original BSD 3-Clause notice and terms for upstream material are reproduced in `THIRD_PARTY_RKAN.txt`.

## Citation

See `CITATION.cff`. Please cite the specific version used for your analysis.

## Archive integrity

Run `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux from the repository root. This checks the original files, including the archived outputs. Use the default build directory for newly generated files.
