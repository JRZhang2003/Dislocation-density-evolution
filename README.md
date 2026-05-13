# Physics-Discovery Dislocation Velocity (2D DDD + PyTorch)

This project builds an end-to-end, physics-discovery deep learning pipeline for
predicting dislocation velocity from two-dislocation states in a 2D periodic
domain.

## Highlights

- Physical dataset generation with:
  - PBC + minimum image convention
  - periodic image-cell stress summation (`tau_image`)
  - sign combinations: `++`, `+-`, `-+`, `--`
  - explicit saved fields (for supervision and transparency):
    - `x_geom`, `y_geom`
    - `s1`, `s2`, `s1s2`
    - `tau_ext`, `tau_int_local`, `tau_image` (for target generation and analysis only)
  - label `v` from linear mobility + Peach-Koehler stress
- Physics-discovery model (no explicit tau inputs):
  - model input only uses `(x_geom, y_geom, s1, s2)`
  - physics-guided basis expansion:
  - local singular basis: `r2, 1/r2, x/r2, y/r2`
  - periodic basis: Fourier harmonics `sin/cos(2*pi*k*x/Lx), sin/cos(2*pi*k*y/Ly)`
  - sign basis: `s1, s2, s1*s2`
  - decoupled bottleneck branches output latent fields:
  - `tau_int_tilde`, `tau_image_tilde`, `tau_ext_tilde`
  - final velocity aggregation:
  - `v = W1*tau_int_tilde + W2*tau_image_tilde + W3*tau_ext_tilde`
  - training regularization:
  - data MSE + L1 sparsity on local/image branches + asymptotic decay of `tau_int_tilde`
- Engineering-focused training:
  - train/val/test = 80/10/10
  - z-score normalization for geometry/stress channels
  - AMP mixed precision, high-worker dataloading, logging + TensorBoard

## Project Layout

```text
physics_dislocation_velocity/
├─ configs/
│  └─ default_config.json
├─ data/
│  ├─ __init__.py
│  ├─ generate_dataset.py
│  └─ dataset.py
├─ models/
│  ├─ __init__.py
│  └─ physics_velocity_model.py
├─ utils/
│  ├─ __init__.py
│  ├─ logger.py
│  ├─ metrics.py
│  ├─ physics.py
│  └─ repro.py
├─ artifacts/
├─ evaluate.py
├─ main.py
├─ train.py
└─ requirements.txt
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

If `tensorboard` is not available, training still runs and only TensorBoard logging is disabled.

Generate dataset:

```bash
python main.py generate --num-samples 200000 --image-order 3 --velocity-mode compatible --output artifacts/datasets/dislocation_velocity.npz
```

Transparent tabular export (for direct inspection in text editor / spreadsheet):

```bash
python main.py generate --num-samples 200000 --image-order 3 --transparent-max-rows 50000 --output artifacts/datasets/dislocation_velocity.npz
```

Train:

```bash
python main.py train --dataset-path artifacts/datasets/dislocation_velocity.npz --output-dir artifacts/runs/base
```

Train the environment-feature model with the privileged external-stress skip:

```bash
python main.py train-privileged --dataset-path artifacts/datasets/dislocation_velocity.npz --output-dir artifacts/runs/privileged
```

For many-dislocation DDD data, save an `.npz` with `positions`
`(n_samples, n_dislocations, 2)`, `signs` `(n_samples, n_dislocations)`,
optional `target_index`, explicit `tau_ext`, and target `v`. The privileged
pipeline converts the target-centered environment into signed multipole moments
through order 3 plus nearest-neighbor primitive descriptors, while
`s_target*tau_ext` bypasses the nonlinear detector and enters the final layer
directly:

```text
v = W_ext * (s_target * tau_ext) + W_inner * tau_inner_tilde
```

When using the repository's synthetic two-dislocation generator to test this
specific signed external-force formula, generate labels with
`--velocity-mode legacy`; `compatible` labels use an unsigned external term.

In strict discovery mode the short-range input is primitive:
`nn{k}_s`, `nn{k}_dx`, `nn{k}_dy`, `nn{k}_r2`.  The model then expands each
neighbor token internally with generic polar/RBF/Fourier geometry features and
a shared DeepSet pair network.  This gives the network enough capacity to learn
strong near-field nonlinearities without injecting the known dislocation stress
kernel as an input feature.

After training, the run directory contains `feature_importance.csv` and
`feature_importance.png`. The preferred importance score is now permutation
importance (`ΔMSE` after shuffling one internal descriptor on the test split),
with learned feature gates and gradient-input scores exported as companion
columns. To regenerate the horizontal bar chart from a checkpoint:

```bash
python main.py importance-privileged --checkpoint artifacts/runs/privileged/best_model.pt --dataset-path artifacts/datasets/dislocation_velocity.npz --output-dir artifacts/runs/privileged
```

Evaluate and export the full privileged analysis suite:

```bash
python main.py evaluate-privileged --dataset-path artifacts/datasets/dislocation_velocity.npz --checkpoint artifacts/runs/privileged/best_model.pt --output-dir artifacts/runs/privileged
python main.py analyze-privileged --run-dir artifacts/runs/privileged --dataset-path artifacts/datasets/dislocation_velocity.npz --checkpoint artifacts/runs/privileged/best_model.pt --field-grid 181 --plot-dpi 360
```

The privileged analysis exports prediction metrics, per-sample predictions,
true-vs-predicted scatter, residual diagnostics, external/internal contribution
plots, training curves, selected case comparisons, feature-importance charts,
and two-dislocation spatial field maps when the dataset contains the compatible
two-dislocation geometry fields.

Distill a trained privileged model into an explicit sparse evolution equation:

```bash
python main.py derive-equation --run-dir artifacts/runs/privileged_v1 --dataset-path artifacts/datasets/dislocation_velocity_privileged.npz --checkpoint artifacts/runs/privileged_v1/best_model.pt --symbolic-library geometric --fit-method ridge_screen --distill-target model
```

This exports `derived_evolution_equation.txt`, coefficient tables, diagnostic
figures, and an auto-generated Python function for `dx_i/dt = v_i`.
By default, equation distillation uses the `geometric` symbolic library: generic
polar/RBF/Fourier functions of primitive neighbor coordinates. This keeps the
candidate library expressive enough to distill the DeepSet internal-stress probe
without injecting the known edge-dislocation kernel. The opt-in
`--symbolic-library kernel` mode is only for controlled comparison against a
physics-informed candidate library.

Evaluate:

```bash
python main.py evaluate --dataset-path artifacts/datasets/dislocation_velocity.npz --checkpoint artifacts/runs/base/best_model.pt
```

Analyze and export PNG figures:

```bash
python main.py analyze --run-dir artifacts/runs/base --dataset-path artifacts/datasets/dislocation_velocity.npz
```

This also exports:
- `specific_case_comparison.txt`: representative sample-by-sample aligned comparison (`features | v_pred | v_true | rel_err%`).
- `latent_fields_discovery.png`: discovered latent fields (`tau_int_tilde`, `tau_image_tilde`) as high-DPI 2D contour maps.

If running on a remote/headless Linux server, keep `--num-workers 0` for analysis to avoid Tkinter/DataLoader worker conflicts.
