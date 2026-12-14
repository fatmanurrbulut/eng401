# Model training and evidence

The repository root is the project root. Training uses the existing shared
`common.py`, `features.py`, and `ml_selector.py` modules without changing them.
The original root `ml_model.npz` belongs to the earlier project version; the
two final models in this delivery are:

- `delivery/ml_model_all.npz`: MLP, 12 → 64 → 64 → 1, 5,057 parameters.
- `delivery/logreg_model.npz`: logistic regression, 12 → 1, 13 parameters.

## Setup

From the repository root, create a fresh environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` records the numerical/package versions used for the saved
models. The complete original training environment is in `environment.txt`.
The moved local package and its virtual environment are not dependencies of
the repository scripts. No evaluation source file is needed for training or
the repository's model verification command.

## Verify the saved delivery without training

```bash
python run_training.py --verify-only
shasum -a 256 -c evidence/checksums.sha256
```

Verification reads the two final models and checks tensor shapes, finite
values, positive normalization scales, manual forward-pass agreement, and
four distinct valid selected users for every K/SNR combination. It uses a
fixed synthetic channel for inference only, never fits an estimator, never
reads a training/test dataset, and never rewrites a model. When available,
`logreg_export_reference.json` also verifies the transpose/cast of the actual
sklearn coefficients. A third model artifact is not required.

`model_verification.json` and its log preserve the original verification on
150 validation channels, including comparison with the evaluation team's
`Net` loader. `repository_model_verification.json` records the subsequent
checks of the cleaned repository and unchanged model bytes.

## Inputs for a future training run

The EEE data and labels are supplied separately and are not committed.
One supported layout is:

```text
data/
  pool.npz
  labels/
    labels_K10.npy
    labels_K20.npy
    labels_K30.npy
    labels_K40.npy
    labels_K50.npy
```

Paths are explicit CLI arguments; there is no dependency on a personal
Desktop path or on the relocated package. `pool.npz` contains `H`,
`train_ids`, `val_ids`, and `test_ids`. Labels are the supplied EEE binary
arrays of shape `(50000, 6, K)`, with four positives per selection. K order
is `[10,20,30,40,50]`, and SNR order is `[-5,0,5,10,15,20]` dB. Training and
normalization use training channels only. MLP validation uses the first
150 validation channels. Neither training script uses test channels.

The following examples intentionally start training. They were **not run**
during repository cleanup; the existing final models were preserved:

```bash
python run_training.py mlp --pool data/pool.npz --labels_dir data/labels
python run_training.py logreg --pool data/pool.npz --labels_dir data/labels
```

On macOS, prefix these commands with `caffeinate -i -s` for long runs. Use
`--output-dir` and `--evidence-dir` for another destination. CLI paths are
resolved relative to the caller's working directory. The MLP stage uses
35,000 channels and a 40-epoch upper limit; the original convergence rule
may finish earlier. LogReg uses 5,000 channels and `max_iter=300`.

`train_all.py` and `train_logreg.py` can also be invoked directly using their
`--pool`, `--labels_dir`, and `--out` arguments. MLP has an explicit
`--evidence_dir` argument for its validation CSV. The wrapper additionally
records estimator metrics and a loss CSV/PNG. Its stdout can be captured to
a log with `tee`; rerunning into `delivery/` or `evidence/` replaces outputs,
so use different destinations when preserving this delivery.

The optional `smoke` stage writes into an ignored `smoke/` subdirectory of
the selected evidence directory. It is separate from final training.

## Evidence scope

- `training_log.txt`, `mlp_metrics.json`: actual MLP fit, 16 epochs,
  final loss 0.147999291102018, fit time 521.1657149791718 seconds.
- `logreg_log.txt`, `logreg_metrics.json`: actual LogReg fit, 14 iterations.
- `loss_curve.csv`, `loss_curve.png`: recorded MLP training loss per epoch.
- `validation_results.csv`, `validation_results.txt`: 15 conditions on the
  first 150 validation channels; these are not full-test results.
- `input_checksums.txt`, `input_validation.json`: historical checks of the
  separately supplied package, not a checksum manifest for this checkout.
- `relocation_verification.json`: before/after content inventory match for
  the local package move; no training data or models were deleted.
- `training_report.md`, `slide12_tr.txt`: interpretation and presentation text.
- `checksums.sha256`: repository-relative SHA-256 manifest for the final
  training sources, models, and evidence, excluding the manifest itself.

Logs have had personal absolute execution paths replaced with portable
paths. Numeric training results have not been changed. Original package
sources, archive files, datasets, smoke artifacts, and caches remain outside
the repository. The evaluation team's quality/timing experiments were not run.
