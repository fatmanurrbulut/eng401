"""Run training and record evidence, or verify existing models without fitting.

Examples from the repository root:
    python run_training.py mlp --pool data/pool.npz --labels_dir data/labels
    python run_training.py logreg --pool data/pool.npz --labels_dir data/labels
    python run_training.py --verify-only
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parent


def portable_argument(value):
    """Remove machine-specific absolute paths from recorded commands."""
    path = Path(value)
    if path.is_absolute():
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return "<external-data>/" + path.name
    return str(value)


def verify_models(output_dir, evidence_dir):
    """Read tensors and check inference; no datasets, fitting, or file writes."""
    import numpy as np
    from features import user_features
    from ml_selector import MLSelector

    rng = np.random.default_rng(0)
    h50 = ((rng.standard_normal((50, 8)) + 1j * rng.standard_normal((50, 8))) / np.sqrt(2)).astype(np.complex64)
    results = {}
    for name, shapes in (
        ("ml_model_all.npz", [(12, 64), (64, 64), (64, 1)]),
        ("logreg_model.npz", [(12, 1)]),
    ):
        path = output_dir / name
        with np.load(path, allow_pickle=False) as model:
            n = len(shapes)
            keys = {"mu", "sd", "nlayers"} | {f"W{i}" for i in range(n)} | {f"b{i}" for i in range(n)}
            assert set(model.files) == keys, name
            assert model["nlayers"].shape == () and int(model["nlayers"]) == n, name
            assert model["mu"].shape == model["sd"].shape == (12,), name
            assert (model["sd"] > 0).all(), name
            for key in model.files:
                assert np.isfinite(model[key]).all(), (name, key)
            for layer, shape in enumerate(shapes):
                assert model[f"W{layer}"].shape == shape, name
                assert model[f"b{layer}"].shape == (shape[1],), name
            reference = evidence_dir / "logreg_export_reference.json"
            if n == 1 and reference.exists():
                ref = json.loads(reference.read_text())
                assert ref["classes"] == [0, 1]
                assert np.array_equal(model["W0"], np.asarray(ref["coef"], dtype=np.float32).T)
                assert np.array_equal(model["b0"], np.asarray(ref["intercept"], dtype=np.float32))
            selector = MLSelector(path)
            cases = 0
            for K in [10, 20, 30, 40, 50]:
                h = h50[:K]
                for snr in [-5, 0, 5, 10, 15, 20]:
                    scores = selector.scores(h, snr)
                    expected = (user_features(h, snr) - model["mu"]) / model["sd"]
                    for layer in range(n):
                        expected = expected @ model[f"W{layer}"] + model[f"b{layer}"]
                        if layer < n - 1:
                            expected = np.maximum(expected, 0)
                    np.testing.assert_allclose(scores, expected[:, 0], rtol=1e-6, atol=1e-6)
                    assert scores.shape == (K,) and np.isfinite(scores).all()
                    for selection in (selector.select_top(h, snr, 4), selector.select_hybrid(h, snr, 4, 8)):
                        assert len(selection) == len(set(map(int, selection))) == 4
                        assert all(0 <= index < K for index in selection)
                    cases += 1
            results[name] = {"checks_passed": True, "inference_cases": cases, "weight_shapes": [list(shape) for shape in shapes]}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=["smoke", "mlp", "logreg"])
    parser.add_argument("--pool", default="pool.npz")
    parser.add_argument("--labels_dir", default="labels")
    parser.add_argument("--output-dir", default="delivery")
    parser.add_argument("--evidence-dir", default="evidence")
    parser.add_argument("--verify-only", action="store_true", help="Read existing models without fitting or modifying them")
    args = parser.parse_args()
    if args.verify_only and args.stage:
        parser.error("--verify-only cannot be combined with a training stage")
    if not args.verify_only and not args.stage:
        parser.error("provide a training stage or --verify-only")
    pool, labels, output, evidence = [Path(value).expanduser().resolve() for value in (args.pool, args.labels_dir, args.output_dir, args.evidence_dir)]
    if args.verify_only:
        print(json.dumps(verify_models(output, evidence), indent=2), flush=True)
        return
    if not pool.is_file() or not labels.is_dir():
        parser.error("provide an existing --pool file and --labels_dir directory")
    os.chdir(ROOT)
    if args.stage == "smoke":
        evidence = evidence / "smoke"
    evidence.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(evidence / "matplotlib-cache"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("XDG_CACHE_HOME", str(evidence / "cache"))
    commands = {
        "smoke": ["train_all.py", "--pool", str(pool), "--ntrain", "1000", "--epochs", "8", "--nval", "100", "--labels_dir", str(labels), "--out", str(evidence / "ml_model_smoke.npz"), "--evidence_dir", str(evidence)],
        "mlp": ["train_all.py", "--pool", str(pool), "--ntrain", "35000", "--epochs", "40", "--labels_dir", str(labels), "--out", str(output / "ml_model_all.npz"), "--evidence_dir", str(evidence)],
        "logreg": ["train_logreg.py", "--pool", str(pool), "--labels_dir", str(labels), "--ntrain", "5000", "--out", str(output / "logreg_model.npz")],
    }
    sys.argv = commands[args.stage]
    recorded_command = ["python"] + [portable_argument(value) for value in sys.argv]
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    print("COMMAND:", " ".join(recorded_command), flush=True)
    print("STARTED_UTC:", started, flush=True)
    namespace = runpy.run_path(str(ROOT / sys.argv[0]), run_name="__main__")
    script_wall = time.perf_counter() - t0
    import numpy as np
    estimator = namespace["lr" if args.stage == "logreg" else "clf"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics = {
        "stage": args.stage,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "command": recorded_command,
        "ntrain_channels": len(namespace["tr"]),
        "n_training_rows": int(namespace["X"].shape[0]),
        "script_wall_seconds": script_wall,
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "estimator_params": estimator.get_params(),
        "n_iter": np.asarray(estimator.n_iter_).tolist(),
        "classes": estimator.classes_.tolist(),
    }
    if args.stage != "logreg":
        curve = estimator.loss_curve_
        metrics.update(final_loss=float(estimator.loss_), loss_curve_length=len(curve), training_seconds=float(namespace["fit_seconds"]))
        prefix = "smoke_loss_curve" if args.stage == "smoke" else "loss_curve"
        with (evidence / (prefix + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "loss"])
            writer.writerows(enumerate(curve, 1))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(range(1, len(curve) + 1), curve, marker="o", markersize=3)
        ax.set(xlabel="Epoch", ylabel="Training loss (binary log loss)", title="MLP training loss" if args.stage == "mlp" else "Smoke training loss")
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(evidence / (prefix + ".png"), dpi=160)
        plt.close(fig)
    else:
        reference = {"coef": estimator.coef_.tolist(), "intercept": estimator.intercept_.tolist(), "classes": estimator.classes_.tolist()}
        (evidence / "logreg_export_reference.json").write_text(json.dumps(reference, indent=2) + "\n")
    (evidence / (args.stage + "_metrics.json")).write_text(json.dumps(metrics, indent=2) + "\n")
    print("RECORDED_METRICS:", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
