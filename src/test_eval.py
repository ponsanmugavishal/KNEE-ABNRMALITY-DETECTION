"""Evaluate the three v2 plane models and their 3-plane average on the held-out test split.

Inference only. Writes runs/test_predictions.csv and runs/test_results.csv.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from dataset import PLANES, ROOT, TASKS, MRNetDataset
from model import MRNetModel

RUNS_DIR = ROOT / "runs"
CKPT = "v2_{plane}_best.pt"
PRED_PATH = RUNS_DIR / "test_predictions.csv"
RESULTS_PATH = RUNS_DIR / "test_results.csv"
SPLIT = "test"
N_BOOT = 2000
SEED = 42
ECE_BINS = 10
METHODS = [*PLANES, "average"]


@torch.no_grad()
def predict_plane(plane: str, device: torch.device) -> tuple[list[str], np.ndarray, np.ndarray]:
    ckpt = torch.load(RUNS_DIR / CKPT.format(plane=plane), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("train_split") != "fit" or cfg.get("val_split") != "val":
        raise ValueError(f"{plane}: checkpoint was not trained on fit/val (config {cfg})")
    print(f"  {plane:<9} best epoch {ckpt['epoch']:>2}, val macro AUROC {ckpt['macro_auroc']:.4f} "
          f"(run {cfg['run_id']})")

    model = MRNetModel(cfg["backbone"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ds = MRNetDataset(SPLIT, plane)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=4)
    use_amp = device.type == "cuda"
    probs, labels = [], []
    for images, y in loader:
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(images.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu())
        labels.append(y)
    return ds.exam_ids, torch.cat(probs).numpy(), torch.cat(labels).numpy()


def auroc_table(y: np.ndarray, probs: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out = {}
    for m, p in probs.items():
        row = {t: roc_auc_score(y[:, i], p[:, i]) for i, t in enumerate(TASKS)}
        row["macro"] = float(np.mean([row[t] for t in TASKS]))
        out[m] = row
    return out


def bootstrap_ci(y: np.ndarray, probs: dict[str, np.ndarray]) -> tuple[dict, int]:
    """Paired percentile bootstrap: every method and label is scored on the same resamples."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    samples = {m: {k: [] for k in [*TASKS, "macro"]} for m in probs}
    skipped = 0
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if any(len(np.unique(yb[:, i])) < 2 for i in range(len(TASKS))):
            skipped += 1  # AUROC undefined when a resample has only one class
            continue
        for m, row in auroc_table(yb, {m: p[idx] for m, p in probs.items()}).items():
            for k, v in row.items():
                samples[m][k].append(v)
    ci = {m: {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in d.items()} for m, d in samples.items()}
    return ci, skipped


def youden(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    fpr, tpr, thr = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))
    return float(thr[best]), float(tpr[best]), float(1 - fpr[best])


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Equal-width bins on [0, 1], same binning as figures.py."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\nCheckpoints:")

    exam_ids, y, probs = None, None, {}
    for plane in PLANES:
        ids, p, labels = predict_plane(plane, device)
        if exam_ids is None:
            exam_ids, y = ids, labels
        elif ids != exam_ids or not np.array_equal(labels, y):
            raise ValueError(f"{plane}: test exam order or labels differ from {PLANES[0]}")
        probs[plane] = p
    probs["average"] = np.mean([probs[p] for p in PLANES], axis=0)
    y = y.astype(int)
    print(f"\nTest split: {len(exam_ids)} exams ({exam_ids[0]} .. {exam_ids[-1]})")

    preds = pd.DataFrame({"exam_id": exam_ids})
    for i, t in enumerate(TASKS):
        preds[f"true_{t}"] = y[:, i]
    for plane in PLANES:
        for i, t in enumerate(TASKS):
            preds[f"{plane}_{t}"] = probs[plane][:, i]
    preds.to_csv(PRED_PATH, index=False)

    aucs = auroc_table(y, probs)
    ci, skipped = bootstrap_ci(y, probs)

    rows = []
    for m in METHODS:
        for k in [*TASKS, "macro"]:
            row = {"method": m, "label": k, "auroc": aucs[m][k],
                   "auroc_ci_low": ci[m][k][0], "auroc_ci_high": ci[m][k][1]}
            if k in TASKS:
                i = TASKS.index(k)
                row["n_pos"] = int(y[:, i].sum())
                row["prevalence"] = float(y[:, i].mean())
                if m == "average":
                    thr, sens, spec = youden(y[:, i], probs[m][:, i])
                    row.update({"youden_threshold": thr, "sensitivity": sens, "specificity": spec,
                                "ece": ece(y[:, i], probs[m][:, i])})
            rows.append(row)
    results = pd.DataFrame(rows)
    results["n_pos"] = results["n_pos"].astype("Int64")
    results.to_csv(RESULTS_PATH, index=False, float_format="%.6f")

    print("\nTest prevalence:")
    for i, t in enumerate(TASKS):
        print(f"  {t:<9} {int(y[:, i].sum()):>3} / {len(y)} positive ({y[:, i].mean():.1%})")

    print(f"\nTest AUROC with 95% bootstrap CI ({N_BOOT} resamples, percentile, seed {SEED}"
          + (f", {skipped} single-class resamples skipped" if skipped else "") + "):\n")
    print("| method | " + " | ".join([*TASKS, "macro"]) + " |")
    print("|---|" + "---|" * (len(TASKS) + 1))
    for m in METHODS:
        cells = [f"{aucs[m][k]:.3f} [{ci[m][k][0]:.3f}, {ci[m][k][1]:.3f}]" for k in [*TASKS, "macro"]]
        print(f"| {m} | " + " | ".join(cells) + " |")

    avg = results[(results["method"] == "average") & results["label"].isin(TASKS)]
    print("\n3-plane average at the Youden-optimal threshold.")
    print("NOTE: the threshold is chosen on the test set itself, so these sensitivity/specificity")
    print("figures are optimistic; a deployable threshold must be fixed on fit/val beforehand.\n")
    print("| label | threshold | sensitivity | specificity | ECE (10 bins) |")
    print("|---|---|---|---|---|")
    for _, r in avg.iterrows():
        print(f"| {r['label']} | {r['youden_threshold']:.3f} | {r['sensitivity']:.3f} | "
              f"{r['specificity']:.3f} | {r['ece']:.3f} |")

    print(f"\nWrote {PRED_PATH}\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
