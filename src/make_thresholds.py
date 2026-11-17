"""Fix one decision threshold per finding for the 3-plane average, using the VAL split only.

For each finding the threshold is the one that maximises Youden's J (sensitivity +
specificity - 1) on the 120 validation exams. Writes runs/thresholds.json. Inference only.

The test split is never loaded here: a threshold picked on test would make the test
sensitivity/specificity optimistic, which is why the Youden values in test_results.csv
must not be used as decision thresholds.
"""

import json
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

from dataset import PLANES, ROOT, TASKS, MRNetDataset
from model import MRNetModel

RUNS_DIR = ROOT / "runs"
CKPT = "v2_{plane}_best.pt"
OUT = RUNS_DIR / "thresholds.json"
SPLIT = "val"


@torch.no_grad()
def predict_plane(plane: str, device: torch.device) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    ckpt = torch.load(RUNS_DIR / CKPT.format(plane=plane), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = MRNetModel(cfg["backbone"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ds = MRNetDataset(SPLIT, plane)
    # Same batch size and autocast as training-time validation and test_eval.py.
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=4)
    use_amp = device.type == "cuda"
    probs, labels = [], []
    for images, y in loader:
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(images.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu())
        labels.append(y)
    return ds.exam_ids, torch.cat(probs).numpy(), torch.cat(labels).numpy(), ckpt


def youden(y: np.ndarray, p: np.ndarray) -> dict:
    """Threshold maximising sensitivity + specificity - 1; positive means score >= threshold."""
    fpr, tpr, thresholds = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))
    return {"threshold": float(thresholds[best]), "sensitivity": float(tpr[best]),
            "specificity": float(1 - fpr[best]), "youden_j": float(tpr[best] - fpr[best]),
            "n_positive": int(y.sum()), "n_negative": int((1 - y).sum())}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\nSplit: {SPLIT} (the test split is never loaded)\nCheckpoints:")

    exam_ids, y, plane_probs, checkpoints = None, None, [], {}
    for plane in PLANES:
        ids, probs, labels, ckpt = predict_plane(plane, device)
        if exam_ids is None:
            exam_ids, y = ids, labels
        elif ids != exam_ids or not np.array_equal(labels, y):
            raise ValueError(f"{plane}: validation exam order or labels differ from {PLANES[0]}")
        plane_probs.append(probs)
        checkpoints[plane] = {"file": CKPT.format(plane=plane), "epoch": int(ckpt["epoch"]),
                              "run_id": ckpt["config"]["run_id"]}
        print(f"  {plane:<9} best epoch {ckpt['epoch']:>2}, val macro AUROC {ckpt['macro_auroc']:.4f}")

    average = np.mean(plane_probs, axis=0)
    y = y.astype(int)
    print(f"\n{len(exam_ids)} {SPLIT} exams ({exam_ids[0]} .. {exam_ids[-1]}), 3-plane average\n")

    findings = {task: youden(y[:, i], average[:, i]) for i, task in enumerate(TASKS)}
    print("| finding | threshold | val sensitivity | val specificity | Youden's J | positives / negatives |")
    print("|---|---|---|---|---|---|")
    for task, r in findings.items():
        print(f"| {task} | {r['threshold']:.4f} | {r['sensitivity']:.3f} | {r['specificity']:.3f} | "
              f"{r['youden_j']:.3f} | {r['n_positive']} / {r['n_negative']} |")

    payload = {
        "description": "Decision thresholds for the 3-plane average probability, one per finding, "
                       "chosen to maximise Youden's J on the validation split.",
        "rule": "a finding is flagged when its averaged score is >= threshold",
        "split": SPLIT, "n_exams": len(exam_ids), "method": "youden_j",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "checkpoints": checkpoints, "findings": findings,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT}")
    print("Note: sensitivity and specificity above are measured on the same validation exams "
          "the thresholds were chosen on, so they are optimistic.")


if __name__ == "__main__":
    main()
