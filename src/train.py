"""Train MRNetModel on one plane.

Modes:
  full     normal training, validation every epoch, best checkpoint by macro AUROC
  overfit  first 10 training batches only, no validation, 50 epochs (loop sanity check)
  shuffle  training label rows randomly permuted, 5 epochs (leakage check: valid AUROC ~0.50);
           --shuffle-seed picks the permutation, results go to ..._shuffle_seed{N}_results.csv

Trains on the "fit" split and validates on "val" (splits.csv). The held-out "test" split is
never loaded here. Outputs are prefixed "v2_" so the first-round runs/ files stay untouched.
"""

import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from dataset import ROOT, TASKS, MRNetDataset
from model import MRNetModel

BACKBONE = "resnet50"
BATCH_SIZE = 4
PLANE = "sagittal"
EPOCHS = 20
LR = 1e-4
WEIGHT_DECAY = 1e-5
SEED = 42
NUM_WORKERS = 4
OVERFIT_BATCHES = 10
MODE_EPOCHS = {"full": EPOCHS, "overfit": 50, "shuffle": 5}
RUNS_DIR = ROOT / "runs"
RUN_PREFIX = "v2_"
TRAIN_SPLIT = "fit"
VAL_SPLIT = "val"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(dataset, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def train_one_epoch(model, loader, optimizer, scaler, loss_fn, device, use_amp) -> float:
    model.train()
    total, count = 0.0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            loss = loss_fn(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total += loss.item() * labels.size(0)
        count += labels.size(0)
    return total / count


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, use_amp) -> tuple[float, dict[str, float]]:
    model.eval()
    total, count = 0.0, 0
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(images)
        logits = logits.float()
        total += loss_fn(logits, labels).item() * labels.size(0)
        count += labels.size(0)
        all_probs.append(torch.sigmoid(logits).cpu())
        all_labels.append(labels.cpu())

    probs = torch.cat(all_probs).numpy()
    targets = torch.cat(all_labels).numpy()
    aucs = {task: roc_auc_score(targets[:, i], probs[:, i]) for i, task in enumerate(TASKS)}
    aucs["macro"] = float(np.mean([aucs[t] for t in TASKS]))
    return total / count, aucs


def append_row(path: Path, row: dict) -> None:
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plane", default=PLANE, choices=["axial", "coronal", "sagittal"])
    parser.add_argument("--mode", default="full", choices=list(MODE_EPOCHS))
    parser.add_argument("--epochs", type=int, default=None,
                        help="override the mode's default epoch count")
    parser.add_argument("--shuffle-seed", type=int, default=SEED,
                        help="seed for the label permutation in --mode shuffle only; "
                             "the training seed stays fixed")
    args = parser.parse_args()
    epochs = args.epochs or MODE_EPOCHS[args.mode]

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Diagnostic modes write to their own files so they never touch the real results/checkpoint.
    suffix = {"full": "", "overfit": "_overfit",
              "shuffle": f"_shuffle_seed{args.shuffle_seed}"}[args.mode]
    RUNS_DIR.mkdir(exist_ok=True)
    results_path = RUNS_DIR / f"{RUN_PREFIX}{args.plane}{suffix}_results.csv"
    best_path = RUNS_DIR / f"{RUN_PREFIX}{args.plane}_best.pt"

    print(f"Seed: {SEED}")
    print(f"Run {run_id}: mode={args.mode} plane={args.plane} backbone={BACKBONE} "
          f"batch={BATCH_SIZE} epochs={epochs} lr={LR} wd={WEIGHT_DECAY} device={device}")

    train_ds = MRNetDataset(TRAIN_SPLIT, args.plane)
    valid_ds = MRNetDataset(VAL_SPLIT, args.plane)

    if args.mode == "shuffle":
        # Row-wise: each exam receives another exam's whole (abnormal, acl, meniscus) triple,
        # so label prevalence and the coupling between the three labels are both preserved.
        true_labels = train_ds.labels.clone()
        perm = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(args.shuffle_seed))
        train_ds.labels = true_labels[perm]
        if not torch.equal(train_ds.labels.unique(dim=0, return_counts=True)[1],
                           true_labels.unique(dim=0, return_counts=True)[1]):
            raise RuntimeError("label permutation changed the joint label combinations")
        corr = [np.corrcoef(true_labels[:, i].numpy(), train_ds.labels[:, i].numpy())[0, 1]
                for i in range(len(TASKS))]
        print(f"Training label rows permuted across exams (shuffle seed {args.shuffle_seed})")
        print("Permuted-vs-true label correlation: "
              + "  ".join(f"{t} {c:+.4f}" for t, c in zip(TASKS, corr)))

    if args.mode == "overfit":
        train_data = Subset(train_ds, range(OVERFIT_BATCHES * BATCH_SIZE))
        valid_loader = None
    else:
        train_data = train_ds
        valid_loader = make_loader(valid_ds, shuffle=False, seed=SEED)
    train_loader = make_loader(train_data, shuffle=True, seed=SEED)
    print(f"Train ({TRAIN_SPLIT}) exams: {len(train_data)} ({len(train_loader)} batches); "
          f"valid ({VAL_SPLIT}) exams: {len(valid_ds) if valid_loader else 0}")
    print(f"Results: {results_path}")

    model = MRNetModel(BACKBONE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    loss_fn = nn.BCEWithLogitsLoss()

    best_macro = -1.0
    if use_amp:
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, loss_fn, device, use_amp)

        row = {"run_id": run_id, "mode": args.mode, "epoch": epoch, "train_loss": round(train_loss, 6)}
        if args.mode == "shuffle":
            row["shuffle_seed"] = args.shuffle_seed
        line = f"Epoch {epoch:>3}/{epochs}  train_loss {train_loss:.4f}"

        if valid_loader is not None:
            valid_loss, aucs = evaluate(model, valid_loader, loss_fn, device, use_amp)
            row["valid_loss"] = round(valid_loss, 6)
            row.update({f"auc_{k}": round(v, 6) for k, v in aucs.items()})
            line += (f"  valid_loss {valid_loss:.4f}  AUROC "
                     + "  ".join(f"{k} {v:.4f}" for k, v in aucs.items()))

        elapsed = time.perf_counter() - start
        row["seconds"] = round(elapsed, 1)
        append_row(results_path, row)

        if args.mode == "full" and aucs["macro"] > best_macro:
            best_macro = aucs["macro"]
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "macro_auroc": best_macro,
                "aucs": aucs,
                "config": {"backbone": BACKBONE, "plane": args.plane, "batch_size": BATCH_SIZE,
                           "lr": LR, "weight_decay": WEIGHT_DECAY, "seed": SEED, "run_id": run_id,
                           "train_split": TRAIN_SPLIT, "val_split": VAL_SPLIT},
            }, best_path)
            line += "  [saved best]"

        print(f"{line}  ({elapsed:.0f}s)", flush=True)

        if epoch == 1 and use_amp:
            peak = torch.cuda.max_memory_allocated() / 1024**3
            reserved = torch.cuda.max_memory_reserved() / 1024**3
            print(f"Peak VRAM after epoch 1: {peak:.2f} GB allocated, {reserved:.2f} GB reserved")

    if args.mode == "full":
        print(f"\nBest macro AUROC {best_macro:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
