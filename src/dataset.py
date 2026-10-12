"""PyTorch Dataset for MRNet volumes, one plane at a time."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("fit", "test", "val")
# fit and test are both carved out of the original MRNet train set, so they share its folder.
# SOURCE_SPLIT is the labels.csv split each one must come from, checked on load.
SPLIT_FOLDER = {"fit": "train_files", "test": "train_files", "val": "valid_files"}
SOURCE_SPLIT = {"fit": "train", "test": "train", "val": "valid"}
PLANES = ("axial", "coronal", "sagittal")
TASKS = ["abnormal", "acl", "meniscus"]

NUM_SLICES = 16
CROP = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def standardise_slices(volume: np.ndarray, n: int = NUM_SLICES) -> np.ndarray:
    """Return exactly n slices from a (num_slices, H, W) volume.

    More than n: n evenly spaced indices spanning the stack, symmetric about its middle.
    Fewer than n: pad both ends by repeating the edge slices.
    """
    count = volume.shape[0]
    if count > n:
        idx = np.linspace(0, count - 1, n).round().astype(int)
        return volume[idx]
    if count < n:
        before = (n - count) // 2
        after = n - count - before
        return np.pad(volume, ((before, after), (0, 0), (0, 0)), mode="edge")
    return volume


def centre_crop(volume: np.ndarray, size: int = CROP) -> np.ndarray:
    h, w = volume.shape[1:]
    if h < size or w < size:
        raise ValueError(f"slice size {h}x{w} is smaller than crop {size}")
    top, left = (h - size) // 2, (w - size) // 2
    return volume[:, top:top + size, left:left + size]


class MRNetDataset(Dataset):
    def __init__(self, split: str, plane: str,
                 labels_csv: Path | str = ROOT / "labels.csv",
                 data_root: Path | str = ROOT,
                 splits_csv: Path | str = ROOT / "splits.csv"):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if plane not in PLANES:
            raise ValueError(f"plane must be one of {PLANES}, got {plane!r}")

        splits = pd.read_csv(splits_csv, dtype={"exam_id": str})
        exams = splits.loc[splits["split"] == split, ["exam_id"]]
        if exams.empty:
            raise ValueError(f"no rows for split {split!r} in {splits_csv}")

        labels = pd.read_csv(labels_csv, dtype={"exam_id": str})
        df = exams.merge(labels, on="exam_id", how="left", validate="one_to_one")
        if df[TASKS].isna().any().any():
            missing = df.loc[df[TASKS].isna().any(axis=1), "exam_id"].tolist()
            raise ValueError(f"{split}: exams with no labels in {labels_csv}: {missing[:10]}")
        wrong_source = df.loc[df["split"] != SOURCE_SPLIT[split], "exam_id"].tolist()
        if wrong_source:
            raise ValueError(f"{split}: exams not from the original {SOURCE_SPLIT[split]!r} set "
                             f"(would be looked up in the wrong folder): {wrong_source[:10]}")
        df = df.sort_values("exam_id").reset_index(drop=True)

        self.split = split
        self.plane = plane
        self.plane_dir = Path(data_root) / SPLIT_FOLDER[split] / plane
        self.exam_ids = df["exam_id"].tolist()
        self.labels = torch.from_numpy(df[TASKS].to_numpy(dtype=np.float32))

    def __len__(self) -> int:
        return len(self.exam_ids)

    def path(self, idx: int) -> Path:
        return self.plane_dir / f"{self.exam_ids[idx]}.npy"

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        volume = np.load(self.path(idx))
        volume = centre_crop(standardise_slices(volume))

        image = torch.from_numpy(np.ascontiguousarray(volume)).float().div_(255.0)
        image = image.unsqueeze(1).expand(-1, 3, -1, -1)
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        return image, self.labels[idx]


if __name__ == "__main__":
    import random
    import time

    ds = MRNetDataset("fit", "sagittal")
    print(f"Dataset length: {len(ds)}")

    image, label = ds[0]
    print(f"\nItem 0 (exam {ds.exam_ids[0]}) image: shape {tuple(image.shape)}, dtype {image.dtype}")
    print(f"  min {image.min().item():.4f}, max {image.max().item():.4f}, mean {image.mean().item():.4f}")
    print(f"Item 0 label (abnormal, acl, meniscus): {label}")

    counts = np.array([np.load(ds.path(i), mmap_mode="r").shape[0] for i in range(len(ds))])
    print(f"\nRaw slice counts across {len(counts)} exams:")
    print(f"  min {counts.min()}, max {counts.max()}, median {np.median(counts):g}")
    print(f"  exams with fewer than {NUM_SLICES} slices: {(counts < NUM_SLICES).sum()}")

    picks = random.sample(range(len(ds)), 10)
    start = time.perf_counter()
    for i in picks:
        ds[i]
    elapsed = time.perf_counter() - start
    print(f"\nLoaded 10 random items in {elapsed:.3f} s ({elapsed / 10 * 1000:.1f} ms/item)")

    print("\nRaw slice counts per split and plane:")
    print(f"  {'split':<6} {'plane':<9} {'exams':>5} {'min':>4} {'max':>4} {'median':>6} "
          f"{'<' + str(NUM_SLICES):>4}")
    for split in SPLITS:
        for plane in PLANES:
            sub = MRNetDataset(split, plane)
            c = np.array([np.load(sub.path(i), mmap_mode="r").shape[0] for i in range(len(sub))])
            print(f"  {split:<6} {plane:<9} {len(sub):>5} {c.min():>4} {c.max():>4} "
                  f"{np.median(c):>6g} {(c < NUM_SLICES).sum():>4}")
