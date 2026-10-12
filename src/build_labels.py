"""Build C:\\mrnet\\labels.csv from the six MRNet label CSVs.

The source CSVs have no header. Their first line is a real exam row mangled
into the form "_ID","_label" (e.g. "_0000","_1" = exam 0000, label 1), so every
file is read with header=None and every field is cleaned of quotes and a
leading underscore.
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "labels.csv"
SPLITS = {"train": (0, 1129), "valid": (1130, 1249)}
TASKS = ["abnormal", "acl", "meniscus"]
PLANES = ["axial", "coronal", "sagittal"]


def clean(value: str) -> str:
    return value.strip().strip('"').removeprefix("_")


def read_label_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    if df.shape[1] != 2:
        raise ValueError(f"{path.name}: expected 2 columns, found {df.shape[1]}")
    raw_lines = sum(1 for line in path.read_text().splitlines() if line.strip())
    if len(df) != raw_lines:
        raise ValueError(f"{path.name}: parsed {len(df)} rows but file has {raw_lines} non-empty lines")

    ids = df[0].map(clean)
    labels = df[1].map(clean)

    bad_ids = ids[~ids.str.fullmatch(r"\d{4}")]
    if not bad_ids.empty:
        raise ValueError(f"{path.name}: exam IDs not 4-digit strings: {bad_ids.tolist()[:10]}")
    bad_labels = labels[~labels.isin(["0", "1"])]
    if not bad_labels.empty:
        raise ValueError(f"{path.name}: labels not 0/1: {bad_labels.tolist()[:10]}")
    dupes = ids[ids.duplicated()]
    if not dupes.empty:
        raise ValueError(f"{path.name}: duplicate exam IDs: {dupes.tolist()[:10]}")

    return pd.Series(labels.astype(int).values, index=ids.values, name=path.stem)


def build_split(split: str) -> pd.DataFrame:
    series = {task: read_label_csv(ROOT / f"{split}_{task}.csv") for task in TASKS}

    id_sets = {task: set(s.index) for task, s in series.items()}
    reference = id_sets[TASKS[0]]
    for task in TASKS[1:]:
        if id_sets[task] != reference:
            only_ref = sorted(reference - id_sets[task])[:10]
            only_task = sorted(id_sets[task] - reference)[:10]
            raise ValueError(
                f"{split}: exam IDs differ between {TASKS[0]} and {task} "
                f"(only in {TASKS[0]}: {only_ref}; only in {task}: {only_task})"
            )

    lo, hi = SPLITS[split]
    out_of_range = sorted(i for i in reference if not lo <= int(i) <= hi)
    if out_of_range:
        raise ValueError(f"{split}: exam IDs outside {lo:04d}-{hi:04d}: {out_of_range[:10]}")

    df = pd.DataFrame(series)
    df.index.name = "exam_id"
    df = df.reset_index()
    df.insert(1, "split", split)
    return df


def main() -> None:
    labels = pd.concat([build_split(s) for s in SPLITS], ignore_index=True)
    labels = labels.sort_values("exam_id").reset_index(drop=True)
    labels = labels[["exam_id", "split", *TASKS]]

    if labels["exam_id"].duplicated().any():
        raise ValueError("exam IDs appear in more than one split")

    labels.to_csv(OUT, index=False)
    print(f"Wrote {OUT}")

    # Re-read with exam_id forced to string to confirm the padding survives a round trip.
    check = pd.read_csv(OUT, dtype={"exam_id": str})
    if not check["exam_id"].str.fullmatch(r"\d{4}").all():
        raise ValueError("exam_id lost its 4-digit zero padding in labels.csv")

    print(f"\nTotal rows: {len(check)} (expect 1250)")
    for split in SPLITS:
        part = check[check["split"] == split]
        print(f"\n{split}: {len(part)} rows (expect {'1130' if split == 'train' else '120'})")
        for task in TASKS:
            pos = int(part[task].sum())
            print(f"  {task:<9} positive {pos:>4} / {len(part)}  ({pos / len(part):.1%})")

    print()
    for exam_id in ["0000", "1130"]:
        row = check[check["exam_id"] == exam_id]
        status = "present" if len(row) == 1 else "MISSING"
        print(f"exam {exam_id}: {status}")
        if len(row) == 1:
            print("  " + row.to_string(index=False).replace("\n", "\n  "))

    missing = []
    for exam_id, split in zip(check["exam_id"], check["split"]):
        absent = [p for p in PLANES if not (ROOT / f"{split}_files" / p / f"{exam_id}.npy").is_file()]
        if absent:
            missing.append((exam_id, split, absent))
    print(f"\nExams without a .npy in all three planes: {len(missing)}")
    for exam_id, split, absent in missing:
        print(f"  {exam_id} ({split}): missing {', '.join(absent)}")


if __name__ == "__main__":
    main()
