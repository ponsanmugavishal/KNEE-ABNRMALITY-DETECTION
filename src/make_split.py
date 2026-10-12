"""Split the 1,130 MRNet train exams into fit / test; the 120 valid exams become val.

Stratifies on the joint (abnormal, acl, meniscus) combination. Writes C:\\mrnet\\splits.csv only.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from dataset import ROOT, TASKS

LABELS = ROOT / "labels.csv"
OUT = ROOT / "splits.csv"
SEED = 42
TEST_SIZE = 226
MIN_MEMBERS = 2


def combo_key(row) -> str:
    return "".join(str(int(row[t])) for t in TASKS)


def merge_rare(combos: pd.Series) -> tuple[pd.Series, list[tuple[str, int, str]]]:
    """Merge combinations with < MIN_MEMBERS exams into the nearest well-populated one.

    Nearest = smallest Hamming distance over the three labels; ties go to the larger
    combination, then to the lexicographically smaller key.
    """
    counts = combos.value_counts()
    keep = counts[counts >= MIN_MEMBERS]
    if keep.empty:
        raise ValueError("no label combination has enough members to stratify on")
    merged, mapping = [], {}
    for key, n in counts[counts < MIN_MEMBERS].items():
        target = min(keep.index, key=lambda k: (sum(a != b for a, b in zip(key, k)), -keep[k], k))
        mapping[key] = target
        merged.append((key, int(n), target))
    return combos.replace(mapping), merged


def describe(df: pd.DataFrame, name: str) -> None:
    line = f"  {name:<5} n={len(df):>4}"
    for t in TASKS:
        pos = int(df[t].sum())
        line += f"   {t} {pos:>3} ({pos / len(df):6.1%})"
    print(line)


def main() -> None:
    labels = pd.read_csv(LABELS, dtype={"exam_id": str})
    if not labels["exam_id"].str.fullmatch(r"\d{4}").all():
        raise ValueError("labels.csv exam_id is not 4-digit zero-padded")

    train = labels[labels["split"] == "train"].reset_index(drop=True)
    valid = labels[labels["split"] == "valid"].reset_index(drop=True)
    print(f"labels.csv: {len(labels)} exams ({len(train)} train, {len(valid)} valid)")

    combos = train.apply(combo_key, axis=1)
    strata, merged = merge_rare(combos)
    print(f"\nJoint combinations ({'/'.join(TASKS)}) in train: "
          + ", ".join(f"{k}={v}" for k, v in combos.value_counts().sort_index().items()))
    if merged:
        for key, n, target in merged:
            print(f"  merged {key} ({n} exam{'s' if n != 1 else ''}) into {target} for stratification")
    else:
        print(f"  no combination has fewer than {MIN_MEMBERS} members; nothing merged")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    fit_idx, test_idx = next(sss.split(np.zeros(len(train)), strata))

    split = pd.Series("fit", index=train.index)
    split.iloc[test_idx] = "test"
    out = pd.concat([
        pd.DataFrame({"exam_id": train["exam_id"], "split": split}),
        pd.DataFrame({"exam_id": valid["exam_id"], "split": "val"}),
    ]).sort_values("exam_id").reset_index(drop=True)
    out.to_csv(OUT, index=False)
    print(f"\nSeed {SEED}. Wrote {OUT}")

    # Everything below is checked against the file as written.
    check = pd.read_csv(OUT, dtype={"exam_id": str}).merge(
        labels[["exam_id", *TASKS]], on="exam_id", how="left", validate="one_to_one")

    print("\nRows per split (expect fit 904 / test 226 / val 120):")
    for name in ["fit", "test", "val"]:
        print(f"  {name:<5} {int((check['split'] == name).sum())}")

    print("\nPositives per split:")
    for name in ["fit", "test", "val"]:
        describe(check[check["split"] == name], name)

    print(f"\nJoint combination counts ({'/'.join(TASKS)}):")
    print(f"  {'combo':<6} {'fit':>5} {'test':>5}  test share")
    check["combo"] = check.apply(combo_key, axis=1)
    table = pd.crosstab(check["combo"], check["split"])[["fit", "test"]]
    for key, row in table.iterrows():
        total = row["fit"] + row["test"]
        share = f"{row['test'] / total:.1%}" if total else "-"
        print(f"  {key:<6} {row['fit']:>5} {row['test']:>5}  {share:>9}")

    dupes = check["exam_id"][check["exam_id"].duplicated()]
    print(f"\nexam_ids in more than one split: {len(dupes)}"
          + (f" -> {sorted(dupes)[:10]}" if len(dupes) else ""))
    same = set(check["exam_id"]) == set(labels["exam_id"])
    print(f"Union equals all {labels['exam_id'].nunique()} exam_ids in labels.csv: {same}")
    if len(dupes) or not same or check["split"].isna().any():
        raise ValueError("splits.csv failed its integrity checks")


if __name__ == "__main__":
    main()
