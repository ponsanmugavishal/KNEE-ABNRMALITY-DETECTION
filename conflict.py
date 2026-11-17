import os, glob, sys
sys.stdout.reconfigure(encoding="utf-8")
R = r"C:\mrnet"

def dump(path, start=1, end=None):
    print(f"\n===== {os.path.relpath(path, R)} =====")
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    for i, l in enumerate(lines[start - 1:end], start):
        print(f"{i}: {l}")

dump(R + r"\src\model.py", 1, 75)
dump(R + r"\src\dataset.py", 19, 100)
dump(R + r"\src\make_split.py", 1, 60)
dump(R + r"\runs\test_results.csv")
dump(R + r"\runs\thresholds.json")

print("\n===== epochs actually trained =====")
for f in sorted(glob.glob(R + r"\runs\v2_*_results.csv")):
    n = len(open(f, encoding="utf-8", errors="ignore").read().splitlines()) - 1
    print(f"{os.path.basename(f)}: {n} rows")
print("\n===== v2_sagittal_results.csv =====")
print(open(R + r"\runs\v2_sagittal_results.csv", encoding="utf-8").read()[:1500])