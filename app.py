"""Gradio demo for the MRNet 3-plane ensemble (v2 checkpoints). Inference only.

Run from the project root:  python app.py

Two ways in: pick a held-out test exam from the dropdown (read straight from train_files in
Python, never through Gradio file serving), or upload up to three .npy files. The output is a
structured report built only from the three model outputs, runs/thresholds.json and
runs/test_results.csv, shown on screen and offered as a PDF.
"""

import atexit
import base64
import hashlib
import html
import io
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (Flowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)
from reportlab.platypus import Image as RLImage

from dataset import (IMAGENET_MEAN, IMAGENET_STD, NUM_SLICES, PLANES, TASKS, MRNetDataset,
                     centre_crop, standardise_slices)
from model import MRNetModel

RUNS_DIR = ROOT / "runs"
TRAIN_FILES = ROOT / "train_files"   # test-split exams live here; read in Python only
EXAMPLES_DIR = ROOT / "examples"     # copies of 3 test exams; the only folder Gradio may serve
CKPT = "v2_{plane}_best.pt"
FINDINGS = {"abnormal": "Abnormality", "acl": "ACL tear", "meniscus": "Meniscus tear"}
EXPECTED_HW = (256, 256)
MAX_FILES = len(PLANES)
MAX_FILE_SIZE = "50mb"
HOST, PORT = "127.0.0.1", 7860
DISCLAIMER = "Research prototype — not a medical device. Not for clinical diagnosis."
# Test-split exams copied to examples/ as {exam}_{plane}.npy: the lowest-ID test exam that is
# normal (0012), abnormal + ACL tear (0046), and abnormal + meniscus tear (0019).
EXAMPLE_EXAMS = ["0012", "0046", "0019"]

# Confidence bands. The decision threshold T of each finding (runs/thresholds.json, fixed on
# the validation set) is the only decision rule, and the bands are defined relative to it:
#   score >= T + BAND_MARGIN   clear signs
#   T <= score < T + margin    signs present, near the decision point
#   T - margin <= score < T    uncertain, just below the decision point
#   score < T - margin         not detected
BAND_MARGIN = 0.15
BANDS = {"clear": "clear signs", "near": "signs present, near the decision point",
         "uncertain": "uncertain, just below the decision point", "none": "not detected"}
DISAGREEMENT = 0.4

# Plain-language wording. One lead sentence per finding and band.
LEAD = {
    "abnormal": {
        "clear": "The model sees clear signs of something unusual in this scan.",
        "near": "The model sees signs of something unusual in this scan, but the score is close "
                "to the decision point.",
        "uncertain": "The model is uncertain whether this scan shows anything unusual: the score "
                     "is just below the decision point.",
        "none": "The model did not detect anything unusual in this scan.",
    },
    "acl": {
        "clear": "The model sees clear signs of an ACL tear in this scan.",
        "near": "The model sees signs of an ACL tear in this scan, but the score is close to the "
                "decision point.",
        "uncertain": "The model is uncertain whether this scan shows an ACL tear: the score is "
                     "just below the decision point.",
        "none": "The model did not detect an ACL tear in this scan.",
    },
    "meniscus": {
        "clear": "The model sees clear signs of a meniscus tear in this scan.",
        "near": "The model sees signs of a meniscus tear in this scan, but the score is close to "
                "the decision point.",
        "uncertain": "The model is uncertain whether this scan shows a meniscus tear: the score "
                     "is just below the decision point.",
        "none": "The model did not detect a meniscus tear in this scan.",
    },
}
# What each term means, shown once where the finding first appears.
EXPLAIN = {
    "abnormal": "“Abnormality” means anything unusual in the scan, not a specific problem.",
    "acl": "The ACL is a ligament inside the knee.",
    "meniscus": "The meniscus is cartilage that cushions the knee joint.",
}
# "What the model found": one plain sentence per finding that reaches its decision threshold.
FOUND = {"abnormal": "Signs of an abnormality (something unusual).",
         "acl": "Signs of an ACL tear.", "meniscus": "Signs of a meniscus tear."}
NOTHING_FOUND = ("The model did not detect any of the three things it checks for. Other knee problems "
                 "may still be present, because it cannot detect anything else.")
CHECKED_FOR = "Checked for: abnormality, ACL tear, meniscus tear."
AS_NOUN = {"abnormal": "an abnormality", "acl": "an ACL tear", "meniscus": "a meniscus tear"}
# (positive case, negative case) for the "ranked X above Y" track-record sentence.
RANKED = {"abnormal": ("a scan with an abnormality", "a scan without one"),
          "acl": ("a torn ACL", "an intact one"),
          "meniscus": ("a torn meniscus", "an intact one")}
SCORE_GUIDE = ("Scores run from 0 to 1. Each finding has its own decision threshold T. A score of "
               f"T + {BAND_MARGIN:.2f} or more is “clear signs”; from T up to T + {BAND_MARGIN:.2f} is “signs "
               f"present, near the decision point”; from T − {BAND_MARGIN:.2f} up to T is “uncertain, just "
               f"below the decision point”; below T − {BAND_MARGIN:.2f} is “not detected”.")
SCOPE_TEXT = [
    "The model checks for only three things: anything unusual (an abnormality), an ACL tear "
    "and a meniscus tear.",
    "The highlighted areas show where the model looked, not a confirmed location: the model was "
    "never trained or tested on locating problems, and the highlight is coarse.",
    "It does not say how bad a problem is or what kind it is.",
    "It cannot detect any other knee problem.",
    "A finding is listed as found when its score reaches a threshold. The thresholds were fixed "
    "beforehand on a separate validation set of 120 scans, not on the test scans.",
    "The bands (“clear signs”, “uncertain” and so on) have edges defined relative to each "
    "finding’s threshold, which was fixed on the validation set. They are not fixed probability "
    "cut-offs, so the same score can mean different things for different findings.",
    "The scores are not true probabilities: a score of 0.80 does not mean an 80% chance "
    "(the scores are uncalibrated; see the README for the calibration error).",
    "It was tested on 226 scans it had not seen before, all from a single institution, and "
    "has not been checked on scans from anywhere else.",
]

# Palette: cool neutrals, one deep teal for actions, one warm colour kept for cautions and for
# the highlight on scan images (where it stands out against greyscale).
# Text contrast: INK is 15.1:1 on BG, 16.3:1 on SURFACE, 13.6:1 on SOFT, 14.7:1 on WARM_SOFT;
# MUTED is 6.8:1 on BG, 7.3:1 on SURFACE, 6.1:1 on SOFT; ON_DARK is 12.9:1 on BRAND and 5.8:1
# on PRIMARY; ON_DARK_SOFT is 8.8:1 on BRAND. WARM is used for borders and icons, not text.
BG, SURFACE, SOFT, LINE = "#F4F7F9", "#FFFFFF", "#E4ECF1", "#B9C7D2"
INK, MUTED = "#12222B", "#465966"
BRAND, PRIMARY = "#0B3040", "#0E6B75"
ON_DARK, ON_DARK_SOFT = "#F4F7F9", "#B7D3DA"
WARM, WARM_SOFT, HEAT = "#C2570C", "#FFF1E0", "#FF9A1F"
# Shown above the "where the model looked" highlights, which appear only for findings that
# are present (at or above their decision threshold).
WHERE_NOTE = ("The orange areas are the parts of the image that raised this score the most. This "
              "is a rough guide to where the model looked, not a confirmed location of a problem.")
# Short label for each band, shown as a chip.
CHIP = {"clear": "Clear signs", "near": "Signs present", "uncertain": "Uncertain",
        "none": "Not detected"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


class InputError(ValueError):
    """A problem with the supplied input, shown to the user as-is."""


# --------------------------------------------------------------------------- model + data

def load_models() -> dict[str, torch.nn.Module]:
    models = {}
    for plane in PLANES:
        ckpt = torch.load(RUNS_DIR / CKPT.format(plane=plane), map_location="cpu", weights_only=False)
        model = MRNetModel(ckpt["config"]["backbone"])
        model.load_state_dict(ckpt["model"])
        models[plane] = model.to(DEVICE).eval()
        print(f"Loaded {CKPT.format(plane=plane)} (epoch {ckpt['epoch']}, "
              f"val macro AUROC {ckpt['macro_auroc']:.4f})")
    return models


def preprocess(volume: np.ndarray) -> torch.Tensor:
    """Identical to MRNetDataset.__getitem__: 16 slices, 224 centre crop, ImageNet normalisation."""
    volume = centre_crop(standardise_slices(volume))
    image = torch.from_numpy(np.ascontiguousarray(volume)).float().div_(255.0)
    image = image.unsqueeze(1).expand(-1, 3, -1, -1)
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def load_volume(path: str | Path, plane: str) -> np.ndarray:
    name = Path(path).name
    if not name.lower().endswith(".npy"):
        raise InputError(f"{plane}: '{name}' is not a .npy file.")
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise InputError(f"{plane}: '{name}' is not a valid NumPy .npy file.")
    try:
        # allow_pickle=False: a supplied .npy must never be able to run code when loaded.
        volume = np.load(path, allow_pickle=False)
    except ValueError as e:
        if "pickle" in str(e).lower():
            raise InputError(f"{plane}: '{name}' contains Python objects; only plain numeric "
                             f"arrays are accepted.") from None
        raise InputError(f"{plane}: '{name}' could not be read as a NumPy array.") from None
    except Exception:
        raise InputError(f"{plane}: '{name}' could not be read as a NumPy array.") from None

    if not isinstance(volume, np.ndarray) or volume.dtype.kind not in "uif":
        raise InputError(f"{plane}: '{name}' must hold a numeric array (got dtype {volume.dtype}).")
    if volume.ndim != 3 or volume.shape[1:] != EXPECTED_HW:
        raise InputError(f"{plane}: '{name}' has shape {volume.shape}; expected "
                         f"(N, {EXPECTED_HW[0]}, {EXPECTED_HW[1]}).")
    if volume.shape[0] < NUM_SLICES:
        raise InputError(f"{plane}: '{name}' has {volume.shape[0]} slices; at least "
                         f"{NUM_SLICES} are required.")
    if not np.isfinite(volume).all():
        raise InputError(f"{plane}: '{name}' contains NaN or infinite values.")
    lo, hi = float(volume.min()), float(volume.max())
    if lo < 0 or hi > 255:
        raise InputError(f"{plane}: '{name}' has values from {lo:g} to {hi:g}; expected 8-bit "
                         f"intensities in 0-255, as in the MRNet .npy files.")
    return volume


@torch.inference_mode()
def predict_volume(model: torch.nn.Module, volume: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return (probabilities, where-the-model-looked maps) from one unchanged forward pass.

    A read-only hook copies the last convolutional feature maps while the model runs; the model,
    its weights and its output are untouched. Because the head is "average each slice, take the
    maximum across slices, then a linear layer", every finding's score splits exactly into
    per-slice, per-location parts (a class activation map). For each finding this keeps the
    slice that added most to the score and a coarse 7x7 map of where on that slice.
    """
    x = preprocess(volume).unsqueeze(0).to(DEVICE)
    captured = {}
    hook = model.backbone.layer4.register_forward_hook(
        lambda module, inputs, output: captured.__setitem__("maps", output))
    try:
        with torch.amp.autocast(DEVICE.type, enabled=USE_AMP):
            logits = model(x)
    finally:
        hook.remove()
    probs = torch.sigmoid(logits.float()).squeeze(0).cpu().numpy()

    maps = captured["maps"].float()                       # (slices, channels, 7, 7)
    per_slice = maps.mean(dim=(2, 3))                     # what the max-pool compares
    winner = torch.nn.functional.one_hot(per_slice.argmax(dim=0), maps.shape[0]).T.float()
    weight = model.classifier.weight.float()              # (findings, channels)
    contribution = torch.einsum("kc,sc->ks", weight, per_slice * winner)
    rebuilt = contribution.sum(dim=1) + model.classifier.bias.float()
    error = float((rebuilt - logits.float().squeeze(0)).abs().max())

    used = centre_crop(standardise_slices(volume))
    original_index = standardise_slices(np.arange(volume.shape[0])[:, None, None])[:, 0, 0]
    where = {"error": error}
    for k, task in enumerate(TASKS):
        s = int(contribution[k].argmax())
        cam = torch.einsum("c,chw->hw", weight[k] * winner[s], maps[s]).clamp(min=0)
        heat = None
        if float(cam.max()) > 0:
            cam = torch.nn.functional.interpolate(cam[None, None], size=used.shape[1:],
                                                  mode="bilinear", align_corners=False)[0, 0]
            heat = (cam / cam.max()).cpu().numpy()
        where[task] = {"slice": int(original_index[s]), "count": int(volume.shape[0]),
                       "image": np.clip(used[s], 0, 255).astype(np.uint8), "heat": heat}
    return probs, where


def highlight_png(image: np.ndarray, heat: np.ndarray | None) -> str:
    """Base64 PNG of a slice with the areas that raised the score tinted in the highlight colour."""
    rgb = np.repeat(image[:, :, None].astype(np.float32), 3, axis=2)
    if heat is not None:
        # Fade in above 20% of the peak so faint, widespread activation does not tint everything.
        alpha = (np.clip((heat - 0.2) / 0.8, 0, 1) ** 0.8 * 0.72)[:, :, None]
        colour = np.array([int(HEAT[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
        rgb = rgb * (1 - alpha) + colour * alpha
    buf = io.BytesIO()
    Image.fromarray(rgb.round().astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def middle_slice_preview(volume: np.ndarray) -> tuple[str, str]:
    """Base64 PNG of the middle of the 16 slices the model receives, plus a caption.

    Embedded in the report as a data URI, so no image file is written or served.
    """
    mid = NUM_SLICES // 2
    used = centre_crop(standardise_slices(volume))
    # Which original slice that is: run the same slice selection over the slice indices.
    index = int(standardise_slices(np.arange(volume.shape[0])[:, None, None])[mid, 0, 0])
    buf = io.BytesIO()
    Image.fromarray(np.clip(used[mid], 0, 255).astype(np.uint8)).save(buf, format="PNG")
    caption = (f"slice {index + 1} of {volume.shape[0]} (middle of the {NUM_SLICES} slices used, "
               f"{used.shape[1]}×{used.shape[2]} centre crop)")
    return base64.b64encode(buf.getvalue()).decode("ascii"), caption


# --------------------------------------------------------------------------- upload handling

def plane_in(text: str) -> str | None:
    """The plane named in text, if exactly one is."""
    hits = [p for p in PLANES if p in text.lower()]
    return hits[0] if len(hits) == 1 else None


def assign_planes(paths: list[str]) -> tuple[list[dict], list[str]]:
    """Map uploaded files to planes: by filename, else by a parent folder name, else by position."""
    rows, taken = [], {}
    for path in paths:
        p = Path(path)
        plane, how = plane_in(p.stem), "filename"
        if plane is None:
            for folder in reversed(p.parent.parts):
                plane = plane_in(folder)
                if plane is not None:
                    how = f"folder name '{folder}'"
                    break
        if plane is not None:
            if plane in taken:
                raise InputError(f"Two files both look like the {plane} plane: '{taken[plane]}' and "
                                 f"'{p.name}'. Supply at most one file per plane.")
            taken[plane] = p.name
        rows.append({"path": str(p), "name": p.name, "plane": plane, "how": how if plane else None})

    warnings = []
    free = [pl for pl in PLANES if pl not in taken]
    fallback = []
    for row in rows:
        if row["plane"] is None:
            row["plane"], row["how"] = free.pop(0), "position (fallback)"
            fallback.append(f"'{row['name']}' → {row['plane']}")
    if fallback:
        warnings.append("Positional fallback used: " + "; ".join(fallback) + ". The plane could not "
                        "be read from the file or folder name, so these files were assigned to the "
                        "remaining planes in the order axial, coronal, sagittal. Check the mapping — "
                        "a file given to the wrong plane's model produces meaningless scores.")

    digests = {}
    for row in rows:
        digests.setdefault(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest(), []).append(row)
    for same in digests.values():
        if len(same) > 1:
            warnings.append("Byte-identical files: " + " and ".join(
                f"'{r['name']}' ({r['plane']})" for r in same)
                + ". The same series was supplied for more than one plane.")
    return rows, warnings


# --------------------------------------------------------------------------- report

def band_edges(task: str) -> tuple[float, float, float]:
    """(T - margin, T, T + margin) for one finding."""
    t = THRESHOLDS[task]["threshold"]
    return t - BAND_MARGIN, t, t + BAND_MARGIN


def band(task: str, score: float) -> str:
    """The band of a score, relative to that finding's own decision threshold."""
    low, t, high = band_edges(task)
    if score >= high:
        return "clear"
    if score >= t:
        return "near"
    if score >= low:
        return "uncertain"
    return "none"


def decide(task: str, score: float) -> str:
    """The reported decision, read straight off the band: "found" at or above the threshold,
    "uncertain" in the band immediately below it, otherwise "none"."""
    return {"clear": "found", "near": "found", "uncertain": "uncertain", "none": "none"}[band(task, score)]


def band_edges_sentence(task: str) -> str:
    """Each finding's T and the band edges that follow from it, for the technical detail."""
    low, t, high = band_edges(task)
    clear = (f"{BANDS['clear']} from {high:.2f}" if high <= 1
             else f"{BANDS['clear']} would need {high:.2f}, which no score can reach (scores stop at 1.00)")
    near = f"{BANDS['near']} {t:.2f} to {min(high, 1):.2f}"
    if low > 0:
        below = f"{BANDS['uncertain']} {low:.2f} to {t:.2f}; {BANDS['none']} below {low:.2f}"
    else:
        below = f"{BANDS['uncertain']} 0.00 to {t:.2f}; “{BANDS['none']}” cannot occur"
    return f"Threshold T = {t:.2f}. Bands for this finding: {clear}; {near}; {below}."


def threshold_sentence(task: str, score: float) -> str:
    r = THRESHOLDS[task]
    outcome = {"found": "This score reaches it, so the finding is listed under “What the model found”.",
               "uncertain": f"This score is less than {BAND_MARGIN:.2f} below it, so the finding is listed "
                            "as uncertain.",
               "none": "This score is well below it, so the finding is not listed."}[decide(task, score)]
    return (f"Decision threshold {r['threshold']:.2f}, fixed on the validation set (there: sensitivity "
            f"{r['sensitivity']:.2f}, specificity {r['specificity']:.2f}). {outcome}")


def truth_marker(task: str, score: float, label: int) -> tuple[str, str]:
    """(symbol, text). Found = the model says yes, not listed = no, uncertain = no call."""
    decision = decide(task, score)
    if decision == "uncertain":
        return "–", "no call (uncertain)"
    correct = (decision == "found") == bool(label)
    return ("✓", "correct") if correct else ("✗", "incorrect")


def truth_sentence(task: str, score: float, label: int) -> tuple[str, str]:
    """(symbol, plain sentence) comparing the model's call with the recorded label."""
    symbol, verdict = truth_marker(task, score, label)
    state = "present" if label else "absent"
    if verdict == "correct":
        outcome = "The model was right."
    elif verdict == "incorrect":
        outcome = "The model missed it." if label else "The model was wrong to suspect it."
    else:
        outcome = "The model did not commit either way."
    return symbol, f"The recorded answer for this scan is that {AS_NOUN[task]} is {state}. {outcome}"


def fmt_auroc(method: str, label: str) -> str:
    r = TEST_RESULTS.loc[(method, label)]
    return f"{r['auroc']:.3f} (95% CI {r['auroc_ci_low']:.3f}–{r['auroc_ci_high']:.3f})"


def out_of_100(method: str, label: str) -> int:
    return int(round(float(TEST_RESULTS.loc[(method, label), "auroc"]) * 100))


def track_record(task: str, used: list[str]) -> tuple[str, str]:
    """(plain sentence, exact figure) for how well the model ranked this finding on the test scans."""
    pos, neg = RANKED[task]
    n = len(TEST_TRUTH)
    full = f"test AUROC, 3-plane average: {fmt_auroc('average', task)}"
    if len(used) == len(PLANES):
        return (f"On {n} scans it had not seen before, the model ranked {pos} above {neg} about "
                f"{out_of_100('average', task)} times out of 100.", f"Exact figure — {full}.")
    if len(used) == 1:
        return (f"On {n} scans it had not seen before, the {used[0]} view on its own ranked {pos} "
                f"above {neg} about {out_of_100(used[0], task)} times out of 100.",
                f"Exact figure — test AUROC, {used[0]} model alone: {fmt_auroc(used[0], task)}; {full}.")
    return (f"With all three views, on {n} scans it had not seen before, the model ranked {pos} "
            f"above {neg} about {out_of_100('average', task)} times out of 100. No such figure was "
            f"measured for the two views used here.", f"Exact figure — {full}.")


def disagreements(probs: dict, used: list[str]) -> dict[str, tuple[str, float, str, float]]:
    """task -> (highest view, its score, lowest view, its score) where views differ by > 0.4."""
    out = {}
    for i, task in enumerate(TASKS):
        scores = {p: float(probs[p][i]) for p in used}
        if len(scores) > 1 and max(scores.values()) - min(scores.values()) > DISAGREEMENT:
            hi, lo = max(scores, key=scores.get), min(scores, key=scores.get)
            out[task] = (hi, scores[hi], lo, scores[lo])
    return out


def finding_facts(ctx: dict) -> list[dict]:
    """Everything the report says about each finding, computed once for the screen and the PDF."""
    used, probs, avg, truth = ctx["used"], ctx["probs"], ctx["average"], ctx["truth"]
    disagree = disagreements(probs, used)
    facts = []
    for i, task in enumerate(TASKS):
        score = float(avg[i])
        plain, exact = track_record(task, used)
        fact = {
            "task": task, "name": FINDINGS[task], "score": score, "band": band(task, score),
            "decision": decide(task, score), "threshold": THRESHOLDS[task]["threshold"],
            "lead": LEAD[task][band(task, score)], "explain": EXPLAIN[task],
            "track": plain, "exact": exact, "threshold_line": threshold_sentence(task, score),
            "statement": f"Band: {BANDS[band(task, score)]} — combined score {score:.2f}",
            "edges_line": band_edges_sentence(task), "edges": band_edges(task),
            "views": [(plane, float(probs[plane][i])) for plane in used],
            "truth": None, "disagree": None, "where": [],
        }
        if truth is not None:
            symbol, sentence = truth_sentence(task, score, truth[task])
            fact["truth"] = {"symbol": symbol, "sentence": sentence,
                             "verdict": truth_marker(task, score, truth[task])[1]}
        if task in disagree:
            hi, hi_s, lo, lo_s = disagree[task]
            fact["disagree"] = (f"The views disagree here: the {hi} view scored {hi_s:.2f} and the {lo} "
                                f"view scored {lo_s:.2f}. Treat this result with extra caution.")
        # Where the model looked: one highlighted slice per view, only for a finding that is
        # present (a map of something the model did not find would point at nothing meaningful).
        if fact["decision"] == "found":
            for plane in used:
                spot = ctx["where"][plane][task]
                caption = (f"slice {spot['slice'] + 1} of {spot['count']}, the slice that added most "
                           f"to this view’s score ({float(probs[plane][i]):.2f})")
                if spot["heat"] is None:
                    caption += "; nothing on it raised the score"
                fact["where"].append({"plane": plane, "caption": caption,
                                      "short": (f"slice {spot['slice'] + 1} of {spot['count']} (this view’s "
                                                f"score {float(probs[plane][i]):.2f})"),
                                      "png": highlight_png(spot["image"], spot["heat"])})
        facts.append(fact)
    return facts


def could_not_decide(facts: list[dict]) -> str:
    names = [f["name"].lower().replace("acl", "ACL") for f in facts if f["decision"] == "uncertain"]
    return "The model could not decide about: " + ", ".join(names) + "."


def few_views_warning(used: list[str]) -> str | None:
    missing = [p for p in PLANES if p not in used]
    if not missing:
        return None
    return (f"Only {len(used)} of the 3 views of the knee {'was' if len(used) == 1 else 'were'} "
            f"supplied (missing: {', '.join(missing)}). These results are less reliable, because "
            f"the model expects all three views.")


TRUTH_RULE = ("How right or wrong is decided: a finding listed under “What the model found” counts "
              "as the model saying yes, one that is not listed as saying no; a finding listed as "
              "uncertain makes no call.")
BAR_KEY = (f"On each bar the dark tick is the decision threshold T; the lighter ticks are "
           f"T − {BAND_MARGIN:.2f} and T + {BAND_MARGIN:.2f}.")
NO_DETAIL = ("No finding reached its decision threshold, so there is no per-finding detail to show.")


def build_report(ctx: dict) -> str:
    """The on-screen report. Everything comes from the model scores, thresholds.json and
    test_results.csv. Only findings that are present get a detail card; the rest sit in a
    collapsed section."""
    used, facts = ctx["used"], ctx["facts"]
    present = [f for f in facts if f["decision"] == "found"]
    uncertain = [f for f in facts if f["decision"] == "uncertain"]
    others = [f for f in facts if f["decision"] != "found"]
    e = html.escape

    def meter(score: float, edges: tuple[float, float, float]) -> str:
        low, t, high = edges
        ticks = "".join(f'<i style="left:{edge * 100:.1f}%"></i>' for edge in (low, high) if 0 < edge < 1)
        ticks += f'<i class="kx-threshold" style="left:{t * 100:.1f}%"></i>'
        return f'<span class="kx-meter">{ticks}<b style="width:{score * 100:.1f}%"></b></span>'

    def chip(name: str) -> str:
        kind = {"clear": "yes", "near": "yes", "uncertain": "unsure", "none": "no"}[name]
        return f'<span class="kx-chip kx-chip-{kind}">{e(CHIP[name])}</span>'

    def alert(body: str, strong: str = "") -> str:
        lead = f"<b>{e(strong)}</b> " if strong else ""
        return (f'<div class="kx-alert"><span class="kx-alert-icon">⚠️</span>'
                f'<span>{lead}{e(body)}</span></div>')

    def bar_row(label: str, score: float, edges: tuple, main: bool = False) -> str:
        return (f'<div class="kx-row{" kx-row-main" if main else ""}"><span class="kx-row-label">'
                f'{e(label)}</span>{meter(score, edges)}<span class="kx-num">{score:.2f}</span></div>')

    def card(f: dict) -> str:
        c = [f'<article class="kx-finding"><div class="kx-finding-head"><span class="kx-finding-name">'
             f'{e(f["name"])}</span>{chip(f["band"])}</div><p class="kx-lead">{e(f["lead"])}</p>'
             f'<p class="kx-explain">{e(f["explain"])}</p>']
        if f["truth"]:
            c.append(f'<p class="kx-truth"><b class="kx-mark">{f["truth"]["symbol"]}</b> '
                     f'{e(f["truth"]["sentence"])}</p>')
        if f["disagree"]:
            c.append(alert(f["disagree"]))
        c.append(f'<p class="kx-track">{e(f["track"])}</p>')
        if f["where"]:
            c.append('<div class="kx-where"><div class="kx-where-title">Where the model looked</div>'
                     f'<p class="kx-small">{e(WHERE_NOTE)}</p><div class="kx-where-grid">')
            for w in f["where"]:
                c.append(f'<figure><img alt="{e(w["plane"])} view with the areas that raised the '
                         f'{e(f["name"].lower())} score highlighted" src="data:image/png;base64,'
                         f'{w["png"]}"><figcaption><b>{e(w["plane"])} view</b> — {e(w["caption"])}'
                         '</figcaption></figure>')
            c.append('</div><div class="kx-heat-key"><span>less</span><i></i><span>more influence on '
                     'the score</span></div></div>')
        c.append('<div class="kx-tech"><div class="kx-tech-title">Technical detail</div>'
                 f'<p class="kx-small">{e(f["statement"])}</p>'
                 f'<p class="kx-small">{e(f["threshold_line"])}</p>'
                 f'<p class="kx-small">{e(f["edges_line"])}</p>')
        if len(used) > 1:
            c.append(bar_row(f"All {len(used)} views combined", f["score"], f["edges"], main=True))
        for plane, view_score in f["views"]:
            c.append(bar_row(f"{plane} view", view_score, f["edges"], main=len(used) == 1))
        c.append(f'<p class="kx-small">{e(BAR_KEY)}</p>'
                 f'<p class="kx-small">{e(f["exact"])}</p></div></article>')
        return "".join(c)

    h = ['<div class="kx-report">',
         '<header class="kx-rhead"><div class="kx-eyebrow">Report</div>'
         f'<div class="kx-rtitle">{e(ctx["exam"])}</div>'
         f'<div class="kx-rmeta"><span>Views used: {e(", ".join(used))} ({len(used)} of {len(PLANES)})'
         f'</span><span>Generated: {e(ctx["timestamp"])}</span></div>'
         f'<div class="kx-rnote">⚠️ {e(DISCLAIMER)}</div></header>']
    if ctx["few_views"]:
        h.append(alert(ctx["few_views"], "Fewer than three views."))
    for w in ctx["warnings"]:
        h.append(alert(w, "Warning."))

    h.append('<section class="kx-section kx-found"><h3>What the model found</h3>')
    if present:
        h.append('<ul class="kx-found-list">'
                 + "".join(f"<li>{e(FOUND[f['task']])}</li>" for f in present) + '</ul>')
    elif not uncertain:
        h.append(f'<p class="kx-found-none">{e(NOTHING_FOUND)}</p>')
    if uncertain:
        h.append(f'<div class="kx-uncertain"><div class="kx-uncertain-title">Uncertain</div>'
                 f'<p>{e(could_not_decide(facts))}</p></div>')
    h.append(f'<p class="kx-small">{e(CHECKED_FOR)}</p></section>')

    if ctx["mapping"]:
        h.append('<section class="kx-section"><h3>Which file was used for which view</h3>'
                 '<table class="kx-table"><tr><th>File</th><th>View</th><th>Decided by</th></tr>')
        for r in ctx["mapping"]:
            flag = ' class="kx-fallback"' if r["how"].startswith("position") else ""
            h.append(f'<tr{flag}><td>{e(r["name"])}</td><td>{e(r["plane"])}</td><td>{e(r["how"])}</td></tr>')
        h.append('</table></section>')

    h.append('<section class="kx-section"><h3>What the model looked at</h3><p class="kx-small">One '
             'image from the middle of each view, as it was given to the model.</p>'
             '<div class="kx-previews">')
    for plane in used:
        b64, caption = ctx["previews"][plane]
        h.append(f'<figure><img alt="{e(plane)} view, middle slice" src="data:image/png;base64,{b64}">'
                 f'<figcaption><b>{e(plane)} view</b> — {e(caption)}</figcaption></figure>')
    h.append('</div></section><section class="kx-section"><h3>What was found, in detail</h3>')

    h.append("".join(card(f) for f in present) if present else f'<p class="kx-small">{e(NO_DETAIL)}</p>')
    if others:
        names = ", ".join(f"{f['name'].lower().replace('acl', 'ACL')} ({CHIP[f['band']].lower()})"
                          for f in others)
        h.append(f'<details class="kx-more"><summary>Not listed as found ({len(others)}): {e(names)} — show the '
                 f'details</summary>' + "".join(card(f) for f in others) + '</details>')

    h.append(f'<p class="kx-small">{e(SCORE_GUIDE)}</p>')
    if ctx["truth"] is not None:
        h.append(f'<p class="kx-small">{e(TRUTH_RULE)}</p>')
    h.append('</section><section class="kx-section kx-scope"><h3>What this tool can and cannot do</h3><ul>'
             + "".join(f"<li>{e(s)}</li>" for s in SCOPE_TEXT) + '</ul></section></div>')
    return "\n".join(h)


# --------------------------------------------------------------------------- PDF report

# Print palette. Sage text on the cream page is only 2.7:1, so headings are dark text on a
# sage band (5.0:1), and sage is otherwise used for rules, bars and borders.
PDF_PAGE, PDF_PINK, PDF_SAGE_LIGHT, PDF_SAGE = "#FEFAF3", "#F6E2E9", "#B8CFB3", "#84A282"
PDF_INK, PDF_MUTED = "#2E2B29", "#514C48"
PDF_TITLE = "Knee MRI model report"
PDF_MARGIN, PDF_HEADER, PDF_FOOTER = 18 * mm, 20 * mm, 16 * mm

# Bitstream Vera ships with reportlab and is embedded in the file, so the PDF looks the same
# everywhere. It has no tick, cross, arrow or warning glyphs; those are written as words.
for _name, _file in [("Vera", "Vera.ttf"), ("Vera-Bold", "VeraBd.ttf"),
                     ("Vera-Italic", "VeraIt.ttf"), ("Vera-BoldItalic", "VeraBI.ttf")]:
    pdfmetrics.registerFont(TTFont(_name, _file))
registerFontFamily("Vera", normal="Vera", bold="Vera-Bold", italic="Vera-Italic",
                   boldItalic="Vera-BoldItalic")
PDF_GLYPHS = pdfmetrics.getFont("Vera").face.charWidths


def pdf_text(text: str) -> str:
    """Escape for a reportlab Paragraph and swap any character the embedded font lacks."""
    text = text.replace("→", "->").replace("✓", "").replace("✗", "").replace("⚠️", "").replace("⚠", "")
    text = "".join(ch if ord(ch) in PDF_GLYPHS or ch in "\n\t" else "?" for ch in text)
    return html.escape(text, quote=False)


class ScoreBar(Flowable):
    """A 0-1 score as a bar, with the decision threshold marked by a dark tick."""

    def __init__(self, score: float, threshold: float | None = None, width: float = 60 * mm,
                 height: float = 3.2 * mm):
        super().__init__()
        self.score, self.threshold, self.width, self.height = score, threshold, width, height

    def wrap(self, *_):
        return self.width, self.height + 2

    def draw(self):
        c, w, h = self.canv, self.width, self.height
        c.setLineWidth(0.6)
        c.setStrokeColor(HexColor(PDF_SAGE))
        c.setFillColor(HexColor(PDF_PAGE))
        c.roundRect(0, 1, w, h, h / 2, stroke=1, fill=1)
        fill = max(self.score * w, h)
        c.setFillColor(HexColor(PDF_SAGE))
        c.roundRect(0, 1, fill, h, h / 2, stroke=0, fill=1)
        c.setStrokeColor(HexColor(PDF_INK))
        c.setLineWidth(1.4)
        c.line(self.score * w, 0.2, self.score * w, h + 1.8)            # the score itself
        if self.threshold is not None:
            c.setLineWidth(0.8)
            c.setDash(1.2, 1.2)
            c.line(self.threshold * w, -0.6, self.threshold * w, h + 2.6)  # the threshold
            c.setDash()


class NumberedCanvas(pdf_canvas.Canvas):
    """Draws the page background, header band and footer, including "Page X of Y"."""

    def __init__(self, *args, stamp: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._stamp, self._pages = stamp, []

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._pages)
        for state in self._pages:
            self.__dict__.update(state)
            self._decorate(total)
            super().showPage()
        super().save()

    def _decorate(self, total: int):
        width, height = A4
        self.saveState()
        # Header band: title left, timestamp right, dark text on sage.
        self.setFillColor(HexColor(PDF_SAGE))
        self.rect(0, height - PDF_HEADER, width, PDF_HEADER, stroke=0, fill=1)
        self.setFillColor(HexColor(PDF_INK))
        self.setFont("Vera-Bold", 15)
        self.drawString(PDF_MARGIN, height - PDF_HEADER + 7.2 * mm, PDF_TITLE)
        self.setFont("Vera", 8.5)
        self.drawRightString(width - PDF_MARGIN, height - PDF_HEADER + 9.6 * mm, "Generated")
        self.setFont("Vera-Bold", 9)
        self.drawRightString(width - PDF_MARGIN, height - PDF_HEADER + 5.2 * mm, self._stamp)
        # Footer: rule, disclaimer, page number.
        self.setStrokeColor(HexColor(PDF_SAGE))
        self.setLineWidth(1.2)
        self.line(PDF_MARGIN, PDF_FOOTER, width - PDF_MARGIN, PDF_FOOTER)
        self.setFillColor(HexColor(PDF_INK))
        self.setFont("Vera-Bold", 8.5)
        self.drawString(PDF_MARGIN, PDF_FOOTER - 5 * mm, DISCLAIMER)
        self.setFont("Vera", 8.5)
        self.drawRightString(width - PDF_MARGIN, PDF_FOOTER - 5 * mm,
                             f"Page {self._pageNumber} of {total}")
        self.restoreState()


def _page_background(canvas, _doc):
    canvas.saveState()
    canvas.setFillColor(HexColor(PDF_PAGE))
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.restoreState()


def pdf_table(*args, **kwargs) -> Table:
    """A Table whose default cell font is the embedded one (reportlab's default is Helvetica,
    which would otherwise be referenced without being embedded)."""
    table = Table(*args, **kwargs)
    table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "Vera")]))
    return table


def build_pdf(ctx: dict, path: Path) -> None:
    """The printable report: same content as the screen, laid out for A4."""
    used, facts = ctx["used"], ctx["facts"]
    present = [f for f in facts if f["decision"] == "found"]
    uncertain = [f for f in facts if f["decision"] == "uncertain"]
    others = [f for f in facts if f["decision"] != "found"]
    width = A4[0] - 2 * PDF_MARGIN
    ink, muted, sage = HexColor(PDF_INK), HexColor(PDF_MUTED), HexColor(PDF_SAGE)
    pink, sage_light = HexColor(PDF_PINK), HexColor(PDF_SAGE_LIGHT)

    def style(name, **kw):
        base = dict(fontName="Vera", fontSize=10, leading=14, textColor=ink, spaceAfter=0,
                    bulletFontName="Vera")
        base.update(kw)
        return ParagraphStyle(name, **base)

    body = style("body")
    small = style("small", fontSize=8.5, leading=11.5, textColor=muted)
    label = style("label", fontName="Vera-Bold", fontSize=8.5, leading=11, textColor=muted)
    big = style("big", fontName="Vera-Bold", fontSize=16, leading=21)
    lead = style("lead", fontName="Vera-Bold", fontSize=12.5, leading=16.5)
    cell = style("cell", fontSize=9, leading=12)
    cell_bold = style("cellb", fontName="Vera-Bold", fontSize=9, leading=12)
    heading = style("heading", fontName="Vera-Bold", fontSize=11, leading=14)

    def P(text, st=body):
        return Paragraph(pdf_text(text), st)

    def section(title):
        t = pdf_table([[P(title, heading)]], colWidths=[width])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), sage),
                               ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        return [Spacer(1, 5 * mm), t, Spacer(1, 3 * mm)]

    def box(flowables, background=pink, border=sage, border_width=1.2, padding=8, dash=None,
            left_bar=None, col_width=None):
        t = pdf_table([[flowables]], colWidths=[col_width or width])
        commands = [("BACKGROUND", (0, 0), (-1, -1), background),
                    ("BOX", (0, 0), (-1, -1), border_width, border, None, dash),
                    ("LEFTPADDING", (0, 0), (-1, -1), padding + (4 if left_bar else 0)),
                    ("RIGHTPADDING", (0, 0), (-1, -1), padding),
                    ("TOPPADDING", (0, 0), (-1, -1), padding), ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
                    ("VALIGN", (0, 0), (-1, -1), "TOP")]
        if left_bar:
            commands.append(("LINEBEFORE", (0, 0), (0, -1), 5, left_bar))
        t.setStyle(TableStyle(commands))
        return t

    def image_row(items, size):
        """items: (base64 png, caption). One row of square images with captions beneath."""
        gap = 4 * mm
        cells = [[RLImage(io.BytesIO(base64.b64decode(b64)), width=size, height=size) for b64, _ in items],
                 [Paragraph(caption, small) for _, caption in items]]
        t = pdf_table(cells, colWidths=[size + gap] * len(items), hAlign="LEFT")
        t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), gap),
                               ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
                               ("BOTTOMPADDING", (0, 1), (-1, 1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    story = []

    # ---------------- page 1: what was scanned, what was found, the findings table
    meta = pdf_table([[P("Scan", label), P(ctx["exam"], style("metav", fontName="Vera-Bold", fontSize=12, leading=15))],
                  [P("Views used", label), P(f"{', '.join(used)} ({len(used)} of {len(PLANES)})")]],
                 colWidths=[26 * mm, width - 26 * mm])
    meta.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                              ("LINEBELOW", (0, -1), (-1, -1), 0.8, sage)]))
    story += [meta, Spacer(1, 4 * mm)]

    cautions = ([("Fewer than three views", ctx["few_views"])] if ctx["few_views"] else []) \
        + [("Warning", w) for w in ctx["warnings"]]
    for title, text in cautions:
        story += [box([P(title.upper(), style("warnh", fontName="Vera-Bold", fontSize=10, leading=13)),
                       Spacer(1, 2), P(text, style("warnb", fontSize=10.5, leading=14.5))],
                      background=pink, border=ink, border_width=2.2, padding=9), Spacer(1, 3 * mm)]

    found_block = [P("WHAT THE MODEL FOUND", label), Spacer(1, 3)]
    if present:
        for f in present:
            found_block += [P(FOUND[f["task"]], big), Spacer(1, 2)]
    elif not uncertain:
        found_block.append(P(NOTHING_FOUND, big))
    if uncertain:
        found_block += [Spacer(1, 4),
                        box([P("UNCERTAIN", label), P(could_not_decide(facts), style("unc", fontSize=11, leading=15))],
                            background=sage_light, border=ink, border_width=0.9, padding=6, dash=(3, 2),
                            col_width=width - 26)]
    found_block += [Spacer(1, 5), P(CHECKED_FOR, small)]
    story += [box(found_block, background=pink, border=sage, border_width=1.2, padding=11, left_bar=sage)]

    story += section("Findings")
    if present:
        rows = [[P(h, cell_bold) for h in ["Finding", "What it means", "Score", "Threshold",
                                           "Test AUROC (95% CI)"]]]
        for f in present:
            auroc = TEST_RESULTS.loc[("average", f["task"])]
            rows.append([P(f["name"], cell_bold), P(f["lead"], cell),
                         [P(f"{f['score']:.2f}", cell_bold), ScoreBar(f["score"], f["threshold"], width=22 * mm)],
                         P(f"{f['threshold']:.2f}", cell),
                         P(f"{auroc['auroc']:.3f} ({auroc['auroc_ci_low']:.3f}–{auroc['auroc_ci_high']:.3f})", cell)])
        table = pdf_table(rows, colWidths=[27 * mm, width - 27 * mm - 28 * mm - 25 * mm - 36 * mm, 28 * mm, 25 * mm, 36 * mm],
                      repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), sage), ("BACKGROUND", (0, 1), (-1, -1), pink),
                                   ("GRID", (0, 0), (-1, -1), 0.6, sage), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                                   ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        story += [table, Spacer(1, 2 * mm),
                  P("The dark line on each bar is the score; the dashed line is the decision threshold. "
                    "AUROC was measured with all three views on 226 held-out test scans.", small)]
    else:
        story.append(P(NO_DETAIL))
    if others:
        listed = "; ".join(f"{f['name'].lower().replace('acl', 'ACL')} ({CHIP[f['band']].lower()}: score "
                           f"{f['score']:.2f}, threshold {f['threshold']:.2f})" for f in others)
        story += [Spacer(1, 2 * mm), P(f"Not listed as found: {listed}.", small)]
    if ctx["mapping"]:
        story += section("Which file was used for which view")
        rows = [[P(h, cell_bold) for h in ["File", "View", "Decided by"]]]
        rows += [[P(r["name"], cell), P(r["plane"], cell), P(r["how"], cell)] for r in ctx["mapping"]]
        mapping = pdf_table(rows, colWidths=[width - 30 * mm - 50 * mm, 30 * mm, 50 * mm])
        mapping.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), sage), ("BACKGROUND", (0, 1), (-1, -1), pink),
                                     ("GRID", (0, 0), (-1, -1), 0.6, sage), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 4),
                                     ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        story.append(mapping)

    # ---------------- page 2: what the model looked at, then each present finding in detail
    story.append(PageBreak())
    story += section("What the model looked at")[1:]
    story += [P("One image from the middle of each view, as it was given to the model.", small), Spacer(1, 2 * mm),
              # The crop size is dropped from the printed caption to keep it to two or three lines.
              image_row([(ctx["previews"][p][0], f"<b>{pdf_text(p)} view</b> — "
                          + pdf_text(re.sub(r", \d+×\d+ centre crop", "", ctx['previews'][p][1])))
                         for p in used], size=40 * mm)]

    story += section("What was found, in detail")
    if not present:
        story.append(P(NO_DETAIL))
    for f in present:
        head = pdf_table([[P(f["name"].upper(), style("fname", fontName="Vera-Bold", fontSize=9.5, leading=12)),
                       P(f"{CHIP[f['band']]} · score {f['score']:.2f}",
                         style("fchip", fontName="Vera-Bold", fontSize=9.5, leading=12, alignment=2))]],
                     colWidths=[width / 2, width / 2])
        head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), sage_light),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                                  ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        intro = [head, Spacer(1, 2.5 * mm), P(f["lead"], lead), Spacer(1, 1.5 * mm), P(f["explain"], small)]
        if f["truth"]:
            intro += [Spacer(1, 2 * mm), P(f"{f['truth']['verdict'].capitalize()}. {f['truth']['sentence']}")]
        if f["disagree"]:
            intro += [Spacer(1, 2 * mm), box([P(f["disagree"])], background=pink, border=ink, border_width=1.4,
                                             padding=6)]
        intro += [Spacer(1, 2 * mm), P(f["track"])]

        bars = [[P(f"All {len(used)} views combined", cell_bold), ScoreBar(f["score"], f["threshold"]),
                 P(f"{f['score']:.2f}", cell_bold)]] if len(used) > 1 else []
        bars += [[P(f"{plane} view", cell), ScoreBar(score, f["threshold"]), P(f"{score:.2f}", cell)]
                 for plane, score in f["views"]]
        bar_table = pdf_table(bars, colWidths=[46 * mm, 64 * mm, 14 * mm], hAlign="LEFT")
        bar_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                       ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
        # Two unbreakable blocks, so a finding can only break before "Where the model looked".
        story.append(KeepTogether(intro + [
            Spacer(1, 3 * mm),
            box([P("TECHNICAL DETAIL", label), Spacer(1, 2), P(f["statement"], small),
                 P(f["threshold_line"], small), P(f["edges_line"], small), Spacer(1, 3), bar_table, Spacer(1, 3),
                 P(f["exact"], small)], background=pink, border=sage, border_width=0.8, padding=8)]))
        if f["where"]:
            story.append(KeepTogether([
                Spacer(1, 3 * mm), P(f"WHERE THE MODEL LOOKED — {f['name'].upper()}", label),
                P(WHERE_NOTE, small), Spacer(1, 2 * mm),
                image_row([(w["png"], f"<b>{pdf_text(w['plane'])} view</b> — {pdf_text(w['short'])}")
                           for w in f["where"]], size=32 * mm)]))
        story.append(Spacer(1, 6 * mm))

    # ---------------- final page: scope and limitations
    story.append(PageBreak())
    story += section("Scope and limitations")[1:]
    bullet = style("bullet", fontSize=10.5, leading=15, leftIndent=12, bulletIndent=0, spaceAfter=5)
    limits = [Paragraph(pdf_text(s), bullet, bulletText="•") for s in SCOPE_TEXT]
    story += [box(limits, background=pink, border=sage, border_width=1.8, padding=12), Spacer(1, 5 * mm),
              P(SCORE_GUIDE, small)]
    if ctx["truth"] is not None:
        story += [Spacer(1, 2 * mm), P(TRUTH_RULE, small)]

    pad = 6  # SimpleDocTemplate's frame pads its content by 6 pt; cancel it so text lines up with the bands
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=PDF_MARGIN - pad, rightMargin=PDF_MARGIN - pad,
                            topMargin=PDF_HEADER + 9 * mm - pad, bottomMargin=PDF_FOOTER + 6 * mm - pad,
                            # Start every page in the embedded font, so the file references no
                            # non-embedded base font.
                            initialFontName="Vera",
                            title=f"{PDF_TITLE} — {ctx['exam']}", author="MRNet knee MRI demo",
                            subject=DISCLAIMER)
    doc.build(story, onFirstPage=_page_background, onLaterPages=_page_background,
              canvasmaker=lambda *a, **k: NumberedCanvas(*a, stamp=ctx["timestamp"], **k))


HEADER_HTML = f"""
<div class="kx-top">
  <div class="kx-disclaimer">⚠️ {html.escape(DISCLAIMER)}</div>
  <div class="kx-bar">
    <div class="kx-brand">
      <span class="kx-logo" aria-hidden="true">K</span>
      <span class="kx-brand-text"><b>Knee MRI model demo</b>
        <small>A research model that reads three views of a knee scan</small></span>
    </div>
    <div class="kx-badge">Runs on this computer only</div>
  </div>
</div>
"""

EMPTY_REPORT = """
<div class="kx-empty">
  <div class="kx-eyebrow">Report</div>
  <div class="kx-empty-title">No report yet</div>
  <ol>
    <li><b>Choose a scan.</b> Pick one of the test scans, or upload your own files.</li>
    <li><b>The model looks at it.</b> It reads up to three views of the knee.</li>
    <li><b>Read the report.</b> Plain-language results appear here, with the technical
        detail underneath.</li>
  </ol>
</div>
"""

FOOTER_HTML = """
<div class="kx-footer">Research prototype built on the Stanford MRNet dataset. It checks for three
things only and is not a substitute for a clinician reading the scan.</div>
"""

# Gradio scopes every selector in `css` under its own container, so nothing here is prefixed
# with .gradio-container. Page-level rules live in HEAD_HTML instead.
APP_CSS = f"""
/* ---- header ---- */
.kx-top {{ width: 100%; }}
.kx-disclaimer {{ background: {WARM_SOFT}; color: {INK}; font-weight: 700; font-size: 17px;
                 line-height: 1.35; padding: 12px 24px; text-align: center;
                 border-bottom: 3px solid {WARM}; }}
.kx-bar {{ background: {BRAND}; color: {ON_DARK}; display: flex; align-items: center; gap: 16px;
          justify-content: space-between; padding: 14px 24px; flex-wrap: wrap; }}
.kx-brand {{ display: flex; align-items: center; gap: 12px; }}
.kx-logo {{ width: 40px; height: 40px; border-radius: 10px; background: {ON_DARK}; color: {BRAND};
           font-weight: 800; font-size: 22px; display: grid; place-items: center; flex: 0 0 auto; }}
.kx-brand-text b {{ display: block; font-size: 20px; color: {ON_DARK}; line-height: 1.2; }}
.kx-brand-text small {{ display: block; font-size: 14px; color: {ON_DARK_SOFT}; }}
.kx-badge {{ border: 1px solid {ON_DARK_SOFT}; color: {ON_DARK}; border-radius: 999px;
            padding: 6px 14px; font-size: 14px; white-space: nowrap; }}

/* ---- shell: fixed control panel + report ---- */
.html-container {{ padding: 0 !important; }}
.kx-shell {{ max-width: 1240px; margin: 24px auto 8px !important; padding: 0 20px; gap: 24px !important;
            align-items: flex-start !important; flex-wrap: nowrap !important; }}
.kx-side {{ flex: 0 0 360px !important; min-width: 0 !important; position: sticky; top: 16px;
           background: {SURFACE}; border: 1px solid {LINE}; border-radius: 16px;
           padding: 18px !important; gap: 12px !important;
           box-shadow: 0 1px 2px rgba(18, 34, 43, 0.06), 0 8px 24px rgba(18, 34, 43, 0.06); }}
.kx-side .form {{ background: transparent !important; border: 0 !important; box-shadow: none !important; }}
.kx-side .block {{ padding-left: 0 !important; padding-right: 0 !important; }}
.kx-main {{ flex: 1 1 0 !important; min-width: 0 !important; gap: 14px !important; }}
.kx-step, .kx-step p {{ font-size: 13px !important; font-weight: 700; letter-spacing: 0.08em;
                       text-transform: uppercase; color: {PRIMARY} !important; margin: 0 !important; }}
.kx-side-title, .kx-side-title p {{ font-size: 21px !important; font-weight: 700; color: {INK} !important;
                                   margin: 0 0 4px !important; line-height: 1.25; }}
.kx-help, .kx-help p {{ color: {MUTED} !important; font-size: 14.5px !important; line-height: 1.45; }}
button {{ min-height: 44px; }}
.kx-tabs [role="tablist"] {{ display: flex; gap: 6px; border: 0 !important; padding: 4px;
                            background: {SOFT}; border-radius: 12px; }}
.kx-tabs button[role="tab"] {{ flex: 1 1 0; font-weight: 700; color: {INK}; background: transparent;
                              border: 0 !important; border-radius: 9px !important; margin: 0 !important;
                              padding: 8px 10px; }}
.kx-tabs button[role="tab"][aria-selected="true"] {{ background: {PRIMARY}; color: {ON_DARK}; }}
.kx-foot {{ max-width: 1240px; margin: 0 auto 16px !important; padding: 0 20px; }}
.kx-foot .gr-accordion {{ background: {SURFACE} !important; border: 1px solid {LINE} !important;
                         border-radius: 16px; overflow: hidden !important; padding: 6px 18px !important; }}
.kx-foot .label-wrap {{ box-sizing: border-box; width: 100%; font-weight: 700; }}
.kx-footer {{ color: {MUTED}; font-size: 14px; text-align: center; padding: 6px 12px 22px; }}

/* ---- report ---- */
.kx-report, .kx-empty, .kx-error {{ color: {INK}; font-size: 16px; line-height: 1.5;
                                   overflow-wrap: anywhere; }}
.kx-report p {{ margin: 0 0 8px; color: {INK}; }}
.kx-eyebrow {{ font-size: 13px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
              color: {PRIMARY}; }}
.kx-rhead {{ background: {BRAND}; color: {ON_DARK}; border-radius: 16px; padding: 18px 20px; }}
.kx-rhead .kx-eyebrow {{ color: {ON_DARK_SOFT}; }}
.kx-rtitle {{ font-size: 24px; font-weight: 700; line-height: 1.25; margin: 2px 0 8px; color: {ON_DARK}; }}
.kx-rmeta {{ display: flex; flex-wrap: wrap; gap: 4px 22px; font-size: 14.5px; color: {ON_DARK_SOFT}; }}
.kx-rmeta span {{ color: {ON_DARK_SOFT} !important; }}
.kx-rnote {{ margin-top: 12px; padding-top: 10px; border-top: 1px solid {PRIMARY}; font-weight: 700;
            font-size: 15px; color: {ON_DARK}; }}
.kx-alert {{ display: flex; gap: 12px; align-items: flex-start; background: {WARM_SOFT}; color: {INK};
            border: 1px solid {WARM}; border-left: 6px solid {WARM}; border-radius: 12px;
            padding: 12px 14px; margin: 14px 0 0; font-size: 16.5px; }}
.kx-alert span {{ color: {INK} !important; }}
.kx-alert-icon {{ font-size: 22px; line-height: 1.2; }}
.kx-section {{ margin-top: 24px; }}
.kx-section h3 {{ font-size: 13px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
                 color: {PRIMARY}; margin: 0 0 10px; padding-bottom: 6px; border-bottom: 2px solid {LINE}; }}
.kx-found-list {{ list-style: none; margin: 0 0 10px; padding: 0; display: grid; gap: 8px; }}
.kx-found-list li {{ font-size: 22px; font-weight: 700; line-height: 1.3; color: {INK};
                    background: {SURFACE}; border: 1px solid {LINE}; border-left: 8px solid {PRIMARY};
                    border-radius: 12px; padding: 12px 16px; }}
.kx-found-none {{ font-size: 22px; font-weight: 700; line-height: 1.3; background: {SURFACE};
                 border: 1px solid {LINE}; border-radius: 12px; padding: 12px 16px;
                 margin: 0 0 10px !important; }}
.kx-uncertain {{ background: {SOFT}; border: 2px dashed {MUTED}; border-radius: 12px;
                padding: 10px 16px; margin: 0 0 10px; }}
.kx-uncertain-title {{ font-size: 13px; font-weight: 700; letter-spacing: 0.08em;
                      text-transform: uppercase; color: {INK}; }}
.kx-uncertain p {{ font-size: 18px; margin: 2px 0 0 !important; }}
.kx-chip {{ display: inline-block; border-radius: 999px; padding: 3px 12px; font-size: 14px;
           font-weight: 700; border: 2px solid {BRAND}; white-space: nowrap; }}
.kx-chip-yes {{ background: {BRAND}; color: {ON_DARK}; }}
.kx-chip-unsure {{ background: {SOFT}; color: {INK}; border-style: dashed; }}
.kx-chip-no {{ background: {SURFACE}; color: {INK}; border-color: {LINE}; }}
/* Meter: the teal fill on the pale track is 5.2:1, so the bar reads without the number. */
.kx-meter {{ position: relative; display: block; height: 12px; border-radius: 6px; overflow: hidden;
            background: {SOFT}; border: 1px solid {LINE}; }}
.kx-meter b {{ position: absolute; left: 0; top: 0; bottom: 0; min-width: 3px; background: {PRIMARY}; }}
.kx-meter i {{ position: absolute; top: 0; bottom: 0; width: 1px; background: {SURFACE}; z-index: 1; }}
/* The decision threshold is the dark tick; the lighter ticks are the band edges either side. */
.kx-meter i.kx-threshold, .kx-tech .kx-meter i.kx-threshold {{ width: 2px; background: {INK}; }}
.kx-num {{ font-variant-numeric: tabular-nums; font-weight: 700; text-align: right; }}
.kx-table {{ border-collapse: collapse; width: 100%; border: 0 !important; }}
.kx-table tr {{ border: 0 !important; background: transparent !important; }}
.kx-table th, .kx-table td {{ text-align: left; padding: 8px 12px 8px 0; vertical-align: top; color: {INK};
                             border: 0 !important; border-bottom: 1px solid {LINE} !important;
                             background: transparent !important; }}
.kx-fallback td {{ font-weight: 700; }}
.kx-small {{ font-size: 14px; color: {MUTED} !important; }}
.kx-previews, .kx-where-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
.kx-previews figure, .kx-where-grid figure {{ margin: 0; }}
.kx-previews img, .kx-where-grid img {{ width: 100%; height: auto; aspect-ratio: 1 / 1; display: block;
                                       border-radius: 12px; background: {INK}; }}
.kx-previews figcaption, .kx-where-grid figcaption {{ font-size: 14px; margin-top: 6px; color: {MUTED}; }}
.kx-finding {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 16px;
              padding: 16px 18px; margin-bottom: 14px; }}
.kx-finding-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px;
                   flex-wrap: wrap; margin-bottom: 6px; }}
.kx-finding-name {{ font-weight: 700; font-size: 14px; letter-spacing: 0.06em; text-transform: uppercase;
                   color: {PRIMARY}; }}
.kx-lead {{ font-size: 21px; line-height: 1.35; font-weight: 700; margin: 0 0 6px !important; }}
.kx-explain {{ color: {MUTED} !important; }}
.kx-mark {{ font-size: 18px; }}
.kx-finding .kx-alert {{ margin: 10px 0; font-size: 16px; }}
.kx-where {{ border-top: 1px solid {LINE}; margin-top: 12px; padding-top: 12px; }}
.kx-where-title, .kx-tech-title {{ font-size: 13px; font-weight: 700; letter-spacing: 0.08em;
                                  text-transform: uppercase; color: {INK}; margin-bottom: 4px; }}
.kx-heat-key {{ display: flex; align-items: center; gap: 8px; font-size: 14px; color: {MUTED};
               margin-top: 8px; }}
.kx-heat-key span {{ color: {MUTED} !important; }}
.kx-heat-key i {{ width: 96px; height: 10px; border-radius: 5px; border: 1px solid {LINE};
                 background: linear-gradient(90deg, {INK} 0%, {HEAT} 100%); }}
.kx-tech {{ background: {SOFT}; border-radius: 12px; padding: 12px 14px; margin-top: 12px; }}
.kx-tech .kx-meter {{ background: {SURFACE}; }}
.kx-tech .kx-meter i {{ background: {SOFT}; }}
.kx-row {{ display: grid; grid-template-columns: 170px 1fr 48px; align-items: center; gap: 10px;
          margin: 5px 0; font-size: 14.5px; }}
.kx-row .kx-num {{ font-weight: 400; }}
.kx-row-main, .kx-row-main .kx-num {{ font-weight: 700; }}
.kx-row-main .kx-meter {{ height: 18px; border-radius: 9px; }}
.kx-more {{ margin: 0 0 14px; }}
.kx-more > summary {{ cursor: pointer; min-height: 44px; display: flex; align-items: center; gap: 8px;
                     padding: 8px 14px; border: 1px solid {LINE}; border-radius: 12px; background: {SOFT};
                     color: {INK}; font-weight: 700; font-size: 15px; margin-bottom: 12px; }}
.kx-scope ul {{ margin: 0; padding-left: 22px; }}
.kx-scope li {{ margin-bottom: 4px; color: {INK}; }}
.kx-empty {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 16px; padding: 22px 24px; }}
.kx-empty-title {{ font-size: 24px; font-weight: 700; margin: 2px 0 10px; }}
.kx-empty ol {{ margin: 0; padding-left: 22px; }}
.kx-empty li {{ margin-bottom: 6px; color: {INK}; }}
.kx-error {{ border: 1px solid {WARM}; border-left: 6px solid {WARM}; border-radius: 12px;
            padding: 14px 16px; font-weight: 700; background: {WARM_SOFT}; }}

/* ---- narrower desktops ---- */
@media (max-width: 1000px) {{
  .kx-side {{ flex-basis: 320px !important; }}
}}

/* ---- phone: one column ---- */
@media (max-width: 768px) {{
  .kx-shell {{ flex-direction: column !important; margin: 14px auto 8px !important; padding: 0 12px;
              gap: 16px !important; }}
  .kx-side {{ position: static; flex: 1 1 auto !important; width: 100% !important; }}
  .kx-main {{ width: 100% !important; flex: 1 1 auto !important; }}
  .kx-foot {{ padding: 0 12px; }}
  /* Tap targets: Gradio's own small controls need !important to reach 44px. */
  button, [role="button"] {{ min-height: 44px !important; min-width: 44px !important; }}
  input:not([type="file"]) {{ min-height: 44px !important; height: 44px !important; }}
  a {{ display: inline-flex !important; align-items: center; min-height: 44px !important;
      min-width: 44px !important; }}
  .kx-side button.primary, .kx-download button, .kx-download a {{ width: 100% !important; }}
  .kx-disclaimer {{ font-size: 16px; padding: 12px 14px; }}
  .kx-bar {{ padding: 12px 14px; }}
  .kx-rtitle {{ font-size: 21px; }}
  .kx-found-list li, .kx-found-none {{ font-size: 19px; }}
  .kx-uncertain p {{ font-size: 17px; }}
  .kx-lead {{ font-size: 19px; }}
  .kx-previews, .kx-where-grid {{ grid-template-columns: 1fr; }}
  .kx-row {{ grid-template-columns: 1fr 48px; gap: 2px 10px; font-size: 15px; }}
  .kx-row-label {{ grid-column: 1 / -1; }}
  .kx-eyebrow, .kx-section h3, .kx-tech-title, .kx-where-title, .kx-finding-name,
  .kx-uncertain-title,
  .kx-step, .kx-step p {{ font-size: 14px !important; }}
}}
"""

# Page-level rules. Gradio does not rewrite what goes in <head>, so the container itself can
# be targeted here: full-bleed header, no template gutters.
HEAD_HTML = f"""<style>
body, gradio-app, .gradio-container {{ background: {BG} !important; }}
/* overflow: visible lets the control panel stay sticky; Gradio's default clipping disables it. */
.gradio-container {{ max-width: 100% !important; padding: 0 !important; margin: 0 !important;
                    overflow: visible !important; }}
.gradio-container .main {{ padding: 0 !important; }}
</style>"""


def error_html(message: str) -> str:
    return f'<div class="kx-error">❌ {html.escape(message)}</div>'


def failure(message: str):
    """Inline error in the report area; no traceback, no pop-up, nothing to download."""
    return error_html(message), gr.update(value=None, interactive=False)


def run_report(volumes: dict[str, np.ndarray], exam: str, slug: str, truth: dict | None,
               mapping: list[dict], warnings: list[str]):
    results = {p: predict_volume(MODELS[p], v) for p, v in volumes.items()}
    probs = {p: r[0] for p, r in results.items()}
    used = [p for p in PLANES if p in probs]
    now = datetime.now().astimezone()
    ctx = {
        "where": {p: r[1] for p, r in results.items()},
        "exam": exam, "used": used, "probs": probs, "truth": truth, "mapping": mapping,
        "warnings": warnings, "average": np.mean([probs[p] for p in used], axis=0),
        "previews": {p: middle_slice_preview(volumes[p]) for p in used},
        "timestamp": now.isoformat(sep=" ", timespec="seconds"),
        "few_views": few_views_warning(used),
    }
    ctx["facts"] = finding_facts(ctx)
    # One folder per report, so two reports made in the same second can never share a file.
    folder = Path(tempfile.mkdtemp(dir=REPORT_DIR))
    path = folder / f"knee_report_{slug}_{now:%Y%m%d-%H%M%S}.pdf"
    build_pdf(ctx, path)
    return build_report(ctx), gr.update(value=str(path), interactive=True)


def load_exam(exam_id):
    """Dropdown path: read the three planes of a test exam straight from train_files."""
    if exam_id not in TEST_TRUTH:
        return failure("Choose an exam ID from the test-split list.")
    try:
        volumes = {p: load_volume(TRAIN_FILES / p / f"{exam_id}.npy", p) for p in PLANES}
        return run_report(volumes, f"Test exam {exam_id} (held-out test split)", exam_id,
                          TEST_TRUTH[exam_id], [], [])
    except InputError as e:
        return failure(str(e))
    except FileNotFoundError:
        return failure(f"The files for test exam {exam_id} were not found in train_files.")
    except Exception as e:
        print(f"Prediction failed: {type(e).__name__}: {e}", file=sys.stderr)
        return failure("Prediction failed unexpectedly. Try another exam.")


def predict_upload(files):
    """Upload path: up to three .npy files, mapped to planes by name, folder, then position."""
    paths = [f if isinstance(f, str) else f.name for f in (files or [])]
    if not paths:
        return failure("Upload at least one .npy file before pressing Predict.")
    if len(paths) > MAX_FILES:
        return failure(f"{len(paths)} files were supplied; upload at most {MAX_FILES} "
                       f"(one per plane).")
    try:
        mapping, warnings = assign_planes(paths)
        volumes = {r["plane"]: load_volume(r["path"], r["plane"]) for r in mapping}
        names = ", ".join(r["name"] for r in mapping)
        return run_report(volumes, f"Uploaded files: {names}", "upload", None, mapping, warnings)
    except InputError as e:
        return failure(str(e))
    except Exception as e:
        print(f"Prediction failed: {type(e).__name__}: {e}", file=sys.stderr)
        return failure("Prediction failed unexpectedly. Check the uploaded files and try again.")


# --------------------------------------------------------------------------- static content

def reference_text() -> str:
    lines = ["Held-out test split, 226 exams.", "", "| Model | Macro AUROC |", "|---|---|"]
    lines += [f"| {p.capitalize()} only | {fmt_auroc(p, 'macro')} |" for p in PLANES]
    lines.append(f"| **3-plane average** | **{fmt_auroc('average', 'macro')}** |")
    lines += ["", "3-plane average per finding: "
              + "; ".join(f"{FINDINGS[t]} {fmt_auroc('average', t)}" for t in TASKS) + ".", "",
              "Bootstrap 95% CIs (2,000 resamples). Probabilities are model outputs, not calibrated "
              "risks; no decision threshold is applied."]
    return "\n".join(lines)


def load_test_truth() -> dict[str, dict[str, int]]:
    """exam_id -> true labels, for the 226 test-split exams (sorted by ID)."""
    splits = pd.read_csv(ROOT / "splits.csv", dtype={"exam_id": str})
    labels = pd.read_csv(ROOT / "labels.csv", dtype={"exam_id": str})
    test = splits[splits["split"] == "test"].merge(labels[["exam_id", *TASKS]], on="exam_id",
                                                   validate="one_to_one").sort_values("exam_id")
    return {r["exam_id"]: {t: int(r[t]) for t in TASKS} for _, r in test.iterrows()}


def load_thresholds() -> dict[str, dict]:
    """Per-finding decision thresholds, fixed on the validation split by src/make_thresholds.py."""
    path = RUNS_DIR / "thresholds.json"
    if not path.is_file():
        raise SystemExit(f"{path} is missing. Run: python src/make_thresholds.py")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("split") != "val":
        raise SystemExit(f"{path} was not built from the validation split; refusing to use it.")
    return {task: data["findings"][task] for task in TASKS}


def example_rows() -> tuple[list[list[list[str]]], list[str]]:
    rows, names = [], []
    for exam in EXAMPLE_EXAMS:
        if exam not in TEST_TRUTH:
            raise RuntimeError(f"example exam {exam} is not in the test split")
        paths = [EXAMPLES_DIR / f"{exam}_{p}.npy" for p in PLANES]
        if not all(p.is_file() for p in paths):
            print(f"Skipping example {exam}: missing files in {EXAMPLES_DIR}")
            continue
        found = [FINDINGS[t] for t in TASKS if TEST_TRUTH[exam][t] == 1]
        truth = ", ".join(found) if found else "normal"
        rows.append([[str(p) for p in paths]])
        names.append(f"Test exam {exam} (ground truth: {truth})")
    return rows, names


def self_check() -> None:
    """Confirm preprocess() reproduces MRNetDataset exactly on one test exam."""
    ds = MRNetDataset("test", "sagittal")
    expected, _ = ds[0]
    got = preprocess(np.load(ds.path(0), allow_pickle=False))
    if not torch.equal(expected, got):
        raise RuntimeError("app preprocessing does not match MRNetDataset")
    print(f"Preprocessing check: identical to MRNetDataset on test exam {ds.exam_ids[0]}")

    # The highlight maps must add back up to the model's own output, or they explain nothing.
    worst = max(predict_volume(MODELS[p], np.load(MRNetDataset("test", p).path(0), allow_pickle=False)
                               )[1]["error"] for p in PLANES)
    if worst > 0.02:
        raise RuntimeError(f"highlight maps do not reproduce the model output (error {worst:.4f})")
    print(f"Highlight-map check: maps rebuild the model output to within {worst:.4f}")


print(f"Device: {DEVICE}")
MODELS = load_models()
self_check()
TEST_RESULTS = pd.read_csv(RUNS_DIR / "test_results.csv").set_index(["method", "label"])
TEST_TRUTH = load_test_truth()
THRESHOLDS = load_thresholds()
# Downloadable PDF reports go to a private temp folder, removed when the app exits.
REPORT_DIR = Path(tempfile.mkdtemp(prefix="mrnet_reports_"))
atexit.register(shutil.rmtree, REPORT_DIR, ignore_errors=True)
print(f"Test-split exams available in the dropdown: {len(TEST_TRUTH)}")


def build_theme() -> gr.themes.Base:
    """The palette, applied to light and dark mode alike so the look never flips.

    System fonts only: the default theme would fetch a web font, and this app stays local.
    """
    fonts = ["system-ui", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
    theme = gr.themes.Base(font=fonts, font_mono=["ui-monospace", "Consolas", "monospace"],
                           text_size=gr.themes.sizes.text_lg, radius_size=gr.themes.sizes.radius_lg)
    colours = {
        "body_background_fill": BG, "background_fill_primary": BG,
        "input_background_fill": SURFACE, "code_background_fill": SOFT,
        "table_even_background_fill": SURFACE, "table_odd_background_fill": SURFACE,
        "background_fill_secondary": SOFT, "panel_background_fill": SURFACE,
        "color_accent_soft": SOFT, "button_secondary_background_fill": SOFT,
        "button_secondary_background_fill_hover": LINE, "block_label_background_fill": SOFT,
        "block_background_fill": "transparent",
        "body_text_color": INK, "block_title_text_color": INK, "block_label_text_color": INK,
        "accordion_text_color": INK, "link_text_color": INK, "button_secondary_text_color": INK,
        "body_text_color_subdued": MUTED, "block_info_text_color": MUTED,
        "input_placeholder_color": MUTED,
        "block_border_color": LINE, "border_color_primary": LINE, "table_border_color": LINE,
        "input_border_color": LINE,
        "button_primary_background_fill": PRIMARY, "button_primary_border_color": PRIMARY,
        "color_accent": PRIMARY, "button_primary_background_fill_hover": BRAND,
        "button_primary_text_color": ON_DARK, "button_primary_text_color_hover": ON_DARK,
    }
    colours = {k: v for k, v in colours.items() if hasattr(theme, k)}
    both = dict(colours)
    both.update({f"{k}_dark": v for k, v in colours.items() if hasattr(theme, f"{k}_dark")})
    return theme.set(**both)


def build_ui() -> gr.Blocks:
    examples, example_names = example_rows()
    exam_ids = list(TEST_TRUTH)
    with gr.Blocks(title="Knee MRI model demo", fill_width=True, analytics_enabled=False) as demo:
        gr.HTML(HEADER_HTML, padding=False)

        with gr.Row(elem_classes="kx-shell"):
            # Fixed control panel: stays put on desktop while the report scrolls beside it.
            with gr.Column(elem_classes="kx-side"):
                gr.Markdown("Step 1", elem_classes="kx-step")
                gr.Markdown("Choose a knee scan", elem_classes="kx-side-title")
                with gr.Tabs(elem_classes="kx-tabs"):
                    with gr.Tab("Test scan"):
                        exam = gr.Dropdown(
                            choices=exam_ids, value=exam_ids[0], filterable=True,
                            label=f"Scan ID ({len(exam_ids)} scans the model never trained on)")
                        load_button = gr.Button("Load exam", variant="primary")
                        gr.Markdown("Loads all three views of that scan and shows the recorded "
                                    "answer beside each result.", elem_classes="kx-help")
                    with gr.Tab("Upload files"):
                        upload = gr.File(file_count="multiple", file_types=[".npy"], type="filepath",
                                         label=f"Up to {MAX_FILES} .npy files, one per view")
                        predict_button = gr.Button("Predict", variant="primary")
                        gr.Markdown("Put “axial”, “coronal” or “sagittal” in each filename so the "
                                    "app knows which view it is. Views you leave out are skipped, "
                                    "which makes the result less reliable. Technical: each file is "
                                    f"an array of shape (N, 256, 256), N ≥ {NUM_SLICES}, values "
                                    "0–255.", elem_classes="kx-help")
                        if examples:
                            gr.Examples(examples=examples, inputs=[upload],
                                        example_labels=example_names,
                                        label="Or try an example, then press Predict")

            with gr.Column(elem_classes="kx-main"):
                report = gr.HTML(EMPTY_REPORT, padding=False)
                download = gr.DownloadButton("Download report (PDF)", interactive=False,
                                             elem_classes="kx-download")

        with gr.Column(elem_classes="kx-foot"):
            with gr.Accordion("Reference performance (held-out test split, 226 exams)", open=False):
                gr.Markdown(reference_text())
            gr.HTML(FOOTER_HTML, padding=False)

        load_button.click(load_exam, inputs=[exam], outputs=[report, download], api_name="load_exam")
        predict_button.click(predict_upload, inputs=[upload], outputs=[report, download],
                             api_name="predict_upload")
    return demo


if __name__ == "__main__":
    demo = build_ui()
    _, local_url, _ = demo.launch(server_name=HOST, server_port=PORT, share=False,
                                  max_file_size=MAX_FILE_SIZE, prevent_thread_lock=True,
                                  allowed_paths=[str(EXAMPLES_DIR)], theme=build_theme(),
                                  css=APP_CSS, head=HEAD_HTML, footer_links=[])
    print()
    print(f"MRNet demo running at {local_url}  (local only; Ctrl+C to stop)")
    demo.block_thread()
