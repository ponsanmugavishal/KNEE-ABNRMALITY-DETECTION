"""Gradio demo for the MRNet 3-plane ensemble (v2 checkpoints). Inference only.

Run from the project root:  python app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import numpy as np
import pandas as pd
import torch

from dataset import (IMAGENET_MEAN, IMAGENET_STD, NUM_SLICES, PLANES, TASKS, MRNetDataset,
                     centre_crop, standardise_slices)
from model import MRNetModel

RUNS_DIR = ROOT / "runs"
EXAMPLES_DIR = ROOT / "examples"  # copies of 3 test exams; the only folder Gradio may serve
CKPT = "v2_{plane}_best.pt"
FINDINGS = {"abnormal": "Abnormal", "acl": "ACL tear", "meniscus": "Meniscus tear"}
TABLE_HEADERS = ["Finding", "Average of planes used", *[p.capitalize() for p in PLANES]]
EXPECTED_HW = (256, 256)
MAX_FILE_SIZE = "50mb"
HOST, PORT = "127.0.0.1", 7860
DISCLAIMER = "Research prototype — not a medical device. Not for clinical diagnosis."
# Test-split exams copied to examples/ as {exam}_{plane}.npy: the lowest-ID test exam that is
# normal (0012), abnormal + ACL tear (0046), and abnormal + meniscus tear (0019).
EXAMPLE_EXAMS = ["0012", "0046", "0019"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


class InputError(ValueError):
    """A problem with an uploaded file, shown to the user as-is."""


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


def load_upload(path: str, plane: str) -> np.ndarray:
    name = Path(path).name
    if not name.lower().endswith(".npy"):
        raise InputError(f"{plane}: '{name}' is not a .npy file.")
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise InputError(f"{plane}: '{name}' is not a valid NumPy .npy file.")
    try:
        # allow_pickle=False: an uploaded .npy must never be able to run code when loaded.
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
def predict_volume(model: torch.nn.Module, volume: np.ndarray) -> np.ndarray:
    x = preprocess(volume).unsqueeze(0).to(DEVICE)
    with torch.amp.autocast(DEVICE.type, enabled=USE_AMP):
        logits = model(x)
    return torch.sigmoid(logits.float()).squeeze(0).cpu().numpy()


def error_result(message: str) -> tuple[pd.DataFrame, str]:
    """Empty table plus the message inline, so the user sees it without a traceback or toast."""
    return pd.DataFrame(columns=TABLE_HEADERS), f"### ❌ {message}"


def predict(axial_file, coronal_file, sagittal_file):
    files = {"axial": axial_file, "coronal": coronal_file, "sagittal": sagittal_file}
    provided = {p: f for p, f in files.items() if f is not None}
    if not provided:
        return error_result("Upload at least one plane (.npy) before pressing Predict.")

    try:
        volumes = {p: load_upload(f if isinstance(f, str) else f.name, p) for p, f in provided.items()}
        probs = {p: predict_volume(MODELS[p], v) for p, v in volumes.items()}
    except InputError as e:
        return error_result(str(e))
    except Exception as e:
        print(f"Prediction failed: {type(e).__name__}: {e}", file=sys.stderr)
        return error_result("Prediction failed unexpectedly. Check the uploaded files and try again.")

    used = [p for p in PLANES if p in probs]
    average = np.mean([probs[p] for p in used], axis=0)
    rows = []
    for i, task in enumerate(TASKS):
        row = [FINDINGS[task], f"{average[i] * 100:.1f}%"]
        row += [f"{probs[p][i] * 100:.1f}%" if p in probs else "—" for p in PLANES]
        rows.append(row)

    missing = [p for p in PLANES if p not in probs]
    note = f"**Planes used ({len(used)} of {len(PLANES)}):** {', '.join(used)}"
    if missing:
        note += (f"  \n**Not provided:** {', '.join(missing)}. The average uses only the planes "
                 f"above; the reference AUROCs below were measured with all three planes.")
    return pd.DataFrame(rows, columns=TABLE_HEADERS), note


def reference_text() -> str:
    res = pd.read_csv(RUNS_DIR / "test_results.csv").set_index(["method", "label"])

    def fmt(method, label):
        r = res.loc[(method, label)]
        return f"{r['auroc']:.3f} (95% CI {r['auroc_ci_low']:.3f}–{r['auroc_ci_high']:.3f})"

    lines = ["### Reference performance (held-out test split, 226 exams)", "",
             "| Model | Macro AUROC |", "|---|---|"]
    lines += [f"| {p.capitalize()} only | {fmt(p, 'macro')} |" for p in PLANES]
    lines.append(f"| **3-plane average** | **{fmt('average', 'macro')}** |")
    lines += ["", "3-plane average per finding: "
              + "; ".join(f"{FINDINGS[t]} {fmt('average', t)}" for t in TASKS) + ".", "",
              "Bootstrap 95% CIs (2,000 resamples). Probabilities are model outputs, not calibrated "
              "risks; no decision threshold is applied."]
    return "\n".join(lines)


def example_rows() -> tuple[list[list[str]], list[str]]:
    splits = pd.read_csv(ROOT / "splits.csv", dtype={"exam_id": str}).set_index("exam_id")
    labels = pd.read_csv(ROOT / "labels.csv", dtype={"exam_id": str}).set_index("exam_id")
    rows, names = [], []
    for exam in EXAMPLE_EXAMS:
        if splits.loc[exam, "split"] != "test":
            raise RuntimeError(f"example exam {exam} is not in the test split")
        paths = [EXAMPLES_DIR / f"{exam}_{p}.npy" for p in PLANES]
        if not all(p.is_file() for p in paths):
            print(f"Skipping example {exam}: missing files in {EXAMPLES_DIR}")
            continue
        found = [FINDINGS[t] for t in TASKS if labels.loc[exam, t] == 1]
        truth = ", ".join(found) if found else "normal"
        rows.append([str(p) for p in paths])
        names.append(f"Test exam {exam} (ground truth: {truth})")
    return rows, names


def self_check() -> None:
    """Confirm preprocess() reproduces MRNetDataset exactly on one test exam."""
    ds = MRNetDataset("test", "sagittal")
    expected, _ = ds[0]
    got = preprocess(np.load(ds.path(0)))
    if not torch.equal(expected, got):
        raise RuntimeError("app preprocessing does not match MRNetDataset")
    print(f"Preprocessing check: identical to MRNetDataset on test exam {ds.exam_ids[0]}")


print(f"Device: {DEVICE}")
MODELS = load_models()
self_check()


def build_ui() -> gr.Blocks:
    examples, example_names = example_rows()
    with gr.Blocks(title="MRNet knee MRI demo") as demo:
        gr.Markdown(f"# ⚠️ {DISCLAIMER}")
        gr.Markdown("Upload one MRI series per plane as a `.npy` array of shape (N, 256, 256), "
                    f"N ≥ {NUM_SLICES}, with 8-bit intensities (0–255) as in the MRNet dataset. "
                    "Missing planes are left out of the average.")
        with gr.Row():
            inputs = [gr.File(label=f"{p.capitalize()} (.npy)", file_types=[".npy"], type="filepath")
                      for p in PLANES]
        button = gr.Button("Predict", variant="primary")
        table = gr.Dataframe(value=pd.DataFrame(columns=TABLE_HEADERS), headers=TABLE_HEADERS,
                             label="Predicted probability", interactive=False)
        note = gr.Markdown()
        button.click(predict, inputs=inputs, outputs=[table, note])
        if examples:
            gr.Examples(examples=examples, inputs=inputs, example_labels=example_names,
                        label="Examples from the held-out test split")
        gr.Markdown(reference_text())
    return demo


if __name__ == "__main__":
    demo = build_ui()
    _, local_url, _ = demo.launch(server_name=HOST, server_port=PORT, share=False,
                                  max_file_size=MAX_FILE_SIZE, prevent_thread_lock=True,
                                  allowed_paths=[str(EXAMPLES_DIR)])
    print(f"\nMRNet demo running at {local_url}  (local only; Ctrl+C to stop)")
    demo.block_thread()
