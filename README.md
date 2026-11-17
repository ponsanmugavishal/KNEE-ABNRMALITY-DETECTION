# MRNet knee MRI: 3-plane ResNet-50 ensemble

## Standalone review workspace

Run `python workstation.py` (or double-click `Start-KneeNet.cmd`) and open
**http://127.0.0.1:7861**. Sign in with your existing account. The application owner
creates accounts locally with `python workstation.py --add-user USERNAME`; browser
registration is disabled. The original owner account becomes an administrator; use **Manage staff** to create, edit, or deactivate staff accounts. The **Report** tab shows findings and model scores with optional notes, and exports a draft or finalized PDF.
The workspace adds a worklist, interactive three-plane MRI viewer, saved case history,
reviewer notes, and PDF review reports around the existing model. It is a local research
demonstration, not a clinically validated deployment.

See [DEMO_GUIDE.md](DEMO_GUIDE.md) for the final-review walkthrough, setup, backup,
and troubleshooting. Additional interface dependencies are listed in
`requirements-workstation.txt`; the existing PyTorch/CUDA environment is preserved.

The original `app.py` Gradio demonstration and all model/training code remain unchanged.
Private application state is stored in `local_data/` and is not committed to Git.

## Original pipeline

This project trains one ImageNet-pretrained ResNet-50 per MRI plane (axial, coronal, sagittal) to detect three findings on knee MRI exams from the Stanford MRNet dataset: any abnormality, ACL tear, and meniscus tear. Each model reads 16 slices of an exam, max-pools slice features, and outputs three probabilities; the three plane models are combined by a plain average of their probabilities. The result is evaluated on a held-out test split carved from the original training set, and served through a local Gradio demo.

> **Research prototype — not a medical device. Not for clinical diagnosis.**

## Dataset

MRNet: 1,370 knee MRI exams from Stanford University Medical Center, each with sagittal, coronal and axial series and labels for abnormal, ACL tear and meniscus tear. This project uses the 1,250 publicly released exams (1,130 train, 120 valid).

Citation:

- Stanford AIMI. *MRNet Dataset.* Stanford Center for Artificial Intelligence in Medicine & Imaging. https://doi.org/10.71718/rcbp-8c35
- Bien N, Rajpurkar P, Ball RL, et al. *Deep-learning-assisted diagnosis for knee magnetic resonance imaging: Development and retrospective validation of MRNet.* PLoS Medicine 15(11): e1002699, 2018.

**The data is not included in this repository** and must be obtained directly from Stanford AIMI under its research use agreement. No images, labels, derived label files, predictions, checkpoints or figures are committed (see `.gitignore`).

Expected layout after download, in the project root:

```
train_files/{axial,coronal,sagittal}/0000.npy ... 1129.npy
valid_files/{axial,coronal,sagittal}/1130.npy ... 1249.npy
train_abnormal.csv  train_acl.csv  train_meniscus.csv
valid_abnormal.csv  valid_acl.csv  valid_meniscus.csv
```

Each `.npy` is a `(slices, 256, 256)` `uint8` array; the slice count varies by exam (17–61). Two quirks of the download used here:

- The six label CSVs have **no header**; their first line is a real exam row mangled into the form `"_0000","_1"`. `build_labels.py` parses it as data.
- The valid zip has no top-level folder (its entries start at `axial/`), so extract it into `valid_files/` explicitly. Windows `tar` failed on one entry of that zip (`sagittal/1242.npy`, a bad size in its local header); Python's `zipfile` extracts it correctly:
  ```bash
  python -c "import zipfile; zipfile.ZipFile('valid_files.zip').extractall('valid_files')"
  ```

## Hardware and environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB (driver 596.49, CUDA 12.8) |
| OS | Windows 11 |
| Python | 3.14.6 |
| Packages | torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0, matplotlib 3.11.2, gradio 6.30.0 |

Training uses mixed precision (`torch.amp` autocast + GradScaler). Peak VRAM at batch size 4 was 3.0 GB; one epoch on the fit split took about 60 s.

## Method

- **Input:** each exam is reduced to exactly 16 slices (16 evenly spaced indices across the stack; stacks shorter than 16 would be edge-padded, but none occur), centre-cropped 256→224, scaled to 0–1, replicated to 3 channels and normalised with ImageNet mean/std.
- **Model:** ResNet-50 (ImageNet weights, final fc removed) applied to all 16 slices, slice features max-pooled, dropout 0.5, linear layer to 3 logits.
- **Training:** Adam, lr 1e-4, weight decay 1e-5, batch size 4, `BCEWithLogitsLoss`, seed 42, 10 epochs. The checkpoint with the best validation macro AUROC is kept.
- **Splits:** the 1,130 original-train exams are split 904 **fit** / 226 **test**, stratified on the joint (abnormal, acl, meniscus) label combination; the 120 original-valid exams are **val**. Models train on fit, select checkpoints on val, and are scored once on test.
- **Ensemble:** plain mean of the three planes' probabilities; no fitted weights.

## Reproducing the pipeline

Run from the project root, in this order.

```bash
python src/build_labels.py
```
Merges the six headerless CSVs into `labels.csv` (1,250 exams; `exam_id` kept as a 4-digit string).

```bash
python src/make_split.py
```
Writes `splits.csv`: fit 904 / test 226 / val 120, stratified on the joint label combination, seed 42.

```bash
python src/train.py --plane sagittal --epochs 10
python src/train.py --plane axial --epochs 10
python src/train.py --plane coronal --epochs 10
```
Trains on fit, validates on val, writes `runs/v2_{plane}_results.csv` and `runs/v2_{plane}_best.pt`. The test split is never loaded by `train.py`.

```bash
python src/train.py --plane sagittal --mode overfit
python src/train.py --plane sagittal --mode shuffle --shuffle-seed 42
python src/train.py --plane sagittal --mode shuffle --shuffle-seed 1
python src/train.py --plane sagittal --mode shuffle --shuffle-seed 2
```
The two sanity checks (see below); `figures.py` needs all four result files. `--mode overfit` trains on the first 10 batches for 50 epochs and writes `runs/v2_sagittal_overfit_results.csv`. `--mode shuffle` trains for 5 epochs on row-permuted labels and writes `runs/v2_sagittal_shuffle_seed{N}_results.csv`. `--shuffle-seed N` (default 42) selects the label permutation only; the training seed stays 42, so runs differ in nothing but the permutation. Neither mode writes a checkpoint.

```bash
python src/test_eval.py
```
Scores the three checkpoints and their average on the 226 test exams; writes `runs/test_predictions.csv` and `runs/test_results.csv` (AUROC with 95% bootstrap CIs, Youden sensitivity/specificity, ECE, prevalence).

```bash
python src/figures.py
```
Writes five 300-dpi figures to `outputs/`: ROC curves, plane comparison with CIs, training curves, sanity checks, calibration.

```bash
python app.py
```
Starts the Gradio demo at `http://127.0.0.1:7860` (local only). It expects three example exams copied to `examples/` as `{exam}_{plane}.npy` for exams 0012, 0046 and 0019, and serves files from that folder only.

Other files in `src/`: `dataset.py` (the `MRNetDataset` class) and `model.py` (the model).

## Result

**3-plane average, macro AUROC 0.880 [95% CI 0.847, 0.910] on 226 held-out test exams.**

| Model (test, n = 226) | Abnormal | ACL tear | Meniscus tear | Macro |
|---|---|---|---|---|
| Axial | 0.849 [0.781, 0.909] | 0.881 [0.809, 0.941] | 0.791 [0.731, 0.847] | 0.840 [0.800, 0.877] |
| Coronal | 0.842 [0.783, 0.894] | 0.807 [0.720, 0.883] | 0.862 [0.805, 0.912] | 0.837 [0.798, 0.874] |
| Sagittal | 0.846 [0.788, 0.899] | 0.865 [0.791, 0.928] | 0.819 [0.760, 0.873] | 0.843 [0.805, 0.878] |
| **3-plane average** | **0.880** [0.831, 0.925] | **0.901** [0.833, 0.955] | **0.861** [0.808, 0.907] | **0.880** [0.847, 0.910] |

95% CIs: percentile bootstrap, 2,000 resamples of the 226 exams, seed 42. Test prevalence: abnormal 81.0% (183), ACL tear 18.6% (42), meniscus tear 35.0% (79). Expected calibration error of the average (10 bins): abnormal 0.083, ACL 0.060, meniscus 0.091.

## Sanity checks

Both use the sagittal plane and the same code, splits and hyperparameters as the main training (fit for training, val for validation).

- **Overfit test** (`--mode overfit`): train on the first 10 batches only (40 exams) for 50 epochs, no validation. Train loss fell from 0.711 to a final **0.00084**, showing that the forward pass, loss, backward pass, optimizer and GradScaler work.
- **Label-shuffle test** (`--mode shuffle`): the training label rows are randomly permuted across exams (each exam receives another exam's whole abnormal/ACL/meniscus triple, so prevalence and the coupling between labels are preserved), then the model trains for 5 epochs. Repeated with three permutations (`--shuffle-seed` 42, 1, 2):

  | Permutation seed | Val macro AUROC, epochs 1–5 | Mean |
  |---|---|---|
  | 42 | 0.439, 0.392, 0.377, 0.454, 0.475 | 0.427 |
  | 1 | 0.422, 0.377, 0.356, 0.336, 0.382 | 0.375 |
  | 2 | 0.506, 0.546, 0.570, 0.584, 0.484 | 0.538 |

  Across the three permutations the **mean macro AUROC is 0.447** (per-seed range 0.375–0.538), against **0.848 for real labels after one epoch**. No permutation approaches real-label performance, so there is no sign of leakage from images or file order into the labels. A single shuffle run is too noisy to pin to 0.50 on 120 validation exams: epochs within a run move together and the three labels are coupled, so one run can sit well to either side of chance.

## Known limitations

- **No cross-validation.** One fit/val/test split with one seed; the spread from different splits or seeds is not measured.
- **No data augmentation** of any kind.
- **No hyperparameter search.** Learning rate, weight decay, batch size, slice count, crop size and epoch count were fixed up front.
- **Checkpoints were selected on val, so single-plane val figures are optimistic.** Each plane's best epoch was chosen by val macro AUROC, and those same val numbers (0.877 / 0.880 / 0.844) are biased upward; on test the single planes score 0.84. Only the test-split numbers are unbiased.
- **Youden thresholds were chosen on test.** The sensitivity/specificity reported by `test_eval.py` use the threshold that maximises Youden's J on the test set itself, so they are optimistic; a deployable threshold would have to be fixed on fit/val beforehand. AUROC and ECE do not depend on a threshold.
- Small validation set (120 exams): val AUROC moves by several points between adjacent epochs, which makes best-epoch selection noisy.
- The test split comes from the same institution and population as the training data; there is no external validation.
