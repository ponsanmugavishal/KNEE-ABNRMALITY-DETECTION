# KneeNet standalone application: final-review guide

## Start the application

Double-click `Start-KneeNet.cmd`, or run from this folder:

```powershell
python workstation.py
```

Open **http://127.0.0.1:7861**. Leave the terminal running during the demonstration.
Sign in with your existing account. The original owner account becomes **Administrator** automatically, with the same password. Open **Manage staff** to add accounts, edit names and roles, reset passwords, or deactivate access. Public registration remains disabled. On a fresh installation, create the first administrator locally:

```powershell
python workstation.py --add-user reviewer
```

Enter a display name and a password of at least 12 characters when prompted. There is no preset password. The first account is an administrator; additional CLI accounts are staff. Existing accounts remain valid.

The existing Gradio demonstration remains available separately with `python app.py` on port 7860. Its source, model, weights, preprocessing, and thresholds have not been changed.

## A three-minute demonstration

1. Sign in. Explain that the worklist is stored locally and scoped to the signed-in staff account.
2. Select **New examination**. Use a fictional display name and case ID such as `DEMO-001`. Leave knee side as **Not specified** for supplied examples: their actual side is not inferred.
3. Choose **Example 0046**. Create the examination. All three views appear before analysis.
4. Scroll through the axial, coronal, and sagittal slices. Explain that only 16 evenly sampled slices per view enter the model. The technical details explain sampling; all source slices remain available for viewing.
5. Select **Run AI analysis**. The first run loads the existing model and performs its original self-checks, so allow extra startup time. The page shows actual processing stages.
6. Read the three finding labels next to the images: detected by model, borderline result, or not detected by model. Model scores appear as percentages. Open **Show technical details** for the unchanged thresholds and scores by view. Scores are not percentage accuracy, injury severity, or calibrated probabilities.
7. Select **ACL tear** under **Image highlights**, then use **Show highlighted slice** for each view. Use **Off — original images** for comparison. Opacity, brightness and contrast are inside the collapsed **Image adjustments** section and affect display only. Use the enlarge button for a larger image.
8. Open **Report**. Read the findings and add optional clinical notes. Select **Save draft** to continue later, or **Finalize report** when ready. There are no agree/disagree questions.
9. Select **Download PDF**. The report contains examination details, findings, model scores, notes, preparer, timestamps, and a draft/finalized label. The optional **Detailed analysis** section contains the original model appendix with image highlights.
10. Return to **Examinations**, select the **Completed** status filter, and reopen the examination. Show the saved notes and the expandable **Activity history** in the review section. If a correction is needed, select **Edit report**; earlier notes remain in the history.

The other supplied examples are 0012 (dataset labels: none of the three findings) and 0019 (abnormality and meniscus). Dataset labels are displayed separately from model predictions; imperfect predictions should not be presented as ground truth.

## What changed, and what did not

New: staff sign-in/out, local SQLite case storage, independent image viewers, contribution-overlay controls, case search/status filters, reviewer records, review-history snapshots, and PDF review exports.

Unchanged: all existing training/evaluation scripts, model weights, inference preprocessing, 16-slice sampling, three-plane averaging, validation thresholds, original Gradio app, and original detailed PDF generation.

The implemented architecture is a **three-plane ResNet-50 ensemble with max-pooling across slices and averaging across planes**. It is not the label-specific attention architecture described in the attached paper. Use the implemented architecture in your demonstration.

## Local data and accounts

- Data lives in `local_data/`: SQLite accounts/sessions/history, imported scan copies, heatmaps, and model PDFs. It is excluded from GitHub.
- Passwords use salted PBKDF2 hashes. Sessions expire after eight hours. The server binds only to `127.0.0.1`.
- Every staff account has its own case list. Administrators manage accounts; staff cannot access account administration. Cases remain private to their owner, including from other administrators. This is not a shared hospital worklist.
- Add another account from the local terminal: `python workstation.py --add-user another_username`. The command prompts for a display name and password.
- No email verification/recovery, DICOM/PACS integration, patient portal, or cloud services are included.
- Administrators can reset staff passwords from **Manage staff**. Password resets, role changes, and deactivation invalidate the affected sessions. You cannot deactivate or demote your own administrator account. There is no email-based recovery.
- Use fictional identifying details. Local data is not encrypted at rest, and this is not a clinically validated or hospital-approved deployment.

## Before the review

- Run the app once, sign in with your owner-created account, and analyze each example you intend to show. This gives you saved results if live analysis is interrupted.
- Keep the laptop powered and avoid starting training jobs during the demonstration.
- Ensure the original `runs/`, `examples/`, training/data CSVs, and local dataset files remain in place. Importing the original engine still needs these assets for its existing startup checks.
- If the port is occupied, use `python workstation.py --port 7863` and open that port instead.
- If analysis fails, the case displays a failure message and supports retry. Check the terminal for the actual error. A server restart marks interrupted jobs as failed rather than leaving them stuck in processing.

## Backup and recovery

The original code is preserved on GitHub at tag **baseline-before-hospital-features**, commit `dddeb62`. New work is on **codex/standalone-review-workspace**.

For a complete local backup, stop the application first and copy `local_data/`, your dataset folders, examples, checkpoints, labels, and split files to a separate drive. GitHub contains code/documentation only. Do not overwrite the original model weights during this interface work.

## Verification

```powershell
python -m unittest discover -s tests -v
```

Tests cover account isolation, session/CSRF enforcement, invalid scans, duplicate analysis prevention, review completion/reopening, PDF response generation, and interrupted-job recovery. They use a temporary database and synthetic scans, not your saved cases.

During development, real inference on examples 0012, 0046, and 0019 was compared against direct calls to the original app. All per-plane and final averaged scores matched exactly in the existing local environment.

## Simplified interface

The login page has a show/hide password control. The examination list uses status filters instead of separate dashboards. Findings and model scores are shown together; technical details, reference labels, image adjustments, and activity history are collapsed by default. Reviewer edits show **Unsaved changes** until saved; review-report download is blocked while edits are unsaved.

## Clinical report structure

The PDF now follows the section outline used in radiology reporting: patient/referral identifiers, clinical history/indication, technique, comparison, findings, impression, and author details. Model scores are in a separate appendix. The **Report** tab includes findings/observations, an impression field, and expandable **Patient and examination details**. Missing fields are explicitly marked as not provided; a record creation date is not presented as the scan date. Credentials are staff-entered, and workflow finalization does not create a clinical signature.

Structure references (checked 17 November 2026):
- DICOM imaging report outline: https://dicom.nema.org/medical/dicom/2025d/output/chtml/part20/chapter_7.html
- RCR, Standards for interpretation and reporting of imaging investigations, third edition (October 2025): https://www.rcr.ac.uk/media/wlsf4ufl/ppqi_reporting-standards-guidance.pdf

The layout follows these sources; this research application does not claim DICOM CDA conformance, clinical accreditation, or a complete knee MRI interpretation.
