"""Local KneeNet workstation. Existing model and preprocessing live unchanged in app.py.

Run: python workstation.py
Create additional staff accounts locally: python workstation.py --add-user username
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import hashlib
import hmac
import io
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import threading
import time
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("KNEENET_DATA_DIR", ROOT / "local_data")).resolve()
PLANES = ("axial", "coronal", "sagittal")
TASKS = ("abnormal", "acl", "meniscus")
NAMES = ("Abnormality", "ACL tear", "Meniscus tear")
EXAMPLES = {"0012": "Example 0012", "0046": "Example 0046", "0019": "Example 0019"}
MAX_BYTES = 50 * 1024 * 1024
SESSION_SECONDS = 8 * 3600
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mri-analysis")
engine_lock = threading.Lock()
login_lock = threading.Lock()
login_attempts: dict[str, list[float]] = {}
_engine = None


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db():
    conn = sqlite3.connect(DATA / "workstation.sqlite3", timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize():
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "cases").mkdir(exist_ok=True)
    with db() as conn:
        conn.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY, name TEXT NOT NULL, salt TEXT NOT NULL,
            password_hash TEXT NOT NULL, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY, username TEXT NOT NULL, csrf TEXT NOT NULL,
            expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS cases (
            id TEXT PRIMARY KEY, owner TEXT NOT NULL, patient_id TEXT NOT NULL,
            patient_name TEXT NOT NULL, side TEXT NOT NULL, source TEXT NOT NULL,
            created TEXT NOT NULL, updated TEXT NOT NULL, status TEXT NOT NULL,
            stage TEXT NOT NULL, result TEXT, notes TEXT NOT NULL DEFAULT '',
            decisions TEXT NOT NULL DEFAULT '{}', reviewer TEXT, reviewed_at TEXT,
            error TEXT);
        CREATE TABLE IF NOT EXISTS audit (
            id INTEGER PRIMARY KEY, case_id TEXT NOT NULL, actor TEXT NOT NULL,
            action TEXT NOT NULL, at TEXT NOT NULL, detail TEXT NOT NULL);
        """)
        # A process restart cannot leave a case claiming it is still running.
        conn.execute("UPDATE cases SET status='failed', stage='Analysis interrupted', "
                     "error='The application restarted during analysis. You can retry.', updated=? "
                     "WHERE status='processing'", (now(),))
        conn.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))


def audit(conn, case_id, actor, action, detail=""):
    conn.execute("INSERT INTO audit(case_id,actor,action,at,detail) VALUES(?,?,?,?,?)",
                 (case_id, actor, action, now(), detail))


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()


def add_user(conn, username, name, password):
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,40}", username):
        raise HTTPException(400, "Username must contain 3–40 letters, numbers, dots, dashes or underscores.")
    if len(password) < 12 or len(password) > 256:
        raise HTTPException(400, "Use a password between 12 and 256 characters.")
    if not name.strip() or len(name.strip()) > 80:
        raise HTTPException(400, "Enter a display name of up to 80 characters.")
    salt = secrets.token_hex(16)
    try:
        conn.execute("INSERT INTO users VALUES(?,?,?,?,?)",
                     (username, name.strip(), salt, password_hash(password, salt), now()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That username already exists.") from None
    return username


def get_engine():
    global _engine
    with engine_lock:
        if _engine is None:
            import app as existing
            _engine = existing
    return _engine


app = FastAPI(title="KneeNet local workstation", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    length = request.headers.get("content-length")
    if length and (not length.isdigit() or int(length) > 3 * MAX_BYTES + 1024 * 1024):
        return JSONResponse({"detail": "Upload exceeds the three-view size limit."}, status_code=413)
    # All browser mutations must originate from this local application.
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        expected = str(request.base_url).rstrip("/")
        if (origin and origin != expected) or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Cross-site request rejected."}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    return response


def current_user(request: Request):
    token = request.cookies.get("knee_session", "")
    digest = hashlib.sha256(token.encode()).hexdigest()
    with db() as conn:
        row = conn.execute("SELECT s.*,u.name FROM sessions s JOIN users u USING(username) "
                           "WHERE token_hash=? AND expires>?", (digest, time.time())).fetchone()
    if not row:
        raise HTTPException(401, "Please sign in to continue.")
    user = dict(row)
    if request.method not in ("GET", "HEAD"):
        if not hmac.compare_digest(request.headers.get("x-csrf-token", ""), user["csrf"]):
            raise HTTPException(403, "Session verification failed. Refresh and try again.")
    return user


def owned_case(case_id, user):
    with db() as conn:
        row = conn.execute("SELECT * FROM cases WHERE id=? AND owner=?",
                           (case_id, user["username"])).fetchone()
    if not row:
        raise HTTPException(404, "Examination not found.")
    return dict(row)


def case_folder(case_id):
    # IDs come only from owned database rows, and are never accepted as arbitrary paths.
    if not re.fullmatch(r"[0-9a-f]{32}", case_id):
        raise HTTPException(404, "Examination not found.")
    return DATA / "cases" / case_id


class Credentials(BaseModel):
    username: str = Field(max_length=40)
    password: str = Field(max_length=256)
    name: str = Field(default="", max_length=80)


@app.get("/api/session")
def session(request: Request):
    with db() as conn:
        needs_setup = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
    try:
        user = current_user(request)
        return {"authenticated": True, "username": user["username"], "name": user["name"],
                "csrf": user["csrf"], "needs_setup": False}
    except HTTPException:
        return {"authenticated": False, "needs_setup": needs_setup}


@app.post("/api/setup")
def setup(body: Credentials):
    with db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]:
            raise HTTPException(409, "Setup is complete. Sign in with your staff account.")
        add_user(conn, body.username, body.name, body.password)
    return {"ok": True}


@app.post("/api/login")
def login(body: Credentials, request: Request):
    key = request.client.host if request.client else "local"
    with login_lock:
        attempts = [t for t in login_attempts.get(key, []) if t > time.time() - 300]
        if len(attempts) >= 10:
            raise HTTPException(429, "Too many attempts. Please wait five minutes.")
        attempts.append(time.time())
        login_attempts[key] = attempts
    username = body.username.strip().lower()
    with db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        valid = hmac.compare_digest(password_hash(body.password, row["salt"] if row else "00" * 16),
                                    row["password_hash"] if row else "00" * 32)
        if not row or not valid:
            raise HTTPException(401, "Username or password is incorrect.")
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        conn.execute("INSERT INTO sessions VALUES(?,?,?,?)",
                     (hashlib.sha256(token.encode()).hexdigest(), username, csrf, time.time() + SESSION_SECONDS))
    with login_lock:
        login_attempts.pop(key, None)
    response = JSONResponse({"ok": True})
    response.set_cookie("knee_session", token, httponly=True, samesite="strict", max_age=SESSION_SECONDS,
                        secure=request.url.scheme == "https")
    return response


@app.post("/api/logout")
def logout(user=Depends(current_user)):
    with db() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash=?", (user["token_hash"],))
    response = JSONResponse({"ok": True})
    response.delete_cookie("knee_session")
    return response


@app.get("/api/cases")
def list_cases(user=Depends(current_user)):
    with db() as conn:
        rows = conn.execute("SELECT id,patient_id,patient_name,side,source,created,updated,status,stage "
                            "FROM cases WHERE owner=? ORDER BY created DESC,rowid DESC", (user["username"],)).fetchall()
    return [dict(r) for r in rows]


def validate_volume(path):
    try:
        volume = np.load(path, allow_pickle=False)
        if not isinstance(volume, np.ndarray) or volume.dtype.kind not in "uif":
            raise ValueError("Expected a numeric NumPy array.")
        if volume.ndim != 3 or volume.shape[1:] != (256, 256) or not 16 <= volume.shape[0] <= 512:
            raise ValueError("Expected 16–512 slices of 256 × 256 pixels.")
        if not np.isfinite(volume).all() or volume.min() < 0 or volume.max() > 255:
            raise ValueError("Pixel intensities must be finite values between 0 and 255.")
    except (ValueError, OSError, EOFError) as exc:
        raise HTTPException(400, f"Invalid scan: {exc}") from None
    return volume


@app.post("/api/cases")
def create_case(patient_id: str = Form(...), patient_name: str = Form(...), side: str = Form(...),
                example: str = Form(""), axial: UploadFile | None = File(None),
                coronal: UploadFile | None = File(None), sagittal: UploadFile | None = File(None),
                user=Depends(current_user)):
    if not patient_id.strip() or len(patient_id.strip()) > 40 or not patient_name.strip() or len(patient_name.strip()) > 80:
        raise HTTPException(400, "Enter a case ID (up to 40 characters) and display name (up to 80 characters).")
    if side not in ("Left", "Right", "Not specified"):
        raise HTTPException(400, "Choose the knee side.")
    if example and example not in EXAMPLES:
        raise HTTPException(400, "Choose an available example.")
    if example and any((axial, coronal, sagittal)):
        raise HTTPException(400, "Choose an example or upload files, not both.")
    if not example and not all((axial, coronal, sagittal)):
        raise HTTPException(400, "This workstation requires all three MRI views before analysis.")
    case_id = uuid.uuid4().hex
    folder = case_folder(case_id)
    folder.mkdir()
    try:
        for plane, upload in zip(PLANES, (axial, coronal, sagittal)):
            target = folder / f"{plane}.npy"
            if example:
                source = ROOT / "examples" / f"{example}_{plane}.npy"
                if not source.is_file():
                    raise HTTPException(400, "Example files are missing. Restore your local examples folder.")
                shutil.copyfile(source, target)
            else:
                if not upload.filename.lower().endswith(".npy"):
                    raise HTTPException(400, f"{plane}: upload a .npy file.")
                count = 0
                with target.open("wb") as out:
                    while chunk := upload.file.read(1024 * 1024):
                        count += len(chunk)
                        if count > MAX_BYTES:
                            raise HTTPException(413, "Each view must be smaller than 50 MB.")
                        out.write(chunk)
            validate_volume(target)
        with db() as conn:
            conn.execute("INSERT INTO cases(id,owner,patient_id,patient_name,side,source,created,updated,status,stage) "
                         "VALUES(?,?,?,?,?,?,?,?,?,?)", (case_id, user["username"], patient_id.strip(), patient_name.strip(),
                         side, f"Example {example}" if example else "Uploaded examination", now(), now(), "ready", "Ready for analysis"))
            audit(conn, case_id, user["username"], "Examination created")
    except BaseException:
        # Only this newly generated case directory can be removed on a failed import.
        shutil.rmtree(folder)
        raise
    return {"id": case_id}


@app.get("/api/cases/{case_id}")
def get_case(case_id: str, user=Depends(current_user)):
    case = owned_case(case_id, user)
    case["result"] = json.loads(case["result"]) if case["result"] else None
    case["decisions"] = json.loads(case["decisions"])
    case["volumes"] = {}
    for plane in PLANES:
        v = np.load(case_folder(case_id) / f"{plane}.npy", mmap_mode="r", allow_pickle=False)
        indices = np.linspace(0, len(v) - 1, 16).round().astype(int).tolist()
        case["volumes"][plane] = {"count": len(v), "sampled": indices}
    with db() as conn:
        case["audit"] = [dict(r) for r in conn.execute("SELECT actor,action,at,detail FROM audit WHERE case_id=? ORDER BY id DESC", (case_id,))]
    case.pop("owner", None)
    return case


def set_stage(case_id, stage):
    with db() as conn:
        conn.execute("UPDATE cases SET stage=?,updated=? WHERE id=?", (stage, now(), case_id))


def analyze_job(case_id, actor):
    try:
        set_stage(case_id, "Loading existing model · first run may take a minute")
        engine = get_engine()
        folder = case_folder(case_id)
        with db() as conn:
            case = dict(conn.execute("SELECT * FROM cases WHERE id=?", (case_id,)).fetchone())
        volumes, predictions = {}, {}
        for plane in PLANES:
            set_stage(case_id, f"Analyzing {plane} view")
            volumes[plane] = engine.load_volume(folder / f"{plane}.npy", plane)
            predictions[plane] = engine.predict_volume(engine.MODELS[plane], volumes[plane])
        set_stage(case_id, "Saving results and model report")
        probs = {p: predictions[p][0] for p in PLANES}
        average = np.mean([probs[p] for p in PLANES], axis=0)
        truth = engine.TEST_TRUTH.get(case["source"].removeprefix("Example ")) if case["source"].startswith("Example ") else None
        ctx = {"where": {p: predictions[p][1] for p in PLANES}, "exam": f"{case['patient_id']} · {case['patient_name']} · {case['side']} knee",
               "used": list(PLANES), "probs": probs, "truth": truth, "mapping": [], "warnings": [],
               "average": average, "previews": {p: engine.middle_slice_preview(volumes[p]) for p in PLANES},
               "timestamp": now(), "few_views": None}
        ctx["facts"] = engine.finding_facts(ctx)
        result = {"scores": average.tolist(), "planes": {p: probs[p].tolist() for p in PLANES},
                  "thresholds": [engine.THRESHOLDS[t]["threshold"] for t in TASKS],
                  "decisions": [engine.decide(t, float(average[i])) for i,t in enumerate(TASKS)],
                  "truth": truth, "highlights": {}, "generated": now(),
                  "model": "Existing three-plane ResNet-50 ensemble · 16 slices per view"}
        for p in PLANES:
            result["highlights"][p] = {}
            for task in TASKS:
                spot = predictions[p][1][task]
                result["highlights"][p][task] = {"slice": spot["slice"], "available": spot["heat"] is not None}
                if spot["heat"] is not None:
                    np.save(folder / f"heat_{p}_{task}.npy", spot["heat"], allow_pickle=False)
        engine.build_pdf(ctx, folder / "model_report.pdf")
        with db() as conn:
            conn.execute("UPDATE cases SET status='review',stage='Awaiting review',result=?,error=NULL,updated=? WHERE id=?",
                         (json.dumps(result), now(), case_id))
            audit(conn, case_id, actor, "AI analysis completed", "Existing model outputs saved without modification.")
    except Exception:
        logging.exception("Analysis failed for case %s", case_id)
        with db() as conn:
            conn.execute("UPDATE cases SET status='failed',stage='Analysis failed',error=?,updated=? WHERE id=?",
                         ("Analysis could not finish. Check local model/data files and the application console, then retry.", now(), case_id))
            audit(conn, case_id, actor, "AI analysis failed")


@app.post("/api/cases/{case_id}/analyze")
def analyze(case_id: str, user=Depends(current_user)):
    owned_case(case_id, user)
    with db() as conn:
        changed = conn.execute("UPDATE cases SET status='processing',stage='Queued for analysis',error=NULL,updated=? "
                               "WHERE id=? AND status IN ('ready','failed')", (now(), case_id)).rowcount
        if not changed:
            raise HTTPException(409, "This examination is already processing or has saved results.")
        audit(conn, case_id, user["username"], "AI analysis requested")
    pool.submit(analyze_job, case_id, user["username"])
    return {"ok": True}


@app.get("/api/cases/{case_id}/image/{plane}/{index}")
def slice_image(case_id: str, plane: str, index: int, task: str = "", opacity: float = 0.45,
                brightness: float = 0, contrast: float = 1, user=Depends(current_user)):
    case = owned_case(case_id, user)
    if plane not in PLANES:
        raise HTTPException(404, "Unknown view.")
    folder = case_folder(case_id)
    v = np.load(folder / f"{plane}.npy", mmap_mode="r", allow_pickle=False)
    if index < 0 or index >= len(v):
        raise HTTPException(404, "Slice outside this examination.")
    brightness = float(np.clip(brightness, -100, 100))
    contrast = float(np.clip(contrast, 0.3, 3))
    grey = np.clip((v[index].astype(float) - 127.5) * contrast + 127.5 + brightness, 0, 255)
    rgb = np.repeat(grey[..., None], 3, axis=2)
    result = json.loads(case["result"]) if case["result"] else None
    if task in TASKS and result:
        spot = result["highlights"][plane][task]
        if spot["available"] and spot["slice"] == index:
            heat = np.load(folder / f"heat_{plane}_{task}.npy", allow_pickle=False)
            a = heat[..., None] * float(np.clip(opacity, 0, 1))
            rgb[16:240, 16:240] = rgb[16:240, 16:240] * (1-a) + np.array([255, 166, 64]) * a
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


class Review(BaseModel):
    notes: str = Field(default="", max_length=5000)
    decisions: dict[str, str]
    complete: bool = False


@app.post("/api/cases/{case_id}/review")
def review(case_id: str, body: Review, user=Depends(current_user)):
    owned_case(case_id, user)
    allowed = {"Not reviewed", "Agree with model", "Disagree with model", "Needs further review"}
    if set(body.decisions) != set(TASKS) or any(v not in allowed for v in body.decisions.values()):
        raise HTTPException(400, "Choose a review decision for each finding.")
    if body.complete and ("Not reviewed" in body.decisions.values() or not body.notes.strip()):
        raise HTTPException(400, "Review all three findings and enter a note before completing the review.")
    with db() as conn:
        changed = conn.execute("UPDATE cases SET notes=?,decisions=?,status=?,reviewer=?,reviewed_at=?,updated=?,stage=? "
                               "WHERE id=? AND status='review'", (body.notes.strip(), json.dumps(body.decisions),
                               "completed" if body.complete else "review", user["name"] if body.complete else None,
                               now() if body.complete else None, now(), "Review completed" if body.complete else "Awaiting review", case_id)).rowcount
        if not changed:
            raise HTTPException(409, "Review is unavailable or already completed. Reopen a completed review before editing.")
        audit(conn, case_id, user["username"], "Review completed (demonstration)" if body.complete else "Draft review saved",
              json.dumps({"notes": body.notes.strip(), "decisions": body.decisions}))
    return {"ok": True}


@app.post("/api/cases/{case_id}/reopen")
def reopen(case_id: str, user=Depends(current_user)):
    owned_case(case_id, user)
    with db() as conn:
        changed = conn.execute("UPDATE cases SET status='review',stage='Awaiting review',reviewer=NULL,reviewed_at=NULL,updated=? "
                               "WHERE id=? AND status='completed'", (now(), case_id)).rowcount
        if not changed:
            raise HTTPException(409, "Only a completed review can be reopened.")
        audit(conn, case_id, user["username"], "Review reopened", "Previous review retained in activity history.")
    return {"ok": True}


@app.get("/api/cases/{case_id}/report")
def report(case_id: str, kind: str = "review", user=Depends(current_user)):
    case = owned_case(case_id, user)
    if case["status"] not in ("review", "completed") or not case["result"]:
        raise HTTPException(409, "Finish analysis before downloading a report.")
    with db() as conn:
        audit(conn, case_id, user["username"], "Report downloaded", kind)
    if kind == "model":
        return FileResponse(case_folder(case_id) / "model_report.pdf", media_type="application/pdf",
                            filename=f"KneeNet-{case_id[:8]}-model.pdf")
    # A fresh snapshot prevents notes and approval status becoming stale in the export.
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import reportlab
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape
    styles = getSampleStyleSheet()
    font_dir = Path(reportlab.__file__).parent / "fonts"
    if "KneeSans" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("KneeSans", str(font_dir / "Vera.ttf")))
    for style in styles.byName.values():
        style.fontName = "KneeSans"
    styles.add(ParagraphStyle(name="KneeTitle", parent=styles["Title"], textColor=colors.HexColor("#123c42")))
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, rightMargin=20*mm, leftMargin=20*mm, topMargin=18*mm, bottomMargin=18*mm)
    def p(value, style="BodyText"):
        return Paragraph(escape(str(value)).replace("\n", "<br/>"), styles[style])
    result, decisions = json.loads(case["result"]), json.loads(case["decisions"])
    story = [p("KneeNet | Examination review", "KneeTitle"),
             p("REVIEWED FOR DEMONSTRATION" if case["status"] == "completed" else "DRAFT - AWAITING REVIEW", "Heading2"),
             p("Research prototype. Not for clinical diagnosis."), Spacer(1, 5*mm)]
    for key, value in (("Case ID", case["patient_id"]), ("Display name", case["patient_name"]),
                       ("Knee side", case["side"]), ("Source", case["source"]),
                       ("Examination created (UTC)", case["created"]), ("AI analysis (UTC)", result["generated"]),
                       ("Exported (UTC)", now())):
        story.append(p(f"{key}: {value}"))
    story += [Spacer(1, 5*mm), p("Unchanged model findings", "Heading2")]
    rows = [[p(t) for t in ("Finding", "Score / threshold", "Model decision", "Reviewer decision")]]
    decision_labels = {"found": "Above threshold", "uncertain": "Near threshold", "none": "Not detected"}
    for i, task in enumerate(TASKS):
        rows.append([p(NAMES[i]), p(f"{result['scores'][i]:.3f} / {result['thresholds'][i]:.3f}"),
                     p(decision_labels.get(result["decisions"][i], result["decisions"][i])), p(decisions.get(task, "Not reviewed"))])
    table = Table(rows, colWidths=[39*mm, 35*mm, 37*mm, 59*mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,0), colors.HexColor("#e6f3f0")),
                              ("VALIGN",(0,0),(-1,-1),"TOP"), ("BOTTOMPADDING",(0,0),(-1,-1),9),
                              ("TOPPADDING",(0,0),(-1,-1),9), ("LINEBELOW",(0,0),(-1,-1),0.4,colors.lightgrey)]))
    story += [table, Spacer(1, 5*mm), p("Reviewer notes", "Heading2"), p(case["notes"] or "No notes recorded."),
              Spacer(1, 4*mm), p(f"Reviewer: {case['reviewer'] or 'Not yet completed'}"),
              p(f"Reviewed (UTC): {case['reviewed_at'] or 'Pending'}"), Spacer(1, 5*mm),
              p("Model scores are not calibrated probabilities or injury severity. Highlights show model contribution, not confirmed injury location. "
                "Display controls do not change inference. The application uses the existing three-plane ensemble with 16 sampled slices per view."),
              p("The separately downloadable model report contains detailed plane scores and image highlights.")]
    doc.build(story)
    return Response(buf.getvalue(), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="KneeNet-{case_id[:8]}-review.pdf"'})


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def home():
    return FileResponse(ROOT / "web" / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--add-user", metavar="USERNAME")
    args = parser.parse_args()
    initialize()
    if args.add_user:
        name = input("Staff display name: ").strip()
        password = getpass.getpass("Password (at least 12 characters): ")
        if password != getpass.getpass("Confirm password: "):
            raise SystemExit("Passwords do not match.")
        with db() as conn:
            add_user(conn, args.add_user, name, password)
        print("Staff account created.")
    else:
        import uvicorn
        print(f"KneeNet workstation: http://127.0.0.1:{args.port}")
        print("Use fictional case details for demonstrations. First visit creates your local staff account.")
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
