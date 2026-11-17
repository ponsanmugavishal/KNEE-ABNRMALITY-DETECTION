"""Readable examination PDF from saved results; never performs inference."""
import io
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak, KeepTogether


def build_report(case):
    fonts = Path(reportlab.__file__).parent / "fonts"
    if "KneeSans" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("KneeSans", str(fonts / "Vera.ttf")))
        pdfmetrics.registerFont(TTFont("KneeSansBold", str(fonts / "VeraBd.ttf")))
    ink = colors.HexColor("#172536")
    blue = colors.HexColor("#205da8")
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "KneeSans"
        style.textColor = ink
        style.fontSize = 10
        style.leading = 14
    styles.add(ParagraphStyle(name="ReportTitle", fontName="KneeSansBold", fontSize=18, leading=23, textColor=blue, spaceAfter=8))
    styles.add(ParagraphStyle(name="Section", fontName="KneeSansBold", fontSize=12, leading=17, spaceBefore=10, spaceAfter=5, keepWithNext=True))
    styles.add(ParagraphStyle(name="SmallPrint", fontName="KneeSans", fontSize=8, leading=12, textColor=colors.HexColor("#526172")))
    def p(text, style="BodyText"):
        return Paragraph(escape(str(text)).replace("\n", "<br/>"), styles[style])
    def stamp(value):
        return datetime.fromisoformat(value).astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC") if value else "Pending"
    result = json.loads(case["result"])
    details = case.get("report_details", {})
    if isinstance(details, str):
        details = json.loads(details)
    def field(key):
        return details.get(key, "").strip() or "Not provided"
    def paragraphs(value):
        return [p(chunk) for line in value.splitlines() for chunk in (textwrap.wrap(line, width=600, break_long_words=False, break_on_hyphens=False) or [" "])]
    final = case["status"] == "completed"
    status = "FINALIZED" if final else "DRAFT - NOT FINALIZED"
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=20*mm, rightMargin=20*mm, topMargin=20*mm, bottomMargin=24*mm,
                            title="KneeNet examination report", author="KneeNet")
    story = [p(details.get("facility", "").strip() or "KneeNet | Imaging report", "ReportTitle"),
             p("MRI KNEE", "Section"), p(status + " - RESEARCH WORKFLOW"),
             p("Research prototype - not a clinically authorized report", "SmallPrint"), Spacer(1, 3*mm)]
    metadata = [("Patient name", case["patient_name"]), ("Patient / case ID", case["patient_id"]),
                ("Date of birth", field("birth_date")), ("Referring clinician", field("referring_clinician")),
                ("Examination / side", f"MRI knee / {case['side']}"), ("Examination date", field("examination_date")),
                ("Report reference", case["id"][:8]), ("Report generated", stamp(datetime.now(timezone.utc).isoformat()))]
    table = Table([[p(k), p(v)] for k,v in metadata], colWidths=[50*mm,120*mm], hAlign="LEFT")
    table.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#f3f5f7")),
                               ("LEFTPADDING",(0,0),(-1,-1),10),("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3)]))
    story.append(table)
    for heading, content in (
        ("CLINICAL HISTORY / INDICATION", field("indication")),
        ("TECHNIQUE", field("technique")),
        ("COMPARISON", field("comparison")),
        ("FINDINGS", case["notes"].strip() or "No additional notes recorded. Clinician observations have not been entered. Model-only results are in the appendix."),
        ("IMPRESSION", details.get("impression", "").strip() or "No clinician conclusion recorded. A diagnostic impression has not been generated from the model scores."),
    ):
        story += [p(heading, "Section"), *paragraphs(content)]
    story.append(KeepTogether([p("REPORT AUTHOR", "Section"),
        p(f"Recorded by: {case['reviewer'] or 'Pending finalization'}"),
        p(f"Role / registration (as entered): {field('author_credentials')}"),
        p(f"Workflow finalized: {stamp(case['reviewed_at'])}"),
        p("Clinical authorization / signature: Not recorded. Workflow finalization is not a medical signature.", "SmallPrint")]))
    story += [PageBreak(), p("Model assistance appendix", "ReportTitle"),
              p(f"Patient / case ID: {case['patient_id']} | Report reference: {case['id'][:8]}"),
              p("Automated results - separate from clinician findings and impression", "SmallPrint"),
              p("MODEL FINDINGS", "Section")]

    labels = {"found":"Detected by model", "uncertain":"Borderline result", "none":"Not detected by model"}
    rows = [[p(t) for t in ("Finding", "Model result", "Model score")]]
    for i, name in enumerate(("Abnormality", "ACL tear", "Meniscus tear")):
        rows.append([p(name), p(labels.get(result["decisions"][i], "Not detected by model")), p(f"{result['scores'][i]*100:.1f}%")])
    table = Table(rows, colWidths=[44*mm,88*mm,38*mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e9f1fb")),("VALIGN",(0,0),(-1,-1),"TOP"),
                              ("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10),
                              ("LINEBELOW",(0,0),(-1,-1),0.5,colors.HexColor("#d9e1e9"))]))
    story += [table, Spacer(1,3*mm), p("Model scores indicate model output strength, not the probability of disease or injury severity. Results use a separate decision threshold for each finding.", "SmallPrint"),
              p("ANALYSIS SCOPE", "Section"),
              p("The model evaluates abnormality, ACL tear and meniscus tear only. These outputs do not establish the condition of other knee structures or replace a complete MRI interpretation."),
              p("INPUT AND METHOD", "Section"),
              p(f"Source: {case['source']}"),
              p("Axial, coronal and sagittal NumPy image volumes. The existing ensemble samples 16 slices per view and averages the three view scores. Acquisition sequences and contrast administration cannot be established from these files alone."),
              p(f"Analysis completed: {stamp(result['generated'])}"),
              p(f"Record created: {stamp(case['created'])}"),
              p("LIMITATIONS", "Section"),
              p("Not detected by model does not exclude an injury. Borderline results are near the model decision threshold. No tear location, grade, ligament integrity, cartilage status or normal findings have been inferred beyond the saved model outputs."),
              Spacer(1,4*mm), p("Research demonstration only. The appendix is not a clinical diagnosis or a radiologist-signed report.", "SmallPrint")]
    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#d9e1e9"))
        canvas.line(20*mm,19*mm,190*mm,19*mm)
        canvas.setFont("KneeSans",8)
        canvas.setFillColor(ink)
        canvas.drawString(20*mm,14*mm,f"KneeNet | {case['id'][:8]} | {status}")
        canvas.drawRightString(190*mm,14*mm,f"Page {document.page}")
        canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return buffer.getvalue()
