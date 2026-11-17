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
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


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
    styles.add(ParagraphStyle(name="ReportTitle", fontName="KneeSansBold", fontSize=21, leading=27, textColor=blue, spaceAfter=8))
    styles.add(ParagraphStyle(name="Section", fontName="KneeSansBold", fontSize=12, leading=17, spaceBefore=15, spaceAfter=8, keepWithNext=True))
    styles.add(ParagraphStyle(name="SmallPrint", fontName="KneeSans", fontSize=8, leading=12, textColor=colors.HexColor("#526172")))
    def p(text, style="BodyText"):
        return Paragraph(escape(str(text)).replace("\n", "<br/>"), styles[style])
    def stamp(value):
        return datetime.fromisoformat(value).astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC") if value else "Pending"
    result = json.loads(case["result"])
    final = case["status"] == "completed"
    status = "FINALIZED" if final else "DRAFT - NOT FINALIZED"
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=20*mm, rightMargin=20*mm, topMargin=20*mm, bottomMargin=24*mm,
                            title="KneeNet examination report", author="KneeNet")
    story = [p("KneeNet | MRI report", "ReportTitle"), p(status),
             p("Research examination summary - not for clinical diagnosis", "SmallPrint"), Spacer(1, 5*mm)]
    metadata = [("Patient / case ID", case["patient_id"]), ("Patient / display name", case["patient_name"]),
                ("Examination", f"Knee MRI - {case['side']} side"), ("Scan source", case["source"]),
                ("Examination created", stamp(case["created"])), ("Analysis completed", stamp(result["generated"]))]
    table = Table([[p(k), p(v)] for k,v in metadata], colWidths=[50*mm,120*mm], hAlign="LEFT")
    table.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#f3f5f7")),
                               ("LEFTPADDING",(0,0),(-1,-1),10),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
    story += [table, p("Findings", "Section")]
    labels = {"found":"Detected by model", "uncertain":"Borderline result", "none":"Not detected by model"}
    rows = [[p(t) for t in ("Finding", "Model result", "Model score")]]
    for i, name in enumerate(("Abnormality", "ACL tear", "Meniscus tear")):
        rows.append([p(name), p(labels.get(result["decisions"][i], "Not detected by model")), p(f"{result['scores'][i]*100:.1f}%")])
    table = Table(rows, colWidths=[44*mm,88*mm,38*mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e9f1fb")),("VALIGN",(0,0),(-1,-1),"TOP"),
                              ("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10),
                              ("LINEBELOW",(0,0),(-1,-1),0.5,colors.HexColor("#d9e1e9"))]))
    story += [table, Spacer(1,3*mm), p("Model scores indicate model output strength, not the probability of disease or injury severity. Results use a separate decision threshold for each finding.","SmallPrint"),
              p("Clinical notes", "Section")]
    # Separate paragraphs permit long notes to continue cleanly onto subsequent pages.
    story += [p(chunk) for line in (case["notes"] or "No additional notes recorded.").splitlines() for chunk in (textwrap.wrap(line, width=600, break_long_words=False, break_on_hyphens=False) or [" "])]
    story += [p("Report details", "Section"), p(f"Prepared by: {case['reviewer'] or 'Pending finalization'}"),
              p(f"Finalized: {stamp(case['reviewed_at'])}"), p(f"Exported: {stamp(datetime.now(timezone.utc).isoformat())}"),
              Spacer(1,4*mm), p("This report records the saved model findings and staff notes. Finalization records completion of the application workflow; it is not a medical signature or clinical validation.", "SmallPrint")]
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
