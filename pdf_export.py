"""PDF building: plain transcripts and presentations (key frames + synced text)."""
import os
from pathlib import Path
from xml.sax.saxutils import escape

# Windows fonts used for the PDF (cover far more characters than the built-in
# PDF fonts). If any are missing, the built-in Helvetica/Times fonts are used.
FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
FONT_FILES = {"sans": "arial.ttf", "sans-bold": "arialbd.ttf",
              "sans-italic": "ariali.ttf", "serif": "times.ttf"}

NOTE = "Transcript generated from YouTube auto-captions; it may contain recognition errors."


def _register_fonts():
    """Return (sans, sans_bold, sans_italic, serif) font names for the PDF."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    paths = {k: FONT_DIR / v for k, v in FONT_FILES.items()}
    if all(p.exists() for p in paths.values()):
        for name, key in [("PDF-Sans", "sans"), ("PDF-Sans-Bold", "sans-bold"),
                          ("PDF-Sans-Italic", "sans-italic"), ("PDF-Serif", "serif")]:
            pdfmetrics.registerFont(TTFont(name, str(paths[key])))
        return "PDF-Sans", "PDF-Sans-Bold", "PDF-Sans-Italic", "PDF-Serif"
    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Times-Roman"


def _build_pdf(title, creator, source, body_fn, out_path):
    """Shared layout: title block, rule, body, page-numbered footer.

    body_fn(styles, content_width) must return a list of flowables.
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer
    except ImportError:
        print("PDF export needs reportlab. Install it with: pip install reportlab")
        return False

    sans, sans_bold, sans_italic, serif = _register_fonts()
    styles = {
        "title": ParagraphStyle("T", fontName=sans_bold, fontSize=22, leading=27, spaceAfter=8),
        "meta": ParagraphStyle("M", fontName=sans, fontSize=11, leading=16,
                               textColor=colors.HexColor("#444444")),
        "note": ParagraphStyle("N", fontName=sans_italic, fontSize=9, leading=13,
                               textColor=colors.HexColor("#777777")),
        "body": ParagraphStyle("B", fontName=serif, fontSize=11.5, leading=17,
                               spaceAfter=10, alignment=TA_LEFT),
        "time": ParagraphStyle("S", fontName=sans_bold, fontSize=10, leading=14,
                               textColor=colors.HexColor("#2F5D8A"), spaceBefore=14,
                               spaceAfter=5),
    }
    content_width = letter[0] - 2 * inch

    story = [
        Paragraph(escape(title), styles["title"]),
        Paragraph(f"<b>Creator:</b> {escape(creator)}", styles["meta"]),
        Paragraph(f"<b>Source:</b> {escape(source)}", styles["meta"]),
        Spacer(1, 6),
        Paragraph(NOTE, styles["note"]),
        Spacer(1, 10),
        HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#BBBBBB"),
                   spaceAfter=16),
    ] + body_fn(styles, content_width)

    short_title = title if len(title) <= 70 else title[:67] + "..."

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(sans, 9)
        canvas.setFillColor(colors.HexColor("#888888"))
        canvas.drawString(inch, 0.6 * inch, short_title)
        canvas.drawRightString(letter[0] - inch, 0.6 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out_path), pagesize=letter, leftMargin=inch,
                            rightMargin=inch, topMargin=inch, bottomMargin=inch,
                            title=title, author=creator)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return True


def make_pdf(title, creator, source, text, out_path):
    """Plain transcript PDF: title, creator, source, then the text."""
    from reportlab.platypus import Paragraph
    paras = [p.strip() for p in text.replace("\r", "").split("\n\n") if p.strip()]

    def body(styles, width):
        return [Paragraph(escape(p), styles["body"]) for p in paras]

    return _build_pdf(title, creator, source, body, out_path)


def make_presentation_pdf(title, creator, source, sections, out_path):
    """Presentation PDF. sections = [(time_label, image_path, [paragraph, ...]), ...].

    Each section shows its timestamp, the key frame, then the words spoken from
    that moment until the next key frame.
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import Image, KeepTogether, Paragraph, Table, TableStyle
    except ImportError:
        print("PDF export needs reportlab. Install it with: pip install reportlab")
        return False

    def body(styles, width):
        flow = []
        for label, image_path, paras in sections:
            iw, ih = ImageReader(str(image_path)).getSize()
            w = width - 2                       # leave room for the 1pt border
            h = w * ih / iw
            if h > 4.6 * inch:                  # very tall frame: cap its height
                h, w = 4.6 * inch, 4.6 * inch * iw / ih
            frame = Table([[Image(str(image_path), width=w, height=h)]],
                          colWidths=[w + 2], hAlign="LEFT")
            frame.setStyle(TableStyle([
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#BBBBBB")),
                ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]))
            head = [Paragraph(label, styles["time"]), frame]
            texts = [Paragraph(escape(p), styles["body"]) for p in paras]
            if texts:
                from reportlab.platypus import Spacer
                head += [Spacer(1, 8), texts[0]]
                texts = texts[1:]
            flow.append(KeepTogether(head))     # time, frame and first paragraph stay together
            flow.extend(texts)
        return flow

    return _build_pdf(title, creator, source, body, out_path)
