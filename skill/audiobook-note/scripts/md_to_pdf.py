#!/usr/bin/env python3
"""Markdown (subset) -> PDF with Polish characters.

Usage: python3 md_to_pdf.py input.md output.pdf
Supported: #, ##, ### headings, paragraphs, - / * bullets, **bold**, *italic*.
"""
import glob
import html
import re
import sys

from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer

FONT_CANDIDATES = {
    "Body": ["DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
    "Body-Bold": ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
    "Body-Italic": ["DejaVuSans-Oblique.ttf", "LiberationSans-Italic.ttf"],
    "Body-BoldItalic": ["DejaVuSans-BoldOblique.ttf", "LiberationSans-BoldItalic.ttf"],
}
SEARCH_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", "/Library/Fonts", "C:/Windows/Fonts"]


def find_font(names):
    for name in names:
        for d in SEARCH_DIRS:
            hits = glob.glob(f"{d}/**/{name}", recursive=True)
            if hits:
                return hits[0]
    return None


def register_fonts():
    paths = {k: find_font(v) for k, v in FONT_CANDIDATES.items()}
    if not all(paths.values()):
        missing = [k for k, v in paths.items() if not v]
        sys.exit(f"Brak fontów z polskimi znakami (DejaVu/Liberation): {missing}")
    for name, path in paths.items():
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily(
        "Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic"
    )


def inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    return text


def build(md_path, pdf_path):
    register_fonts()
    base = dict(fontName="Body", leading=16, fontSize=11.5)
    styles = {
        "h1": ParagraphStyle("h1", **{**base, "fontName": "Body-Bold", "fontSize": 20, "leading": 25, "spaceAfter": 14}),
        "h2": ParagraphStyle("h2", **{**base, "fontName": "Body-Bold", "fontSize": 15, "leading": 20, "spaceBefore": 14, "spaceAfter": 6}),
        "h3": ParagraphStyle("h3", **{**base, "fontName": "Body-Bold", "fontSize": 12.5, "leading": 17, "spaceBefore": 10, "spaceAfter": 4}),
        "p": ParagraphStyle("p", **base, alignment=TA_JUSTIFY, spaceAfter=8),
    }

    story, para, bullets = [], [], []

    def flush_para():
        if para:
            story.append(Paragraph(inline(" ".join(para)), styles["p"]))
            para.clear()

    def flush_bullets():
        if bullets:
            items = [ListItem(Paragraph(inline(b), styles["p"]), leftIndent=12) for b in bullets]
            story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=14))
            bullets.clear()

    with open(md_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip()
            m = re.match(r"^(#{1,3})\s+(.*)", line)
            if m:
                flush_para(); flush_bullets()
                story.append(Paragraph(inline(m.group(2)), styles[f"h{len(m.group(1))}"]))
            elif re.match(r"^\s*[-*]\s+", line):
                flush_para()
                bullets.append(re.sub(r"^\s*[-*]\s+", "", line))
            elif not line.strip():
                flush_para(); flush_bullets()
            else:
                flush_bullets()
                para.append(line.strip())
    flush_para(); flush_bullets()

    doc = SimpleDocTemplate(pdf_path, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    doc.build(story or [Spacer(1, 1)])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Użycie: python3 md_to_pdf.py input.md output.pdf")
    build(sys.argv[1], sys.argv[2])
    print(sys.argv[2])
