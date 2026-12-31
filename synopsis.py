"""Synopse zum Weitergeben: bisherige und neue Fassung nebeneinander, als Word- oder PDF-Datei"""
import html
import io
import re
from pathlib import Path

from draft import align, flat
from lawtext import order, paragraph_key
from view import pairs, rows, sides

OLD, NEW = "Bisherige Fassung", "Neue Fassung"
LEGEND = "Entfallenes ist links rot und durchgestrichen, Neues rechts grün und unterstrichen."
RED, GREEN = "A61B1B", "0B6B33"
INDENT = 14  # Punkt je Gliederungsebene


def table(old_sections, new_sections, only_changed=True):
    """Zeilen der Synopse: ('above', Text), ('head', links, rechts) oder ('text', links, rechts). Eine Seite ist eine Liste aus (Einrückung, Bezeichnung, Text)."""
    old, new = ({paragraph_key(s.identifier): s for s in sections} for sections in (old_sections, new_sections))
    for key in sorted({**old, **new}, key=order):
        before, after = old.get(key), new.get(key)
        titles, texts = ([getattr(s, field) if s else "" for s in (before, after)] for field in ("title", "content"))
        same = before and after and titles[0] == titles[1] and flat(texts[0]) == flat(texts[1])
        if same and only_changed:
            continue
        if (after or before).above:
            yield "above", (after or before).above
        name = (after or before).identifier
        left, right = sides(*titles)
        yield "head", [(0, [], [("del" if not after else None, f"{name} "), *left])] if before else [], [(0, [], [("ins" if not before else None, f"{name} "), *right])] if after else []
        for pair in pairs(*texts):
            left, right = map(rows, sides(*pair))
            # Zusammengehörige Nummern stehen nebeneinander, das hält auch die Zellen klein.
            plain = [[" ".join(text for _, text in line[2]) for line in side] for side in (left, right)]
            for i, j in [(n, n) for n in range(len(left))] if len(left) == len(right) else align(*plain):
                yield "text", [] if i is None else [left[i]], [] if j is None else [right[j]]


def intro(name, notes):
    return f"Synopse{f': {name}' if name else ''}", [note for note in notes if note], LEGEND


def word(name, old, new, notes=(), only_changed=True):
    """Inhalt der .docx-Datei. notes: Absätze über der Tabelle, z.B. nicht eingearbeitete Änderungen"""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    title, notes, legend = intro(name, notes)
    document = Document()
    document.core_properties.title, document.core_properties.author, document.core_properties.language = title, "", "de-DE"
    page = document.sections[0]
    page.orientation, page.page_width, page.page_height = WD_ORIENT.LANDSCAPE, Mm(297), Mm(210)
    page.left_margin = page.right_margin = page.top_margin = page.bottom_margin = Mm(18)
    style = document.styles["Normal"]
    style.font.name, style.font.size = "Calibri", Pt(10.5)
    style.paragraph_format.space_after = Pt(3)
    language = OxmlElement("w:lang")
    language.set(qn("w:val"), "de-DE")
    style.element.get_or_add_rPr().append(language)
    document.add_heading(title, 1).runs[0].font.color.rgb = RGBColor(0, 0, 0)
    for note in notes:
        document.add_paragraph(note)
    document.add_paragraph(legend).runs[0].italic = True

    grid = document.add_table(rows=1, cols=2, style="Table Grid")

    def write(cell, side, bold=False):
        for n, (depth, number, text) in enumerate(side):
            paragraph = cell.paragraphs[0] if n == 0 else cell.add_paragraph()
            hang = INDENT if number else 0
            paragraph.paragraph_format.left_indent = Pt(INDENT * 1.4 * depth + hang * 1.4)
            paragraph.paragraph_format.first_line_indent = Pt(-hang * 1.4)
            if hang:
                paragraph.paragraph_format.tab_stops.add_tab_stop(paragraph.paragraph_format.left_indent)
            paragraph.paragraph_format.keep_with_next = bold
            # Leerraum am Ende bleibt außerhalb der Markierung.
            loose = [part for kind, piece in text for part in ((kind, piece.rstrip()), (None, piece[len(piece.rstrip()):])) if part[1]]
            for kind, piece in [*((k, t.rstrip()) for k, t in number), *([(None, "\t")] if number else []), *loose]:
                run = paragraph.add_run(piece)
                run.bold = bold
                if kind:
                    run.font.strike, run.font.underline = kind == "del", kind == "ins"
                    run.font.color.rgb = RGBColor.from_string(RED if kind == "del" else GREEN)

    for cell, text in zip(grid.rows[0].cells, (OLD, NEW)):
        write(cell, [(0, [], [(None, text)])], bold=True)
    repeat = OxmlElement("w:tblHeader")
    grid.rows[0]._tr.get_or_add_trPr().append(repeat)
    for kind, *content in table(old, new, only_changed):
        cells = grid.add_row().cells
        if kind == "above":
            cell = cells[0].merge(cells[1])
            write(cell, [(0, [], [(None, line)]) for line in content[0].splitlines()], bold=True)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            for cell, side in zip(cells, content):
                write(cell, side, bold=kind == "head")
    result = io.BytesIO()
    document.save(result)
    return result.getvalue()


def pdf(name, old, new, notes=(), only_changed=True, tall=False):
    """Inhalt der .pdf-Datei. tall: Zeilen dürfen über den Seitenrand gehen, nötig nur, wenn eine allein höher ist als die Seite"""
    import reportlab
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table
    from reportlab.platypus.doctemplate import LayoutError

    for font, file in (("Vera", "Vera.ttf"), ("Vera-Bold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(font, str(Path(reportlab.__file__).parent / "fonts" / file)))
    glyphs = pdfmetrics.getFont("Vera").face.charToGlyph

    def clean(text):
        text = re.sub("[\u2010\u2011]", "-", re.sub("[\u2007\u2009\u202f]", "\u00a0", text))
        # shortcut: Zeichen, die Vera nicht kennt (griechische Buchstaben), werden „?“. Andere Schrift beilegen, wenn Gesetze mit Formeln dazukommen.
        return html.escape("".join(c if ord(c) in glyphs or c.isspace() else "?" for c in text))

    def markup(pieces):
        tag = {"del": (f'<font color="#{RED}"><strike>', "</strike></font>"), "ins": (f'<font color="#{GREEN}"><u>', "</u></font>"), None: ("", "")}
        return "".join(f"{tag[kind][0]}{clean(text.rstrip())}{tag[kind][1]}{' ' * (text != text.rstrip())}" for kind, text in pieces if text)

    base = ParagraphStyle("base", fontName="Vera", fontSize=8.5, leading=12, spaceAfter=2, splitLongWords=1)
    bold = ParagraphStyle("bold", base, fontName="Vera-Bold", keepWithNext=1)
    middle = ParagraphStyle("middle", bold, alignment=1)

    def cell(side, style=base):
        fresh = lambda number: colors.HexColor(f"#{RED if number[0][0] == 'del' else GREEN}") if number and number[0][0] else colors.black
        return [Paragraph(markup(text), ParagraphStyle("line", style, leftIndent=INDENT * depth + (INDENT * 1.3 if number else 0), bulletIndent=INDENT * depth,
                                                       bulletFontName=style.fontName, bulletFontSize=style.fontSize, bulletColor=fresh(number)),
                          bulletText=clean("".join(t for _, t in number).strip()) if number else None) for depth, number, text in side] or ""

    title, notes, legend = intro(name, notes)
    heads = ["", ""]
    data, look = [[cell([(0, [], [(None, text)])], bold) for text in (OLD, NEW)]], [
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEEEEE"))]
    for kind, *content in table(old, new, only_changed):
        if kind == "above":
            look.append(("SPAN", (0, len(data)), (1, len(data))))
            data.append([[Paragraph(clean(line), middle) for line in content[0].splitlines()], ""])
            continue
        cells = [cell(side, bold if kind == "head" else base) for side in content]
        if kind == "head":
            heads = cells
            continue
        # Die Überschrift teilt sich die Zelle mit der ersten Zeile, damit sie nicht allein am Seitenende steht.
        data.append([[*head, *text] for head, text in zip(heads, cells)])
        heads = ["", ""]
    result, width = io.BytesIO(), landscape(A4)[0] - 36 * mm

    def footer(canvas, document):
        canvas.setFont("Vera", 7.5)
        canvas.drawRightString(landscape(A4)[0] - 18 * mm, 9 * mm, f"Seite {document.page}")

    document = SimpleDocTemplate(result, pagesize=landscape(A4), leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=16 * mm, title=title, lang="de-DE")
    story = [
        Paragraph(clean(title), ParagraphStyle("title", bold, fontSize=14, leading=18, spaceAfter=6)),
        *(Paragraph(clean(note), base) for note in notes), Paragraph(clean(legend), base), Spacer(1, 6),
        Table(data, colWidths=[width / 2] * 2, repeatRows=1, splitInRow=int(tall), style=look),
    ]
    try:
        document.build(story, onFirstPage=footer, onLaterPages=footer)
    except LayoutError:
        if tall:
            raise
        return pdf(name, old, new, notes, only_changed, tall=True)
    return result.getvalue()
