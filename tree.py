"""Das bisherige Gesetz als Baum: Abschnitt, Paragraph, Absatz, Satz, Nummer, Buchstabe. Badges zeigen, wo sich etwas ändert."""
import html
import re
from itertools import groupby
from typing import NamedTuple

from draft import align, flat
from lawtext import ENUM, LEVELS, MONTHS, QUOTE, items, order, paragraph_key, sentences, subsections, without_page_headers
from view import markup, merged

CHANGED, ALL, NONE = "Geänderte", "Alles", "Nichts"

CSS = """<style>
.tree { font-size: .98rem; line-height: 1.5; border: 1px solid rgba(128,128,128,.3); border-radius: .5rem; padding: .6rem 1rem 1rem;
  overflow-wrap: anywhere; hyphens: auto; }
.tree details, .tree .leaf { margin: .1rem 0; }
.tree .kids { margin-left: .5rem; padding-left: 1rem; border-left: 1px solid rgba(128,128,128,.35); }
.tree summary { cursor: pointer; list-style: none; padding: .2rem .4rem .2rem 1.4rem; border-radius: .3rem; position: relative; }
.tree summary::-webkit-details-marker { display: none; }
.tree summary::before { content: "▸"; position: absolute; left: .35rem; opacity: .65; }
.tree details[open] > summary::before { content: "▾"; }
.tree summary:hover { background: rgba(128,128,128,.12); }
.tree summary:focus-visible { outline: 2px solid currentColor; }
.tree .leaf { padding: .2rem .4rem .2rem 1.4rem; white-space: pre-line; }
.tree .name { font-weight: 600; margin-right: .35rem; white-space: nowrap; }
.tree .division > summary { font-weight: 600; }
.tree .preview { opacity: .65; }
.tree details[open] > summary > .preview { display: none; }
.tree .tag { font-size: .74rem; font-weight: 600; padding: .08rem .5rem; margin-left: .4rem; border-radius: 1rem; white-space: nowrap;
  background: rgba(128,128,128,.2); }
.tree .tag.changed { background: rgba(255,170,0,.32); }
.tree .tag.new { background: rgba(0,170,80,.28); }
.tree .tag.gone { background: rgba(255,60,60,.26); }
.tree .tag.open { background: none; box-shadow: inset 0 0 0 1.5px rgba(230,90,0,.9); }
.tree del { background: rgba(255,60,60,.22); }
.tree ins { background: rgba(0,170,80,.25); text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 3px; }
.tree.matrix { overflow-x: auto; hyphens: manual; overflow-wrap: normal; padding: .4rem .8rem; }
.tree.matrix table { border-collapse: collapse; width: 100%; margin: 0; }
.tree.matrix th, .tree.matrix td { border: 0; border-bottom: 1px solid rgba(128,128,128,.25); padding: .4rem .6rem; text-align: left; font-size: .85rem; vertical-align: top; }
.tree.matrix tr:last-child > * { border-bottom: 0; }
.tree.matrix th:first-child { position: sticky; left: 0; background: Canvas; min-width: 9rem; hyphens: auto; }
@media (min-width: 701px) { .tree.matrix th:first-child { min-width: 14rem; } }
.tree.matrix .tag { margin-left: 0; white-space: nowrap; }
@media (max-width: 700px) { .tree { padding: .4rem; } .tree .kids { margin-left: .2rem; padding-left: .4rem; } }
</style>"""


class Node(NamedTuple):
    name: str  # 'Absatz 1', leer bei Text ohne eigene Bezeichnung
    text: str  # eigener Text ohne den der Kinder
    kids: list
    full: str  # ganzer Wortlaut, zum Vergleichen


class Change(NamedTuple):
    """Ein Knoten beider Fassungen"""
    name: str
    status: str  # '', 'changed', 'new' oder 'gone', nur für den eigenen Text
    renamed: str
    pieces: list
    kids: list
    count: int  # Änderungen hier und darunter


def parse_list(text, level=0):
    """(eigener Text, Gliederungspunkte)"""
    for depth in range(level, len(LEVELS)):
        found = items(text, 0, len(text), depth)
        if found:
            kids = []
            for label, start, end in found:
                body = text[start + len(label):end].strip()
                own, below = parse_list(body, depth + 1)
                kids.append(Node(f"{LEVELS[depth][0]} {label.strip(').')}", own, below, body))
            rest = text[found[-1][2]:].strip()
            return text[:found[0][1]].strip(), kids + ([Node("", rest, [], rest)] if rest else [])
    return text.strip(), []


def parse_text(text):
    """Mehrere Sätze werden Knoten, ein einzelner gehört zum Knoten darüber."""
    spans = sentences(text, 0, len(text))
    if len(spans) < 2:
        return parse_list(text)
    return "", [Node(f"Satz {n}", *parse_list(text[a:b]), text[a:b]) for n, (a, b) in enumerate(spans, 1)]


def parse(section):
    parts = subsections(section.content)
    front = section.content[:parts[0][1]].strip() if parts else section.content
    own, kids = parse_text(front) if front else ("", [])
    for key, start, end in parts:
        body = section.content[start + len(key) + 2:end].strip()
        kids.append(Node(f"Absatz {key}", *parse_text(body), body))
    return Node(section.identifier, own, kids, section.content)


def single(node, status="", kind=None):
    """Knoten, den es nur in einer Fassung gibt oder der gleich geblieben ist; nur der oberste trägt den Badge"""
    kind = {"new": "ins", "gone": "del"}.get(status, kind)
    return Change(node.name, status, "", [(kind, node.text)] if node.text else [], [single(kid, kind=kind) for kid in node.kids], int(bool(status)))


def compare(old, new):
    renamed = new.name if old.name != new.name else ""
    if flat(old.full) == flat(new.full) and not renamed:
        return single(old)
    if flat(old.full) and not flat(new.full):
        return single(old, "gone")
    status = "changed" if flat(old.text) != flat(new.text) else ""
    counted = any(kid.name.startswith("Satz") for kid in old.kids + new.kids)
    labels = None if counted else ([kid.name for kid in old.kids], [kid.name for kid in new.kids])
    kids = [
        single(new.kids[j], "new") if i is None else single(old.kids[i], "gone") if j is None else compare(old.kids[i], new.kids[j])
        for i, j in align([flat(kid.full) for kid in old.kids], [flat(kid.full) for kid in new.kids], labels)
    ]
    # Satznummern verschieben sich von selbst, das ist keine eigene Änderung.
    count = bool(status) + (bool(renamed) and not old.name.startswith("Satz")) + sum(kid.count for kid in kids)
    return Change(old.name, status, renamed, merged(old.text, new.text), kids, count)


def tag(kind, text):
    return f'<span class="tag {kind}">{html.escape(text)}</span>'


def changes(count):
    return "1 Änderung" if count == 1 else f"{count} Änderungen"


def words(node):
    """Textanfang für zugeklappte Knoten"""
    return " ".join("".join(text for _, text in node.pieces).split()) or next((w for w in map(words, node.kids) if w), "")


def draw(node, expand, title="", extra=""):
    tags = {"new": tag("new", "neu"), "gone": tag("gone", "aufgehoben"), "changed": tag("changed", "geändert")}.get(node.status, "")
    if node.renamed:
        tags += tag("", f"wird {node.renamed}")
    below = sum(kid.count for kid in node.kids)
    if below:
        tags += tag("changed", changes(below) + (" darunter" if node.status or node.renamed else ""))
    name = f'<span class="name">{html.escape(node.name)}</span>' if node.name else ""
    text = title + ("" if title and node.kids and not node.pieces else f" <span>{markup(node.pieces)}</span>" if node.pieces else "")
    if not node.kids:
        if not title:
            return f'<div class="leaf">{name}{text}{tags}{extra}</div>'
        return (f'<details{" open" * (expand == ALL or expand == CHANGED and node.count > 0)}><summary>{name}{title}{tags}{extra}</summary>'
                f'<div class="kids"><div class="leaf">{markup(node.pieces)}</div></div></details>')
    preview = ""
    if not text:
        start = words(node)
        preview = f'<span class="preview">{html.escape(start[:90])}{" …" * (len(start) > 90)}</span>'
    opened = expand == ALL or expand == CHANGED and node.count > 0
    return (f'<details{" open" * opened}><summary>{name}{text}{preview}{tags}{extra}</summary>'
            f'<div class="kids">{"".join(draw(kid, expand) for kid in node.kids)}</div></details>')


def render(old_sections, new_sections, expand=CHANGED, unresolved=None):
    """unresolved: {Paragraphennummer: Anzahl nicht eingearbeiteter Änderungen}"""
    old, new = ({paragraph_key(s.identifier): s for s in sections} for sections in (old_sections, new_sections))
    entries, division = [], ""
    for key in sorted({**old, **new}, key=order):
        before, after = old.get(key), new.get(key)
        division = (before or after).above or division
        if not before:
            node = single(parse(after), "new")
        elif not after:
            node = single(parse(before), "gone")
        else:
            node = compare(parse(before), parse(after))
        titles = [s.title if s else "" for s in (before, after)]
        if not before or not after or node.status == "gone":
            heading = [("ins" if not before else "del", titles[1] if not before else titles[0])]
        else:
            heading = merged(*titles)
            if titles[0] != titles[1]:
                node = node._replace(count=node.count + 1)
        extra = tag("changed", "Überschrift geändert") if before and after and node.status != "gone" and titles[0] != titles[1] else ""
        missing = (unresolved or {}).get(key, 0)
        if missing:
            extra += tag("open", f"{missing} nicht eingearbeitet")
        entries.append((division, node, draw(node, expand, f"<span>{markup(heading)}</span>" if any(t for _, t in heading) else "<span></span>", extra)))
    body = ""
    for above, group in groupby(entries, key=lambda entry: entry[0]):
        group = list(group)
        inner, count = "".join(page for _, _, page in group), sum(node.count for _, node, _ in group)
        if above:
            opened = " open" * (expand == ALL or expand == CHANGED and count > 0)
            inner = (f'<details class="division"{opened}><summary>{html.escape(" · ".join(above.splitlines()))}'
                     f'{tag("changed", changes(count)) if count else ""}</summary><div class="kids">{inner}</div></details>')
        body += inner
    return f'<div class="tree" lang="de">{body}</div>'


# Das Änderungsgesetz als Baum: Artikel, Nummer, Buchstabe, Doppelbuchstabe, neuer Wortlaut

DEPTHS = (*LEVELS, ("Dreifachbuchstabe", "(?:" + "|".join(c * 3 for c in "abcdefghijklmnopqrstuvwxyz") + r")\)"))
NUMBER = r"(?:\d+[a-z]?|[a-z]{1,2})\b"
UNIT = r"(?:Absatz|Absätze|Nummern?|Satz|Sätze|Buchstaben?|Doppelbuchstaben?|§§?)"
VERBS = (
    (r"\bersetzt\b", "changed", "ersetzt"),
    (r"\bgefasst\b", "changed", "neu gefasst"),
    (r"\b(?:eingefügt|angefügt|vorangestellt)\b", "new", "eingefügt"),
    (r"\bgestrichen\b", "gone", "gestrichen"),
    (r"\baufgehoben\b", "gone", "aufgehoben"),
    # „wird Absatz 3“, aber nicht „wird Absatz 3 aufgehoben“
    (rf"\b(?:wird|werden)\s+(?:die\s+|zu\s+(?:de[mnr]\s+)?)?{UNIT}\s+{NUMBER}(?:\s*(?:,|und|bis)\s*{NUMBER})*\s*(?:[.;,]|$|und\s+(?:wird|werden|de[rnm]|die|das)\b)", "", "umnummeriert"),
)


def commands(text):
    """Zeilen in Glieder zerlegt: [(Tiefe, Bezeichnung, Text)], Tiefe -1 ist der Einleitungssatz. Zitate bleiben ganz."""
    quotes, result, position = [m.span() for m in re.finditer(QUOTE, text)], [(-1, "", "")], 0
    for line in text.splitlines(keepends=True):
        inside = any(start < position < end for start, end in quotes)
        # "22. Dezember" am Zeilenanfang ist ein Datum.
        found = None if inside else next(((depth, m) for depth, (_, pattern) in enumerate(DEPTHS)
                                          if (m := re.match(rf"\s*({pattern})\s+(?!(?:{MONTHS})\b)", line))), None)
        if found:
            depth, m = found
            result.append((depth, f"{DEPTHS[depth][0]} {m[1].strip(').')}", line[m.end():]))
        else:
            result[-1] = (*result[-1][:2], result[-1][2] + line)
        position += len(line)
    return result


def unwrap(text):
    """Zeilenumbrüche der Druckfassung entfernen, die vor Gliedern und um Überschriften bleiben."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    result, heading = "", False
    for n, line in enumerate(lines):
        paragraph = re.fullmatch(r"„?§\s*\d+[a-z]?", line)
        result += ("\n" if paragraph or heading or re.match(rf"{ENUM}\s", line) else " ") * bool(n) + line
        heading = bool(paragraph) or heading and line[-1] not in ".,;:" and n > 0 and bool(re.fullmatch(r"„?§\s*\d+[a-z]?", lines[n - 1]))
    return result


def split_quotes(text):
    """(Befehl, neuer Wortlaut) als Textstücke: was wegfällt 'del', was hinzukommt 'ins'"""
    parts = re.split(f"({QUOTE})", text)
    head, block, kind = [], [], None
    for n, part in enumerate(parts):
        if not n % 2:
            (block if block else head).append((None, " ".join(part.split()) if block else re.sub(r"\s+", " ", part)))
            continue
        before, after = parts[n - 1], " ".join(parts[n + 1::2])
        if block or before.rstrip().endswith(":"):
            block.append(("ins", unwrap(part)))
            continue
        verb = re.search(r"\b(ersetzt|gestrichen|aufgehoben|eingefügt|angefügt|vorangestellt|gefasst)\b", after)
        if re.fullmatch(r"\s*(?:,|und|oder)\s*", before):
            pass  # „A“ und „B“ gehören zusammen
        elif re.search(r"\bdurch\s+(?:\w+\s+){0,3}$", before):
            kind = "ins"
        elif not verb or re.search(r"\b(?:nach|vor|hinter)\s+(?:jeweils\s+)?de[mnr]\s+(?:\w+\s+){1,2}$", before, re.I):
            kind = None
        else:
            kind = "del" if verb[1] in ("ersetzt", "gestrichen", "aufgehoben") else "ins"
        head.append((kind, " ".join(part.split())))
    return [p for p in head if p[1]], [p for p in block if p[1]]


def draw_command(name, text, below, expand):
    """(HTML, Anzahl der Befehle) für ein Glied samt Untergliederung"""
    head, block = split_quotes(text.strip())
    prose = " ".join(part.strip() for part in re.split(QUOTE, text))
    tags = "".join(tag(kind, label) for pattern, kind, label in VERBS if re.search(pattern, prose))
    kids, count = nest(below, expand)
    # Ein Glied mit Untergliederung zählt nur, wenn es selbst etwas anordnet.
    count += bool(tags)
    if below and count:
        tags += tag("", "1 Befehl" if count == 1 else f"{count} Befehle")
    name = f'<span class="name">{html.escape(name)}</span>' if name else ""
    row = f"{name} <span>{markup(head)}</span>{tags}"
    if block:
        kids = f'<div class="leaf">{markup(block)}</div>' + kids
    if not kids:
        return f'<div class="leaf">{row}</div>', count
    return f'<details{" open" * (expand != NONE)}><summary>{row}</summary><div class="kids">{kids}</div></details>', count


def nest(entries, expand):
    page, count = "", 0
    while entries:
        (depth, name, text), *entries = entries
        size = next((n for n, entry in enumerate(entries) if entry[0] <= depth), len(entries))
        part, number = draw_command(name, text, entries[:size], expand)
        page, count, entries = page + part, count + number, entries[size:]
    return page, count


def render_amendment(text, expand=ALL):
    """Mehrere Artikel sind zunächst zugeklappt."""
    text = without_page_headers(text)
    parts = [part for part in re.split(r"^(?=[ \t]*Artikel[ \t]+(?:\d+[a-z]?|\[Nummer\])[ \t]*$)", text, flags=re.M) if part.strip()]
    body = ""
    for part in parts:
        title = []
        if re.match(r"\s*Artikel\s", part):
            lines = part.strip().splitlines()
            title = lines[:2] if len(lines) > 1 and lines[1].strip()[-1:] not in tuple(".:,;") else lines[:1]
            part = "\n".join(lines[len(title):])
        (_, _, intro), *entries = commands(part)
        page, count = draw_command("", intro, [], expand) if intro.strip() else ("", 0)
        below, number = nest(entries, expand)
        count += number
        if title:
            badge = tag("", "1 Befehl" if count == 1 else f"{count} Befehle") if count else ""
            page = (f'<details class="division"{" open" * (expand != NONE and len(parts) == 1)}><summary>'
                    f'{html.escape(" · ".join(line.strip() for line in title))}{badge}</summary><div class="kids">{page}{below}</div></details>')
        else:
            page += below
        body += page
    return f'<div class="tree" lang="de">{body}</div>'
