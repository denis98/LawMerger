"""Darstellung von Gesetzen als HTML: Synopse, Änderungen im Text oder reine Lesefassung."""
import html
import re

from draft import align, flat
from lawtext import diff, order, paragraph_key, subsections

LABEL = re.compile(r"(?:\(\d+[a-z]?\)|\d+[a-z]?\.|[a-z]{1,2}\))(?:\s+|$)")
SYNOPSIS, INLINE, CLEAN = "Gegenüberstellung", "Änderungen im Text", "Neue Fassung lesen"

CSS = """<style>
.law { font-family: Charter, "Source Serif 4", "Bitstream Charter", Cambria, Georgia, serif; font-size: 1.05rem; line-height: 1.6;
  hyphens: auto; overflow-wrap: break-word; border: 1px solid rgba(128,128,128,.3); border-radius: .5rem; }
.law.one { max-width: 48rem; padding: .5rem 2rem 1.5rem; }
.law.two { display: grid; grid-template-columns: 1fr 1fr; }
.law.two > div { padding: .15rem 1.5rem; min-width: 0; }
.law.two > .right { border-left: 1px solid rgba(128,128,128,.3); }
.law.two > .wide { grid-column: 1 / -1; }
.law .side { font: 600 .85rem "Source Sans Pro", sans-serif; padding-top: .7rem; padding-bottom: .7rem; border-bottom: 1px solid rgba(128,128,128,.3); }
.law h4 { font-family: inherit; font-size: 1.2rem; line-height: 1.35; margin: 1.4rem 0 .4rem; padding: 0; hyphens: manual; }
.law h4 .par { white-space: nowrap; margin-right: .35rem; }
.law .above { text-align: center; font-weight: 600; margin: 1.6rem 0 .2rem; white-space: pre-line; }
.law .badge { font: 600 .72rem "Source Sans Pro", sans-serif; padding: .1rem .45rem; margin-left: .5rem; border-radius: 1rem;
  background: rgba(128,128,128,.18); vertical-align: middle; white-space: nowrap; }
.law .line { display: flex; margin: .35rem 0; }
.law .line > .no { flex: 0 0 2.3rem; }
.law .line > .txt { flex: 1; min-width: 0; }
.law .in1 { margin-left: 2.3rem; } .law .in2 { margin-left: 4.6rem; } .law .in3 { margin-left: 6.9rem; }
.law del { background: rgba(255,60,60,.22); text-decoration: line-through; }
.law ins { background: rgba(0,170,80,.25); text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 3px; }
.law .empty { opacity: .6; font-style: italic; }
@media (max-width: 700px) {
  .law.two { grid-template-columns: 1fr; } .law.two > .right { border-left: 0; border-bottom: 1px solid rgba(128,128,128,.3); }
  .law.two > .side { display: none; } .law.one { padding: .5rem 1rem 1rem; }
  .law .in2 { margin-left: 2.3rem; } .law .in3 { margin-left: 3.5rem; }
}
</style>"""


def markup(pieces):
    """[(None, 'del' oder 'ins'; Text)] -> HTML. Leerraum am Ende bleibt außerhalb der Markierung."""
    result = ""
    for kind, text in pieces:
        body = text.rstrip()
        result += (f"<{kind}>{html.escape(body)}</{kind}>" if kind and body else html.escape(body)) + text[len(body):]
    return result


def cut(pieces, length):
    """Teilt die Stücke nach length Zeichen."""
    head, tail = [], []
    for kind, text in pieces:
        head.append((kind, text[:length]))
        tail.append((kind, text[length:]))
        length = max(length - len(text), 0)
    return [p for p in head if p[1]], [p for p in tail if p[1]]


def rows(pieces):
    """Zeilen als [(Einrückung, Stücke der Bezeichnung, Stücke des Texts)]"""
    split = [[]]
    for kind, text in pieces:
        first, *more = text.split("\n")
        split[-1].append((kind, first))
        split += [[(kind, part)] for part in more]
    result, inside = [], 0
    for row in split:
        plain = "".join(text for _, text in row)
        if not plain.strip():
            continue
        label = LABEL.match(plain)
        if not label:
            result.append((inside, [], row))
            continue
        name = label[0].strip()
        # Außerhalb eines Absatzes beginnt die Aufzählung ganz links.
        inside = 1 if name[0] == "(" else inside
        depth = 0 if name[0] == "(" else inside + (0 if name[0].isdigit() else len(name) - 1)
        result.append((min(depth, 3), *cut(row, label.end())))
    return result


def lines(pieces):
    """Absätze, Nummern und Buchstaben eingerückt, die Bezeichnung hängt links."""
    return "".join(f'<div class="line in{depth}">' + (f'<div class="no">{markup(number)}</div>' if number else "") + f'<div class="txt">{markup(text)}</div></div>'
                   for depth, number, text in rows(pieces))


def sides(old, new):
    """Stücke für links (gestrichen markiert) und rechts (neu markiert)"""
    before, after = diff(old, new)
    return [("del" if changed else None, text) for changed, text in before], [("ins" if changed else None, text) for changed, text in after]


def merged(old, new):
    """Beide Fassungen in einem Text: Gestrichenes, dann Neues, dann Gleiches"""
    (left, right), result = sides(old, new), []
    while left or right:
        if left and left[0][0]:
            result.append(left.pop(0))
        elif right and right[0][0]:
            if result and result[-1][0] == "del" and not result[-1][1][-1].isspace() and not right[0][1][0].isspace():
                result.append((None, " "))
            result.append(right.pop(0))
        else:
            left.pop(0)
            result.append(right.pop(0))
    return result


def blocks(content):
    """Text vor dem ersten Absatz und die Absätze als [(Bezeichnung, Text)]"""
    parts = subsections(content)
    front = content[:parts[0][1]] if parts else content
    return ([("", front.strip())] if front.strip() else []) + [(key, content[a:b]) for key, a, b in parts]


def pairs(old, new):
    """Zusammengehörige Absätze beider Fassungen, '' wo einer fehlt"""
    if old == new:
        return [(old, new)]
    a, b = blocks(old), blocks(new)
    body = lambda block: flat(block[1].split(")", 1)[-1] if block[0] else block[1])
    matched = align([body(x) for x in a], [body(x) for x in b], ([x[0] for x in a], [x[0] for x in b]))
    return [("" if i is None else a[i][1], "" if j is None else b[j][1]) for i, j in matched]


def render(old_sections, new_sections, mode=SYNOPSIS, only_changed=False):
    """(HTML, Anzahl ausgeblendeter Paragraphen)"""
    old, new = ({paragraph_key(s.identifier): s for s in sections} for sections in (old_sections, new_sections))
    two, body, hidden = mode == SYNOPSIS, "", 0
    if two:
        body += '<div class="side">Bisherige Fassung</div><div class="side right">Neue Fassung</div>'
    for key in sorted({**old, **new}, key=order):
        before, after = old.get(key), new.get(key)
        titles = [s.title if s else "" for s in (before, after)]
        texts = [s.content if s else "" for s in (before, after)]
        same = before and after and titles[0] == titles[1] and flat(texts[0]) == flat(texts[1])
        if same and only_changed and mode != CLEAN:
            hidden += 1
            continue
        if mode == CLEAN and not after:
            continue
        name = html.escape((after or before).identifier)
        status = "" if same or mode == CLEAN else "neu" if not before else "aufgehoben" if not after or not flat(texts[1]) and flat(texts[0]) else "geändert"
        badge = f'<span class="badge">{status}</span>' if status else ""
        heading = lambda pieces, extra="": f'<h4><span class="par">{name}</span>{markup(pieces)}{extra}</h4>'
        above = html.escape((after or before).above)
        if above:
            body += f'<div class="wide above">{above}</div>'
        if two:
            left, right = sides(*titles)
            body += f"<div>{heading(left) if before else ''}</div>"
            body += f"<div class=\"right\">{heading(right, badge) if after else f'<h4>{badge}</h4>'}</div>"
            for a, b in pairs(*texts):
                left, right = sides(a, b)
                body += f'<div>{lines(left)}</div><div class="right">{lines(right)}</div>'
        elif mode == INLINE:
            body += heading(merged(*titles), badge) + "".join(lines(merged(a, b)) for a, b in pairs(*texts))
        else:
            body += heading([(None, titles[1])]) + lines([(None, texts[1])])
    if two:
        body += '<div></div><div class="right" style="height:1rem"></div>'
    return f'<div class="law {"two" if two else "one"}" lang="de">{body}</div>', hidden
