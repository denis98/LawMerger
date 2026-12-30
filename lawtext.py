"""Textoperationen auf Gesetzen, ohne Sprachmodell. Alles außerhalb der gefundenen Stellen bleibt zeichengleich."""
import re
from difflib import SequenceMatcher

ENUM = r"(?:\d+[a-z]?\.|[a-z]{1,2}\)|\(\d+[a-z]?\))"


class Unresolved(Exception):
    """Die Änderung lässt sich nicht eindeutig einarbeiten."""


def paragraph_key(text):
    """'§ 2 Absatz 1' -> '2'. Modelle liefern mal Absätze mit, mal geschützte Leerzeichen (U+202F)."""
    match = re.search(r"§+\s*(\d+[a-z]?)\b", text)
    return match[1] if match else text.strip()


def order(key):
    """'1' < '1a' < '2' < '10'"""
    number, letter = re.fullmatch(r"(\d+)([a-z]?)", key).groups()
    return int(number), letter


UNITS = "Abschnitt|Unterabschnitt|Kapitel|Teil|Buch|Titel|Untertitel"
ORDINALS = "Erst|Zweit|Dritt|Viert|Fünft|Sechst|Siebt|Siebent|Acht|Neunt|Zehnt|Elft|Zwölft"
DIVISION = rf"(?:(?:{UNITS})\s+(?:\d+[a-z]?|[IVX]+)|(?:{ORDINALS})e[rs]?\s+(?:{UNITS}))\b"


def split_law(text):
    """Zerlegt ein Gesetz in (Paragraph, Überschrift, Inhalt, Gliederung davor wie 'Abschnitt 2')."""
    text = re.sub(r"^[ \t]*Nichtamtliches Inhaltsverzeichnis[ \t]*$", "", text, flags=re.M)
    # Eine Zeile, die mit einem Verweis beginnt ("§ 2 Absatz 1 ..."), ist keine Überschrift.
    found = list(re.finditer(r"^[ \t]*(§\s*\d+[a-z]?)(?:[ \t]+(?!Abs|Satz|Nr\.|Nummer|Buchst|und |bis )(.*))?$", text, re.M))
    # Eine Inhaltsübersicht nennt alle Paragraphen schon einmal, aber ohne Sätze.
    again = next((n for n, h in enumerate(found) if n and paragraph_key(h[1]) == paragraph_key(found[0][1])), 0)
    if again and not re.search(r"\.[ \t]*$", text[found[0].start():found[again].start()], re.M):
        found = found[again:]
    heads = []
    for head in found:
        if not heads or order(paragraph_key(head[1])) > order(paragraph_key(heads[-1][1])):
            heads.append(head)
    ends = [h.start() for h in heads[1:]] + [len(text)]
    # Vor dem ersten Paragraphen: nur die Gliederung, nicht Name, Datum und Inhaltsübersicht.
    front = [l.strip() for l in text[:heads[0].start()].splitlines() if l.strip()] if heads else []
    front = front[max((n + 1 for n, l in enumerate(front) if l.startswith("§")), default=0):]
    first = next((n for n, l in enumerate(front) if re.match(DIVISION, l)), len(front))
    sections, above = [], "\n".join(front[first:])
    for h, end in zip(heads, ends):
        lines = [l.strip() for l in text[h.end():end].splitlines() if l.strip()]
        # Gliederungsüberschriften stehen am Ende des vorigen Paragraphen, gehören aber zum nächsten.
        cut = next((n for n, l in enumerate(lines) if re.match(DIVISION, l) and not any(x[-1] in ".,;:" for x in lines[n:])), len(lines))
        title, content = (h[2] or "").strip(), "\n".join(lines[:cut])
        if not title:
            title, content = split_heading(paragraph_key(h[1]), title, content)
        sections.append((h[1], title, content, above))
        above = "\n".join(lines[cut:])
    return sections


def join_law(name, sections):
    """Gegenstück zu split_law: das Gesetz als Text."""
    blocks = [name] if name else []
    for s in sections:
        blocks += [s.above] if s.above else []
        blocks.append(f"{s.identifier} {s.title}".strip() + f"\n{s.content}")
    return "\n\n".join(blocks) + "\n"


def without_page_headers(amendments):
    """Seitenköpfe des Bundesgesetzblatts stehen mitten im Text, auch in Zitaten."""
    return re.sub(r"^(?:Bundesgesetzblatt Jahrgang .*|[ \t]*Seite \d+ von \d+[ \t]*)\n?", "", amendments, flags=re.M)


def split_articles(amendments):
    """Artikel eines Mantelgesetzes als [(Überschrift, Text)]. Artikel ohne Änderungsbefehl (Inhaltsübersicht) fehlen."""
    parts = re.split(r"^(?=[ \t]*Artikel[ \t]+\d+[a-z]?[ \t]*$)", amendments, flags=re.M)
    return [(" · ".join(part.strip().splitlines()[:2]), part) for part in parts
            if re.match(r"\s*Artikel\s+\d", part) and re.search(r"\b(?:geändert|gefasst|ersetzt|eingefügt|angefügt|aufgehoben|gestrichen)\b", part)]


def find(text, needle):
    """Alle Fundstellen als (Anfang, Ende); Leerraum und geschützte Bindestriche dürfen abweichen."""
    needle = re.sub("[\u2010\u2011]", "-", needle).strip()
    if not needle:
        return []
    pattern = r"\s+".join(re.escape(word) for word in needle.split()).replace(r"\-", "[-\u2010\u2011]")
    if needle[0].isalnum():
        pattern = r"(?<!\w)" + pattern
    if needle[-1].isalnum():
        pattern += r"(?!\w)"
    return [m.span() for m in re.finditer(pattern, text)]


def quote(amendments, value):
    """Wortlaut von value aus dem Änderungsgesetz ohne dessen Zeilenumbrüche, None falls er dort nicht steht."""
    # Modelle nehmen gern den Punkt nach dem schließenden Anführungszeichen mit.
    spans = find(amendments, value) or find(amendments, value[:-1])
    if not spans:
        return None
    return re.sub(rf"\s*\n\s*(?!{ENUM}\s)", " ", amendments[slice(*spans[0])])


def unused_quotes(amendments, used):
    """Zitate des Änderungsgesetzes, deren Ende in keinem der verwendeten Texte vorkommt."""
    squeeze = lambda text: re.sub(r"[\s\u2010\u2011-]", "", text)
    used = [squeeze(text) for text in used]
    return [q for q in re.findall(r"„([^“]+)“", amendments) if not any(squeeze(q)[-60:] in text for text in used)]


def subsections(content):
    """Absätze als [(Nummer, Anfang, Ende)]"""
    heads = list(re.finditer(r"^\((\d+[a-z]?)\)", content, re.M))
    ends = [h.start() for h in heads[1:]] + [len(content)]
    return [(h[1], h.start(), len(content[:end].rstrip())) for h, end in zip(heads, ends)]


MONTHS = "Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember"
# Nur was vor einem Großbuchstaben oder § stehen kann. "Art" fehlt, weil Sätze oft mit "ähnlicher Art." enden.
# shortcut: feste Liste, "usw." und "a. F." gelten vor einem Großbuchstaben als Satzende. Ergänzen, wenn ein Gesetz weitere Abkürzungen nutzt.
ABBREVIATIONS = (
    r"\b(?i:Abs|Abschn|Kap|Nrn?|Buchst|Ziff|(?:BG|RG|GV|G|A)B[lI]|BAnz|Dr|Prof|Mio|Mrd|Tsd|bzw|bspw|ca|einschl|evtl|gem|ggf|inkl|insb|insbes|sog|vgl|zzgl|abzgl"
    r"|i\.\s*V\.\s*m|i\.\s*S\.\s*[dv]|i\.\s*H\.\s*v|i\.\s*d\.\s*R|z\.\s*(?:B|T|Zt|Hd)|d\.\s*h|u\.\s*[aU]|o\.\s*g)$"
)


LEVELS = (
    ("Nummer", r"\d+[a-z]?\."),
    ("Buchstabe", r"[a-z]\)"),
    ("Doppelbuchstabe", "(?:" + "|".join(c * 2 for c in "abcdefghijklmnopqrstuvwxyz") + r")\)"),
)


def inside_item(text, position):
    """Liegt das Satzende in einem Aufzählungsglied? Dann zählt es nicht zu den Sätzen des Absatzes."""
    line = text[text.rfind("\n", 0, position) + 1:]
    if any(re.match(rf"{pattern}\s", line) for _, pattern in LEVELS) and text[position:position + 1] not in ("", "\n"):
        return True
    # Nach dem Satzende geht eine Aufzählung weiter, die davor begonnen hat.
    opened = len(LEVELS)
    for m in re.finditer("|".join(rf"(^{pattern}(?=\s))" for _, pattern in LEVELS), text[position:], re.M):
        level = m.lastindex - 1
        if m[0] in ("1.", "a)", "aa)"):
            opened = min(opened, level)
        elif level < opened:
            return re.search(rf"^{LEVELS[level][1]}\s", text[:position], re.M) is not None
    return False


def sentences(content, start, end):
    """Sätze als [(Anfang, Ende)]. Eine Aufzählung gehört zu dem Satz, der sie einleitet."""
    text = content[:end]
    start += len(re.match(r"(?:\(\d+[a-z]?\)\s*)?", text[start:])[0])
    spans = []
    for stop in re.finditer(r"[.!?](?=\s+[A-ZÄÖÜ„§])", text):
        before = text[start:stop.start()]
        number = re.search(r"(^|\s)\d+[a-z]?$", before)
        if stop.start() < start or re.search(ABBREVIATIONS, before):
            continue
        # Punkt innerhalb von "i. V. m." oder "a. F."
        if re.search(r"\b[^\W\d_]$", before) and re.match(r"\s+[^\W\d_]\.", text[stop.end():]):
            continue
        # "16. Dezember", "das 67. Lebensjahr" und "1. Der Name" am Zeilenanfang beenden keinen Satz.
        if number and (number[1] in ("", "\n") or re.match(rf"\s+(?:(?:{MONTHS})\b|Lebens(?:jahr|monat)|Kalendermonats)", text[stop.end():])
                       or re.search(r"\b(?:d(?:as|er|es|em|en|ie)|am|[zv]om|zu[mr]|im)\s+\d+$", before)):
            continue
        if inside_item(text[start:], stop.end() - start):
            continue
        spans.append((start, stop.end()))
        start = stop.end() + len(re.match(r"\s*", text[stop.end():])[0])
    if start < end:
        spans.append((start, end))
    return spans


def label_order(label):
    label = label.strip("().")
    return order(label) if label[0].isdigit() else (0, label)


def items(content, start, end, level):
    """Glieder einer Aufzählung als [(Bezeichnung, Anfang, Ende)], level zählt in LEVELS."""
    heads = [(m[0], start + m.start()) for m in re.finditer(rf"^{LEVELS[level][1]}(?=\s)", content[start:end], re.M)]
    result = []
    for n, (label, first) in enumerate(heads):
        if n + 1 < len(heads):
            last = heads[n + 1][1]
        else:
            # Hinter dem letzten Glied kann der Satz weitergehen, nur Untergliederungen gehören noch dazu.
            deeper = "".join(rf"|{pattern}" for _, pattern in LEVELS[level + 1:])[1:] or "(?!)"
            last = first + re.match(rf"[^\n]*(?:\n(?:{deeper})\s[^\n]*)*", content[first:end]).end()
        result.append((label, first, len(content[:last].rstrip())))
    return result


NUMBERS = r"\d+(?:\s*(?:,|und|bis)\s*\d+)*"


def scope(content, selector):
    """Bereiche, die der Selector nennt, und ob er damit vollständig aufgelöst ist (keine Nummer, kein Satzteil)."""
    absatz = re.search(r"Absatz\s+(\d+[a-z]?)\b(?!\s*(?:,|und|bis|oder)\s*\d)", selector)
    satz = re.search(rf"\b(?:Satz|Satzes|Sätze|Sätzen)\s+({NUMBERS})", selector)
    parts, start, end = subsections(content), 0, len(content)
    if absatz and parts:
        start, end = next(((a, b) for key, a, b in parts if key == absatz[1]), (None, None))
        if start is None:
            raise Unresolved(f"Absatz {absatz[1]} gibt es nicht")
    elif satz and parts:
        raise Unresolved("Der Absatz ist nicht angegeben")
    ranges = [(start, end)]
    rest = selector.replace(absatz[0], "") if absatz else selector
    if satz:
        rest = rest.replace(satz[0], "")
        wanted = [int(n) for n in re.findall(r"\d+", satz[1])]
        if "bis" in satz[1]:
            wanted = range(wanted[0], wanted[-1] + 1)
        spans = sentences(content, start, end)
        if max(wanted) > len(spans):
            raise Unresolved(f"Satz {max(wanted)} gibt es nicht")
        ranges = [spans[n - 1] for n in wanted]
    for level, (name, _) in enumerate(LEVELS):
        named = re.search(rf"\b{name}\s+(\d+[a-z]?|[a-z]{{1,2}})\b(?!\s*(?:,|und|bis|oder)\s*(?:\d|[a-z]\b))", rest)
        if not named or len(ranges) > 1 or "Satzteil" in rest:
            continue
        found = items(content, *ranges[0], level)
        keys = [label_order(label) for label, _, _ in found]
        # Beim Umnummerieren gibt es eine Nummer kurz doppelt, die erste ist die neue. Fallen die Nummern, sind es mehrere Aufzählungen.
        hit = next((span for label, *span in found if label.strip(").") == named[1]), None)
        if hit and keys == sorted(keys):
            ranges, rest = [tuple(hit)], rest.replace(named[0], "")
    rest = re.sub(r"§+\s*\d+[a-z]?|\b(?:nach|in|dem|den|der|die|neuen|am|Ende|von)\b|[\s,.]", "", rest, flags=re.I)
    return ranges, not rest


def missing_sentences(amendments, edits):
    """„In den Sätzen 1 und 2 wird jeweils X ...“, aber kein Befehl nennt Satz 2. edits: [(selector, oldvalue)]"""
    # shortcut: vergleicht nur nach dem Wortlaut X, gleiche Befehle in anderen Absätzen können eine Lücke verdecken.
    missing = []
    for command in re.finditer(rf"Sätzen\s+({NUMBERS})\s[^„.]*?\bjeweils\b[^„]*„([^“]+)“", amendments):
        named = [n for selector, old in edits if old.split() == command[2].split()
                 for group in re.findall(rf"\bS[aä]tz\w*\s+({NUMBERS})", selector) for n in re.findall(r"\d+", group)]
        if not set(re.findall(r"\d+", command[1])) <= set(named):
            missing.append(" ".join(command[0].split()))
    return missing


def renumber(content, start, end, old, new):
    """'Die bisherige Nummer 2 wird Nummer 3': Nach einer Einfügung ist die bisherige die letzte mit dieser Nummer."""
    lines = {}
    for m in re.finditer(rf"^{ENUM}(?=\s)", content[start:end], re.M):
        lines.setdefault(m[0], []).append(start + m.start())
    label = re.search(r"\d+|[a-z]", new)[0]
    previous = new.replace(label, str(int(label) - 1) if label.isdigit() else chr(ord(label) - 1))
    first = label in ("1", "a")
    if old not in lines or not first and not any(p < lines[old][-1] for p in lines.get(previous, [])):
        raise Unresolved(f"Die Nummerierung im Text passt nicht zu {old} → {new}")
    position = lines[old][-1]
    content = content[:position] + new + content[position + len(old):]
    # Rückt eine Nummer auf einen aufgehobenen Platz nach, entfällt der Platzhalter.
    return re.sub(rf"^{re.escape(new)} \(weggefallen\)\n(?=(?:.*\n)*?{re.escape(new)}\s)", "", content, flags=re.M)


def numbering_ok(content):
    """Absätze beginnen bei 1 und steigen."""
    keys = [order(key) for key, _, _ in subsections(content)]
    return not keys or keys[0] == (1, "") and all(x < y for x, y in zip(keys, keys[1:]))


def replace(content, spans, new):
    """Ersetzt die Stellen von hinten nach vorn. Beim Streichen verschwindet ein angrenzendes Leerzeichen mit."""
    for start, end in sorted(set(spans), reverse=True):
        if not new:
            if content[start - 1:start] == " ":
                start -= 1
            elif content[end:end + 1] in (" ", "\n"):
                end += 1
        content = content[:start] + new + content[end:]
    return content.strip()


def is_unit(content, start, end):
    """Beginnt und endet die Stelle an einer Satz-, Nummern- oder Zeilengrenze?"""
    begins = start == 0 or content[start - 1] == "\n" or re.search(r"[.;:,)]\s$", content[:start])
    return bool(begins) and (content[end - 1] in ".;:," or content[end:end + 1] in ("", "\n"))


def insert(content, position, new, after_list=False):
    """Fügt new an position ein; Absätze, Nummern und Text nach einer Aufzählung bekommen eine eigene Zeile."""
    before, after = content[:position], content[position:]
    if new[-1] in ".,;:" and after[:1] in tuple(".,;:"):
        before, after = before + after[0], after[1:]
    if new[-1] == "." and before.strip() and not re.search(r"(?:[.:;,]|\n|^\(\d+[a-z]?\))\s*$", before, re.M) and after[:1] not in ("", "\n"):
        raise Unresolved("Einfügestelle liegt mitten im Satz")
    own_line = after_list or re.match(rf"{ENUM}\s", new)
    glue = "" if not before.strip() or new[0] in ".,;:" else "\n" if own_line else " "
    if "\n" in new or own_line:
        after = "\n" + after.lstrip()
    elif after[:1] and after[0] not in " \n.,;:)":
        after = " " + after
    return (before.rstrip() + glue + new + after).strip()


def split_heading(key, title, text):
    """Trennt '§ 1a' und Überschrift vom neuen Wortlaut eines ganzen Paragraphen."""
    title = "" if title.startswith("§") and paragraph_key(title) == title.strip("§ ") else title
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and re.fullmatch(rf"§\s*{key}", lines[0]):
        lines = lines[1:]
    if len(lines) > 1 and (lines[0] == title or not title and lines[0][-1] not in ".,;:" and not re.match(ENUM, lines[0])):
        title, lines = lines[0], lines[1:]
    return title, "\n".join(lines)


def diff(old, new):
    """Wortweiser Vergleich: je Text eine Liste aus (geändert, Textstück), die zusammengesetzt wieder den Text ergibt."""
    a, b = (re.findall(r"\n|\S+[ \t]*|[ \t]+", text) for text in (old, new))
    blocks = SequenceMatcher(None, [w.strip(" \t") for w in a], [w.strip(" \t") for w in b], autojunk=False).get_matching_blocks()
    pieces, x, y = ([], []), 0, 0
    for i, j, size in blocks:
        # Ein, zwei gleiche Wörter mitten in einer Neufassung sind Zufall und würden sie nur zerstückeln.
        inside = (i > x or j > y) and i + size < len(a) and j + size < len(b)
        if 0 < size <= 2 and inside and "\n" not in a[i:i + size]:
            continue
        for side, words, start, position in ((pieces[0], a, x, i), (pieces[1], b, y, j)):
            side += [(True, "".join(words[start:position])), (False, "".join(words[position:position + size]))]
        x, y = i + size, j + size
    return tuple([piece for piece in side if piece[1]] for side in pieces)
