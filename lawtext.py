"""Textoperationen auf Gesetzen, ohne Sprachmodell. Alles außerhalb der gefundenen Stellen bleibt zeichengleich."""
import re
from difflib import SequenceMatcher

ENUM = r"(?:\d+[a-z]?\.|[a-z]{1,2}\)|\(\d+[a-z]?\))"
# Im neuen Wortlaut stehen selbst Zitate: „... auf dem Sicherheitsniveau „hoch“ anerkannt ...“
QUOTE = r"„(?:[^„“]|„[^„“]*“)*“"
# Grundgesetz und Einführungsgesetze zählen Artikel statt Paragraphen, gesetze-im-internet.de schreibt „Art 1“.
ARTICLE = r"\bArt(?:ikel|\.)?"
SIGN = rf"(?:§|{ARTICLE})"
ANNEX = r"(?:Anlage|Anhang)(?:\s+(?:\d+[a-z]?|[IVX]+|[A-Z])\b)?|Schlussformel"
# Überschrift eines Paragraphen auf eigener Zeile, auch mit Titel dahinter, aber kein Verweis („§ 2 Absatz 1 ...“)
TITLE = r"(?!Abs|Satz|Nr\.|Nummer|Buchst)[A-ZÄÖÜ][^\n]*[^\s.,;:]"


class Unresolved(Exception):
    """Die Änderung lässt sich nicht eindeutig einarbeiten."""


def paragraph_key(text):
    """'§ 2 Absatz 1' -> '2', 'Art 5' -> '5', 'Anlage 1 (zu § 2)' -> 'Anlage 1'. Modelle liefern mal Absätze mit, mal geschützte Leerzeichen (U+202F)."""
    annex = re.match(rf"\s*({ANNEX})", text)
    if annex:
        return " ".join(annex[1].split())
    match = re.search(rf"(?:§+|{ARTICLE}n?)\s*(\d+[a-z]?)\b", text)
    return match[1] if match else text.strip()


def order(key):
    """'1' < '1a' < '2' < '10', Anlagen stehen dahinter und behalten beim Sortieren ihre Reihenfolge."""
    match = re.fullmatch(r"(\d+)([a-z]?)", key)
    return (int(match[1]), match[2]) if match else (10 ** 6, "")


UNITS = "Abschnitt|Unterabschnitt|Kapitel|Teil|Buch|Titel|Untertitel"
ORDINALS = "Erst|Zweit|Dritt|Viert|Fünft|Sechst|Siebt|Siebent|Acht|Neunt|Zehnt|Elft|Zwölft"
DIVISION = rf"(?:(?:{UNITS})\s+(?:\d+[a-z]?|[IVX]+)|(?:{ORDINALS})e[rs]?\s+(?:{UNITS}))\b"
ROMAN = r"[IVX]+[a-z]?\.$"  # „II.“ über einem Abschnitt des Grundgesetzes


def has_articles(sections):
    """Zählt das Gesetz Artikel statt Paragraphen?"""
    return bool(sections) and not sections[0].identifier.startswith("§")


def split_law(text):
    """Zerlegt ein Gesetz in (Paragraph, Überschrift, Inhalt, Gliederung davor wie 'Abschnitt 2')."""
    text = re.sub(r"^[ \t]*Nichtamtliches Inhaltsverzeichnis[ \t]*$", "", text, flags=re.M)
    # Eine Zeile, die mit einem Verweis beginnt ("§ 2 Absatz 1 ..."), ist keine Überschrift.
    found, articles = (list(re.finditer(rf"^[ \t]*({sign}\s*\d+[a-z]?)(?:[ \t]+(?!Abs|Satz|Nr\.|Nummer|Buchst|und |bis {more})(.*))?$", text, re.M))
                       for sign, more in (("§", ""), (ARTICLE, "|de[rs] ")))
    # Ein einzelner Artikel vor dem ersten Paragraphen ist der eines Mantelgesetzes.
    division = DIVISION
    if articles and (not found or len([a for a in articles if a.start() < found[0].start()]) > 1):
        found, division = articles, rf"(?:{DIVISION}|{ROMAN})"
    # Eine Inhaltsübersicht nennt alle Paragraphen schon einmal, aber ohne Sätze.
    again = next((n for n, h in enumerate(found) if n and paragraph_key(h[1]) == paragraph_key(found[0][1])), 0)
    if again and not re.search(r"\.[ \t]*$", text[found[0].start():found[again].start()], re.M):
        found = found[again:]
    heads = []
    for head in found:
        if not heads or order(paragraph_key(head[1])) > order(paragraph_key(heads[-1][1])):
            heads.append(head)
    # Anlagen und Schlussformel stehen für sich, sonst verschwänden sie mit dem letzten Paragraphen.
    tail = []
    for annex in re.finditer(rf"^[ \t]*({ANNEX})[ \t]*(\(?zu .*)?$", text[heads[-1].end():] if heads else "", re.M):
        if tail or re.search(r"[.:;)“][ \t]*\n\s*$", text[:heads[-1].end() + annex.start()]):
            tail.append(annex)
    ends = [h.start() for h in heads[1:]] + [heads[-1].end() + a.start() for a in tail] + [len(text)] if heads else []
    # Vor dem ersten Paragraphen: nur die Gliederung, nicht Name, Datum und Inhaltsübersicht.
    front = [l.strip() for l in text[:heads[0].start()].splitlines() if l.strip()] if heads else []
    front = front[max((n + 1 for n, l in enumerate(front) if l.startswith("§")), default=0):]
    first = next((n for n, l in enumerate(front) if re.match(division, l)), len(front))
    sections, above = [], "\n".join(front[first:])
    for h, end in zip(heads, ends):
        lines = [l.strip() for l in text[h.end():end].splitlines() if l.strip()]
        # Gliederungsüberschriften stehen am Ende des vorigen Paragraphen, gehören aber zum nächsten.
        cut = len(lines) if end == len(text) else \
            next((n for n, l in enumerate(lines) if re.match(division, l) and not any(x[-1] in ".,;:" and not re.match(ROMAN, x) for x in lines[n:])), len(lines))
        title, content = (h[2] or "").strip(), "\n".join(lines[:cut])
        if not title:
            title, content = split_heading(paragraph_key(h[1]), title, content)
        sections.append((h[1], title, content, above))
        above = "\n".join(lines[cut:])
    for annex, start in zip(tail, ends[len(heads) - 1:]):
        end = next((e for e in ends if e > start), len(text))
        lines = [l.strip() for l in text[start:end].splitlines()[1:] if l.strip()]
        title = (annex[2] or "").strip() or (lines.pop(0) if lines and lines[0].startswith("(zu ") else "")
        sections.append((" ".join(annex[1].split()), title, "\n".join(lines), above))
        above = ""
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


def article_parts(amendments):
    """Das Änderungsgesetz an seinen Artikelüberschriften geteilt. Artikel im neuen Wortlaut („Artikel 91e“ im Grundgesetz) zählen nicht."""
    quotes = [m.span() for m in re.finditer(QUOTE, amendments)]
    cuts = [m.start() for m in re.finditer(r"^[ \t]*Artikel[ \t]+(?:\d+[a-z]?|\[Nummer\])[ \t]*$", amendments, re.M)
            if not any(start < m.start() < end for start, end in quotes)]
    return [part for a, b in zip([0, *cuts], [*cuts, len(amendments)]) if (part := amendments[a:b]).strip()]


def split_articles(amendments):
    """Artikel eines Mantelgesetzes als [(Überschrift, Text)]. Artikel ohne Änderungsbefehl (Inhaltsübersicht) fehlen."""
    return [(" · ".join(part.strip().splitlines()[:2]), part) for part in article_parts(amendments)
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
    # „... des Gesetzes zur Errichtung einer Stiftung „Erinnerung“ vom 2. August 2000“ ist ein Name.
    names = re.findall(rf"({QUOTE})\s+vom\s+\d", amendments)
    quotes = [re.sub(r"^§\s*\d+[a-z]?\s+", "", q[1:-1]) for q in re.findall(QUOTE, amendments) if q != "„“" and q not in names]
    return [q for q in quotes if not any(squeeze(q)[-60:] in text for text in used)]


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
    start += len(re.match(rf"(?:\(\d+[a-z]?\)\s*|{ENUM}\s+)?", text[start:])[0])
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
            # Geht ein früheres Glied nach seinen Untergliederungen weiter („a) … b) … Vorschriften, die“), dann auch das letzte.
            resumes = rf"\n(?:{deeper})\s[^\n]*\n(?!{ENUM}\s)\S"
            if content[last:end].strip() and re.search(rf"\n(?:{deeper})\s", content[first:last]) and any(re.search(resumes, content[a:b]) for _, a, b in result):
                last = sentences(content, last + 1, end)[0][1]
        result.append((label, first, len(content[:last].rstrip())))
    return result


NUMBERS = r"\d+(?:\s*(?:,|und|bis)\s*\d+)*"


# Eine Nummer oder ein Buchstabe, „am“ und „in“ sind keine
KEY = r"\b(?:\d+[a-z]?|[a-z]|" + "|".join(c * 2 for c in "abcdefghijklmnopqrstuvwxyz") + r")\b"


def named_units(name, text, keys):
    """'Absätze 2 bis 4', 'Nummer 1 und Nummer 3' -> (Fundstelle, [Nummern]). 'bis' umfasst alles, was es dazwischen in keys gibt."""
    unit = {"Absatz": "(?:Absatz|Absätze|Absätzen)"}.get(name, f"{name}n?")
    m = re.search(rf"\b{unit}\s+({KEY}(?:\s*(?:,|und|bis)\s*(?:de[nmr]\s+)?(?:{unit}\s+)?{KEY})*)", text)
    if not m:
        return None
    wanted = []
    for word, label in re.findall(rf"(bis\s+)?(?:de[nmr]\s+)?(?:{unit}\s+)?({KEY})", m[1]):
        if word and wanted:
            wanted += [k for k in keys if label_order(wanted[-1]) < label_order(k) < label_order(label)]
        wanted.append(label)
    return m[0], wanted


# „im Satzteil vor Nummer 1“, seit 2025 „in der Angabe vor Nummer 1“
PART = r"(?:Satzteil|Textteil|Angabe|Teil)s?\s+(?:vor|nach)\s+(?:Nummer|Buchstabe|Doppelbuchstabe)\s+\w+"


def scope(content, selector):
    """Bereiche, die der Selector nennt, und ob er damit vollständig aufgelöst ist (keine Nummer, kein Satzteil)."""
    part = re.search(PART, selector)
    rest = selector.replace(part[0], "") if part else selector
    satz = re.search(rf"\b(?:Satz|Satzes|Sätze|Sätzen)\s+({NUMBERS})", rest)
    # „Satz 1 Nummer 5“ ist die Nummer im Satz, „Nummer 5 Satz 1“ der Satz in der Nummer.
    inner = satz and re.search(r"(?:Nummer|[Bb]uchstabe)\s+\w+\s*,?\s*$", rest[:satz.start()])
    parts = subsections(content)
    ranges = [(0, len(content))]
    absatz = named_units("Absatz", rest, [key for key, _, _ in parts])
    if absatz:
        rest = rest.replace(absatz[0], "")
        if parts:
            ranges = [next(((a, b) for key, a, b in parts if key == wanted), None) for wanted in absatz[1]]
            if None in ranges:
                raise Unresolved(f"Absatz {absatz[1][ranges.index(None)]} gibt es nicht")
        if re.search(r"\bAbsatz\s+\d", rest):
            raise Unresolved("Der Befehl nennt mehrere Stellen auf einmal")
    elif satz and parts:
        raise Unresolved("Der Absatz ist nicht angegeben")

    def pick(ranges):
        wanted = [int(n) for n in re.findall(r"\d+", satz[1])]
        if "bis" in satz[1]:
            wanted = range(wanted[0], wanted[-1] + 1)
        spans = [sentences(content, *span) for span in ranges]
        if max(wanted) > min(map(len, spans)):
            raise Unresolved(f"Satz {max(wanted)} gibt es nicht")
        return [found[n - 1] for found in spans for n in wanted]

    if satz:
        rest = rest.replace(satz[0], "")
        if not inner:
            ranges = pick(ranges)
    for level, (name, _) in enumerate(LEVELS):
        if len(ranges) > 1 or "Satzteil" in rest:
            break
        found = items(content, *ranges[0], level)
        keys = [label_order(label) for label, _, _ in found]
        named = named_units(name, rest, [label.strip(").") for label, _, _ in found])
        if not named:
            continue
        # Beim Umnummerieren gibt es eine Nummer kurz doppelt, die erste ist die neue. Fallen die Nummern, sind es mehrere Aufzählungen.
        hits = [next(((a, b) for label, a, b in found if label.strip(").") == wanted), None) for wanted in named[1]]
        if None not in hits and keys == sorted(keys):
            ranges, rest = hits, rest.replace(named[0], "")
    if inner and re.search(r"(?:Nummer|[Bb]uchstabe)", rest):
        rest += satz[0]
    elif inner:
        ranges = pick(ranges)
    if part and len(ranges) == 1:
        start, end = ranges[0]
        _, side, name, wanted = part[0].split()
        found = items(content, start, end, [name for name, _ in LEVELS].index(name))
        hit = next(((a, b) for label, a, b in found if label.strip(").") == wanted), None)
        if hit:
            start, end = (start, hit[0]) if side == "vor" else (hit[1], end)
            start += len(content[start:end]) - len(content[start:end].lstrip())
            end = start + len(content[start:end].rstrip())
        if not hit or start >= end:
            rest += part[0]
        else:
            ranges = [(start, end)]
    elif part:
        rest += part[0]
    rest = re.sub(rf"(?:§+|{ARTICLE})\s*\d+[a-z]?|\b(?:nach|in|im|dem|den|der|die|neuen|am|Ende|von)\b|[\s,.]", "", rest, flags=re.I)
    return ranges, not rest


def siblings(content, start):
    """Glieder derselben Aufzählung ab dem Glied, das bei start beginnt"""
    level = next(n for n, (_, pattern) in enumerate(LEVELS) if re.match(rf"{pattern}\s", content[start:]))
    above = "|".join([r"\(\d+[a-z]?\)", *(pattern for _, pattern in LEVELS[:level])])
    stop = re.search(rf"\n(?:{above})\s", content[start:])
    return items(content, start, start + stop.start() if stop else len(content), level)


def slot(units, new, after=None):
    """Ende der Einheit, hinter die new gehört, None für ganz vorn. Folgen die bisherigen Nummern noch einmal, zählt nur der Anfang."""
    first = next((n for n, (label, _, _) in enumerate(units) if label == after), 0)
    position, last = None, (0, "")
    for label, _, end in units[first:]:
        if not last < label_order(label) < label_order(new) and (position is not None or label != after):
            break
        position, last = end, label_order(label)
    return position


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
    number, letter = re.fullmatch(r"\(?(\d*)([a-z]*)[.)]", new).groups()
    # Vor 17g steht 17f, vor 17a steht 17, vor bb) steht aa).
    shifted = "" if number and letter == "a" else "".join(chr(ord(c) - 1) for c in letter)
    previous = new.replace(number + letter, number + shifted if letter else str(int(number) - 1))
    first = number + letter in ("1", "a", "aa")
    if old not in lines or not first and not any(p < lines[old][-1] for p in lines.get(previous, [])):
        raise Unresolved(f"Die Nummerierung im Text passt nicht zu {old} → {new}")
    position = lines[old][-1]
    content = content[:position] + new + content[position + len(old):]
    return without_placeholder(content, new, start, end + len(new) - len(old))


def without_placeholder(content, label, start=0, end=None):
    """Rückt eine Nummer auf einen aufgehobenen Platz nach, entfällt dort „(weggefallen)“."""
    part = content[start:end]
    if len(re.findall(rf"^{re.escape(label)}\s", part, re.M)) > 1:
        part = re.sub(rf"^{re.escape(label)} \(weggefallen\)\n|\n{re.escape(label)} \(weggefallen\)$", "", part, count=1, flags=re.M)
    return content[:start] + part + (content[end:] if end is not None else "")


def numbering_ok(content):
    """Absätze beginnen bei 1 und steigen, Aufzählungen steigen oder fangen neu an."""
    keys = [order(key) for key, _, _ in subsections(content)]
    last = {}
    for line in content.splitlines():
        if re.match(r"\(\d+[a-z]?\)\s", line):
            last = {}
        level = next((n for n, (_, pattern) in enumerate(LEVELS) if re.match(rf"{pattern}\s", line)), None)
        if level is None:
            continue
        label = line.split()[0].strip(").")
        if label not in ("1", "a", "aa") and level in last and label_order(label) <= label_order(last[level]):
            return False
        last = {n: key for n, key in last.items() if n < level} | {level: label}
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
    title = "" if re.fullmatch(rf"{SIGN}\s*{key}", title.strip()) else title
    title = " ".join(re.sub(rf"^{SIGN}\s*{key}\s+", "", title).split())
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    head = lines and re.fullmatch(rf"{SIGN}\s*{key}(?:\s+({TITLE}))?", lines[0])
    if head and (len(lines) > 1 or not head[1]):
        lines = lines[1:]
        if head[1]:
            return head[1], "\n".join(lines)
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


# Gliederung des Änderungsgesetzes

DEPTHS = (*LEVELS, ("Dreifachbuchstabe", "(?:" + "|".join(c * 3 for c in "abcdefghijklmnopqrstuvwxyz") + r")\)"))


def entries(text):
    """Glieder als [(Tiefe, Bezeichnung, Anfang, Anfang des eigenen Texts)], Tiefe -1 ist der Einleitungssatz. Zitate bleiben ganz."""
    quotes, result, position = [m.span() for m in re.finditer(QUOTE, text)], [(-1, "", 0, 0)], 0
    for line in text.splitlines(keepends=True):
        inside = any(start < position < end for start, end in quotes)
        # "22. Dezember" am Zeilenanfang ist ein Datum.
        found = None if inside else next(((depth, m) for depth, (_, pattern) in enumerate(DEPTHS)
                                          if (m := re.match(rf"\s*({pattern})\s+(?!(?:{MONTHS})\b)", line))), None)
        if found:
            depth, m = found
            result.append((depth, f"{DEPTHS[depth][0]} {m[1].strip(').')}", position, position + m.end()))
        position += len(line)
    return result


def commands(text):
    """Glieder mit Text: [(Tiefe, Bezeichnung, Text)]"""
    found = entries(text)
    ends = [start for _, _, start, _ in found[1:]] + [len(text)]
    return [(depth, name, text[body:end]) for (depth, name, _, body), end in zip(found, ends)]
