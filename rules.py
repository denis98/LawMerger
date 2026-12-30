"""Liest ein Änderungsgesetz nach festen Regeln, ohne Sprachmodell. Was keiner üblichen Formulierung folgt, wird gemeldet, nicht geraten."""
import re

from draft import EDITS, no_model
from graph import Instruction, parse_original_law, process
from lawtext import ENUM, without_page_headers
from tree import QUOTE, commands

LEVELS = ("§", "Absatz", "Satz", "Nummer", "Buchstabe", "Doppelbuchstabe")
LABEL = r"(?:\d+[a-z]?|[a-z]{1,2})\b"
LABELS = rf"{LABEL}(?:\s*(?:,|und|bis|oder)\s*{LABEL})*"
UNIT = r"(?:§§?|Absatz(?:es)?|Absätzen?|Satz(?:es)?|Sätzen?|Nummern?|Buchstaben?|Doppelbuchstaben?)"
PLACE = rf"(?:(?:neuen?|neuer|neues|bisherigen?|bisheriger)\s+)?{UNIT}\s*{LABELS}"
# 'Absatz 1 Satz 2', 'Absatz 1 und Absatz 3', leer für den Wortlaut des ganzen Zusammenhangs
PLACES = rf"{PLACE}(?:(?:\s*,\s*|\s+und\s+|\s+sowie\s+|\s+)(?:de[mnr]\s+)?{PLACE})*"
OPEN = r"(?:(?:der|die|das|den|dem)\s+)?"
MARKS = {"Punkt": ".", "Komma": ",", "Semikolon": ";", "Doppelpunkt": ":"}
MARK = rf"(?:{'|'.join(MARKS)})"
# Zitate sind beim Lesen durch «Nummer» ersetzt.
WORDS = rf"(?:«\d+»|{MARK})"
FILL = r"(?:(?!nach\b|vor\b|durch\b|und\b|in\b)[a-zäöüA-ZÄÖÜ]+\s+){0,4}?"
VERB = r"(?:wird|werden)"


class Unknown(Exception):
    """Die Formulierung gehört nicht zu den Regeln."""


def level(unit):
    unit = unit.replace("Absätze", "Absatz").replace("Sätze", "Satz")
    return "§" if unit[0] == "§" else next(name for name in reversed(LEVELS) if unit.startswith(name))


def spread(labels):
    """'2, 3 und 5 bis 7' -> ['2', '3', '5', '6', '7']"""
    result = []
    for part in re.split(r"\s*(?:,|und|oder)\s*", labels):
        first, *last = re.split(r"\s*bis\s*", part)
        if not last:
            result.append(first)
        elif first.isdigit() and last[0].isdigit():
            result += map(str, range(int(first), int(last[0]) + 1))
        elif len(first) == len(last[0]) == 1:
            result += map(chr, range(ord(first), ord(last[0]) + 1))
        else:
            raise Unknown
    return result


def places(phrase, context):
    """Alle genannten Stellen als {Ebene: Nummer}; was fehlt, ergänzt der Zusammenhang."""
    result, current, connected = [], dict(context), False
    for m in re.finditer(rf"(?P<join>,|\bund\b|\bsowie\b)?\s*(?:de[mnr]\s+)?(?:\w+\s+)??(?P<unit>{UNIT})\s*(?P<labels>{LABELS})", phrase):
        name, labels = level(m["unit"]), spread(m["labels"])
        if m["join"] and connected:
            result += expand(current)
        # Eine höhere Ebene ersetzt alles darunter.
        current = {k: v for k, v in current.items() if LEVELS.index(k) < LEVELS.index(name)} | {name: labels}
        connected = True
    return result + expand(current)


def expand(place):
    """Mehrere Sätze bleiben zusammen, von allem anderen gibt es je eine Stelle."""
    result = [{}]
    for name, labels in place.items():
        labels = labels if isinstance(labels, list) else [labels]
        choices = [labels[0] if len(labels) == 1 else labels] if name == "Satz" else labels
        result = [r | {name: label} for r in result for label in choices]
    return result


def selector(place):
    text = lambda name, v: f"Sätze {', '.join(v[:-1])} und {v[-1]}" if isinstance(v, list) else f"{name} {v}"
    return " ".join(text(name, place[name]) for name in LEVELS[1:] if name in place)


def label(unit, key):
    return {"Absatz": f"({key})", "Nummer": f"{key}.", "Buchstabe": f"{key})", "Doppelbuchstabe": f"{key})"}[unit]


class Reader:
    def __init__(self):
        self.instructions, self.unknown = [], []

    def emit(self, operation, place, where=None, **values):
        if "§" not in place:
            raise Unknown
        self.instructions.append(Instruction(
            law="", paragraph=f"§ {place['§']}", operation=operation, selector=selector(place) if where is None else where, **values))

    def walk(self, entries, context):
        while entries:
            (depth, _, text), *entries = entries
            size = next((n for n, entry in enumerate(entries) if entry[0] <= depth), len(entries))
            self.walk(entries[:size], self.attempt(text, context))
            entries = entries[size:]

    def attempt(self, text, context):
        """Liest einen Befehl ganz oder gar nicht; liefert den Zusammenhang für seine Untergliederung."""
        before = len(self.instructions)
        self.quotes = []

        def hide(m):
            self.quotes.append(m[0][1:-1])
            return f"«{len(self.quotes) - 1}»"

        hidden = " ".join(re.sub(QUOTE, hide, text).split())
        # „§ 2 Absatz 1 des X-Gesetzes vom ... (BGBl. ...) wird“: Name und Fundstelle stören nur.
        hidden = re.sub(rf"({UNIT}\s*{LABEL}) (?:des|der) [A-ZÄÖÜ\[][^«:]*?(?= {VERB}\b)", r"\1", hidden)
        try:
            return self.command(hidden, context)
        except Unknown:
            del self.instructions[before:]
            self.unknown.append(" ".join(text.split()))
            return context

    def command(self, text, context):
        text = text.strip()
        if not re.search(r"\w", text):
            return context
        frame = re.match(rf"(.*?)\s*{VERB} wie folgt geändert:?\s*", text)
        if frame and "«" not in frame[1]:
            head = re.sub(r"\s+und$", "", frame[1])
            if re.fullmatch(rf"(?:In\s+)?{OPEN}{PLACES}", head):
                found = places(head, context)
                if len(found) > 1:
                    raise Unknown
                context = found[0]
            elif re.match(r"Der Wortlaut\b", head) or re.search(rf"\b{VERB}\b", head):
                context = self.command(head, context)
            elif re.search(rf"{UNIT}\s*\d", re.sub(r"\(.*?\)|Artikel\s+\d+\w*(?:\s+Absatz\s+\d+)?", "", head)):
                raise Unknown
            return self.command(text[frame.end():], context)

        for rule in (self.wording, self.renumber, self.block, self.repeal, self.inline):
            result = rule(text, context)
            if result is not None:
                return result
        raise Unknown

    def wording(self, text, context):
        m = re.match(r"Der (?:bisherige )?Wortlaut wird Absatz (\d+[a-z]?)(?:\s+und\s+|[.;,]?$)", text)
        if m:
            self.emit("insert", context, "am Anfang", newvalue=f"({m[1]})")
            context = context | {"Absatz": m[1]}
            return self.command(text[m.end():], context)

    def renumber(self, text, context):
        """'Die bisherigen Absätze 2 und 3 werden die Absätze 3 und 4'"""
        old, new = rf"(?P<unit>{UNIT})\s*(?P<old>{LABELS})", rf"{OPEN}(?P<to>{UNIT})\s*(?P<new>{LABELS})"
        end = r"(?:\s+und\s+|\s*[.;]\s*|$)"
        m = re.match(rf"(?:In {OPEN}(?P<place>{PLACES}) {VERB} {OPEN}bisherigen? {old} {new}"
                     rf"){end}", text) or re.match(rf"(?i:{OPEN})(?:bisherigen? )?(?:(?P<place>{PLACE}) )?{old} {VERB} {new}{end}", text)
        if not m:
            return None
        unit, before, after = level(m["unit"]), spread(m["old"]), spread(m["new"])
        if unit != level(m["to"]) or len(before) != len(after) or unit == "§":
            raise Unknown
        place, = places(m["place"] or "", context)
        place = {k: v for k, v in place.items() if LEVELS.index(k) < LEVELS.index(unit)}
        if unit != "Satz":
            for a, b in zip(before, after):
                self.emit("change", place | {unit: a}, oldvalue=label(unit, a), newvalue=label(unit, b))
        inner = place | {unit: after[0]} if len(after) == 1 else context
        self.command(text[m.end():], inner)
        return inner

    def block(self, text, context):
        """Befehle, denen der neue Wortlaut nach einem Doppelpunkt folgt"""
        m = re.fullmatch(r"([^«]*):\s*«(\d+)»[.;,]?", text)
        if not m:
            return None
        head, new = m[1].strip(), self.quotes[int(m[2])].strip()
        gefasst = r"(?:wie folgt (?:neu )?gefasst|durch (?:den|die|das) folgenden? [\w§ ]+ ersetzt)"
        if m := re.fullmatch(rf"(?:Die Überschrift(?: (?:des|von) (?P<place>{PLACES}))?|In (?P<other>{PLACES}) wird die Überschrift)(?: wird)? wie folgt gefasst", head):
            for place in places(m["place"] or m["other"] or "", context):
                self.emit("change", place, "", title=new)
        elif m := re.fullmatch(rf"(?i:{OPEN})(?P<place>{PLACES}) {VERB} {gefasst}", head) or \
                re.fullmatch(rf"In {OPEN}(?P<outer>{PLACES}) {VERB} {OPEN}(?P<place>{PLACES}) {gefasst}", head):
            outer = m.groupdict().get("outer")
            found = places(m["place"], places(outer, context)[0] if outer else context)
            for place, text in zip(found, self.divide(new, found)):
                self.emit("change", place, newvalue=text)
        elif m := re.fullmatch(rf"(Nach|Vor) {OPEN}(?P<place>{PLACES}) {VERB} (?P<what>.+) eingefügt", head) or \
                re.fullmatch(rf"In {OPEN}(?P<outer>{PLACES}) {VERB} (nach|vor) {OPEN}(?P<place>{PLACES}) (?P<what>.+) eingefügt", head):
            outer = m.groupdict().get("outer")
            context = places(outer, context)[0] if outer else context
            side = (m[1] if not outer else m[2]).lower()
            place = places(m["place"], context)[-1]
            if list(place) == ["§"] and "§" in m["what"]:
                self.sections(new)
            else:
                self.emit("insert", place, f"{side} {selector(place)}", newvalue=new)
        elif m := re.fullmatch(rf"(?:(?:Dem|Der|Den|In) {OPEN}(?P<place>{PLACES}) {VERB} (?P<what>.+)|(?P<alone>(?:Folgende|Die folgenden).+) {VERB}|Es {VERB} (?P<es>.+)) angefügt", head):
            what = m["what"] or m["alone"] or m["es"]
            if "§" in what:
                self.sections(new)
            else:
                place, = places(m["place"] or "", context)
                number = re.match(r"\((\d+[a-z]?)\)\s", new)
                if ("Abs" in what) != bool(number):
                    raise Unknown
                self.emit("insert", place, f"Absatz {number[1]}" if number else f"am Ende von {selector(place)}".removesuffix(" von "), newvalue=new)
        else:
            raise Unknown
        return context

    def divide(self, new, found):
        """Teilt den Wortlaut mehrerer neu gefasster Einheiten an ihren Bezeichnungen."""
        if len(found) == 1:
            return [new]
        name = max(found[0], key=LEVELS.index)
        heads = [re.escape(label(name, p[name])) if name != "§" else rf"§\s*{p[name]}\s*$" for p in found]
        starts = [re.search(rf"^{head}", new, re.M) for head in heads]
        if not all(starts):
            raise Unknown
        cuts = [m.start() for m in starts] + [len(new)]
        return [new[a:b].strip() for a, b in zip(cuts, cuts[1:])]

    def sections(self, new):
        parts = [part.strip() for part in re.split(r"^(?=§\s*\d+[a-z]?\s*$)", new, flags=re.M) if part.strip()]
        for part in parts:
            key = re.match(r"§\s*(\d+[a-z]?)", part)
            if not key:
                raise Unknown
            self.emit("insert", {"§": key[1]}, "", newvalue=part)

    def repeal(self, text, context):
        """'Satz 3 wird aufgehoben', 'In Absatz 2 werden die Sätze 2 und 3 gestrichen'"""
        m = re.fullmatch(rf"(?i:{OPEN})(?P<place>{PLACES}) {VERB} (?:aufgehoben|gestrichen)\.?;?", text) or \
            re.fullmatch(rf"In {OPEN}(?P<outer>{PLACES}) {VERB} {OPEN}(?P<place>{PLACES}) (?:aufgehoben|gestrichen)\.?;?", text)
        if not m:
            return None
        outer = m.groupdict().get("outer")
        for place in places(m["place"], places(outer, context)[0] if outer else context):
            self.emit("drop", place)
        return context

    def inline(self, text, context):
        """'In Satz 1 wird das Wort X durch das Wort Y ersetzt und werden nach dem Wort Z die Wörter A eingefügt'"""
        used = set()
        # Mitten im Satz kann die Stelle wechseln: „und in Satz 2 ...“
        parts = re.split(rf"(?:^|(?:,|\s+und)\s+)(?=[Ii]n\s+{OPEN}(?:neuen\s+)?(?:{UNIT}\s*\d|Satzteil|Wortlaut))", text)
        found = [context]
        for n, part in enumerate(parts):
            if not part.strip():
                continue
            following = " ".join(parts[n:])
            # „und in Satz 2“ bleibt im zuletzt genannten Absatz.
            tail, context_here = "", found[-1]
            if m := re.match(rf"[Ii]n {OPEN}Satzteil (?:vor|nach) (?:Nummer|Buchstabe) \w+\s*", part):
                tail = " " + re.search(r"Satzteil \w+ \w+ \w+", m[0])[0]
            elif m := re.match(rf"[Ii]n {OPEN}(?:Wortlaut|(?P<place>{PLACES}))\s*", part):
                found = places(m["place"] or "", context_here)
                if inner := re.match(rf"(?:in dem |im )?(Satzteil (?:vor|nach) (?:Nummer|Buchstabe) \w+)\s*", part[m.end():]):
                    tail = " " + inner[1]
            elif re.match(r"[Ii]n\b", part):
                raise Unknown
            each = bool(re.search(r"\bjeweils\b", part)) or any(isinstance(p.get("Satz"), list) for p in found)
            body = part.replace("jeweils ", "")
            operand = lambda text: self.quotes[int(text[1:-1])] if text[0] == "«" else MARKS[text]
            for m in re.finditer(
                rf"(?P<side>[Nn]ach|[Vv]or) {FILL}(?P<anchor>{WORDS})(?P<atend> am Ende)? {FILL}(?P<new>{WORDS})"
                rf"|(?P<old>{WORDS})(?P<end> am Ende)?(?: {VERB})?(?: am Ende)? durch {FILL}(?P<by>{WORDS})"
                rf"|am Ende {FILL}(?P<last>«\d+») (?:angefügt|eingefügt)"
                rf"|(?P<gone>{WORDS})(?P<goneend> am Ende)?", body
            ):
                used |= set(re.findall(r"«\d+»", m[0]))
                verb = re.search(r"\b(ersetzt|eingefügt|angefügt|gestrichen)\b", m[0] + body[m.end():] + following)
                verb = verb and verb[1]
                for place in found:
                    where = selector(place) + tail
                    if m["side"] and verb == "eingefügt":
                        anchor, new = operand(m["anchor"]), operand(m["new"])
                        if m["side"].lower() == "nach":
                            self.emit("insert", place, where, oldvalue=anchor, newvalue=new, each=each)
                        else:
                            self.emit("change", place, where, oldvalue=anchor, newvalue=f"{new} {anchor}", each=each)
                    elif m["old"] and verb == "ersetzt":
                        end = " am Ende" if m["old"] in MARKS else ""
                        self.emit("change", place, (where + end).strip(), oldvalue=operand(m["old"]), newvalue=operand(m["by"]), each=each)
                    elif m["last"]:
                        self.emit("insert", place, f"am Ende von {where}".removesuffix(" von "), newvalue=operand(m["last"]))
                    elif m["gone"] and verb == "gestrichen":
                        end = " am Ende" if m["gone"] in MARKS else ""
                        self.emit("drop", place, (where + end).strip(), oldvalue=operand(m["gone"]), each=each)
                    else:
                        raise Unknown
        if not used or len(used) < len(set(re.findall(r"«\d+»", text))):
            if not (re.search(MARK, text) and "«" not in text):
                raise Unknown
        return context


def read(amendments):
    """(Befehle, nicht verstandene Textstellen)"""
    reader = Reader()
    for part in re.split(r"^(?=[ \t]*Artikel[ \t]+(?:\d+[a-z]?|\[Nummer\])[ \t]*$)", amendments, flags=re.M):
        lines = part.strip().splitlines()
        if lines and re.match(r"Artikel\s", lines[0]):
            part = "\n".join(lines[2:])
        reader.walk(commands(part), {})
    return reader.instructions, reader.unknown


def merge(state):
    """Wie graph.app.invoke, nur ohne Sprachmodell"""
    amendments = without_page_headers(state["amendments"])
    instructions, unknown = read(amendments)
    state = parse_original_law(state) | {"amendments": amendments, "instructions": instructions,
                                         "problems": [f"Nicht eingearbeitet, keine Regel passt: {text[:200]}" for text in unknown]}
    while state["instructions"]:
        state |= process(state, lambda content, inst: EDITS[inst.operation](content, inst, no_model))
    # „Vor dem Wort X wird Y eingefügt“ wird zu „X durch Y X ersetzt“, das steht so nicht im Änderungsgesetz.
    return state | {"problems": [p for p in state["problems"] if "nicht wörtlich im Änderungsgesetz" not in p]}
