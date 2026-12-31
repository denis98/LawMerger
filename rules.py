"""Liest ein Änderungsgesetz nach festen Regeln, ohne Sprachmodell. Was keiner üblichen Formulierung folgt, wird gemeldet, nicht geraten."""
import re
from difflib import SequenceMatcher

from draft import flat
from graph import Instruction, Step, parse_original_law, replay
from lawtext import ARTICLE, PART, QUOTE, SIGN, TITLE, article_parts, commands, has_articles, order, paragraph_key, without_page_headers

# „Nummer 5 Satz 1“ ist ein Satz in der Nummer, „Satz 1 Nummer 5“ eine Nummer im Satz.
LEVELS = ("§", "Absatz", "Satz", "Nummer", "Buchstabe", "Doppelbuchstabe", "Innensatz")
ITEMS = {"Nummer", "Buchstabe", "Doppelbuchstabe"}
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
# „ein Komma und das Wort „und““ ist ein Text; „ein Komma und das Wort „a“ durch ...“ sind zwei Befehle.
PAIR = rf"{MARK}(?: am Ende)? und {FILL}«\d+»"
NEW = rf"(?:{PAIR}(?!(?: am Ende)?(?: {VERB})? durch\b)|{WORDS})"
OLD = rf"(?:{PAIR}|{WORDS})"


class Unknown(Exception):
    """Die Formulierung gehört nicht zu den Regeln."""


def level(unit):
    unit = unit.replace("Absätze", "Absatz").replace("Sätze", "Satz")
    return "§" if unit[0] == "§" else next(name for name in reversed(LEVELS) if unit.startswith(name))


def spread(labels, counted=False):
    """'2, 3 und 5 bis 7' -> ['2', '3', '5', '6', '7']. counted: Die Anzahl wird danach geprüft, dann geht auch '1a bis 4'."""
    result = []
    for part in re.split(r"\s*(?:,|und|oder)\s*", labels):
        first, *last = re.split(r"\s*bis\s*", part)
        if not last:
            result.append(first)
        elif first.isdigit() and last[0].isdigit():
            result += map(str, range(int(first), int(last[0]) + 1))
        elif first[:-1] == last[0][:-1] and first[-1].isalpha():
            result += [first[:-1] + chr(n) for n in range(ord(first[-1]), ord(last[0][-1]) + 1)]
        elif last[0][:-1] == first and last[0][-1].isalpha():
            result += [first] + [first + chr(n) for n in range(ord("a"), ord(last[0][-1]) + 1)]
        elif counted and first[:-1].isdigit() and last[0].isdigit():
            result += [first, *map(str, range(int(first[:-1]) + 1, int(last[0]) + 1))]
        else:
            raise Unknown
    return result


def places(phrase, context):
    """Alle genannten Stellen als {Ebene: Nummer}; was fehlt, ergänzt der Zusammenhang."""
    result, current, connected = [], dict(context), False
    for m in re.finditer(rf"\s*(?P<join>,|\bund\b|\bsowie\b)?\s*(?:de[mnr]\s+)?(?:\w+\s+)??(?P<unit>{UNIT})\s*(?P<labels>{LABELS})", phrase):
        name, labels = level(m["unit"]), spread(m["labels"])
        if m["join"] and connected:
            result += expand(current)
        elif name == "Satz" and ITEMS & set(current):
            name = "Innensatz"
        # Eine höhere Ebene ersetzt alles darunter.
        current = {k: v for k, v in current.items() if LEVELS.index(k) < LEVELS.index(name)} | {name: labels}
        connected = True
    return result + expand(current)


def expand(place):
    """Mehrere Sätze bleiben zusammen, von allem anderen gibt es je eine Stelle."""
    result = [{}]
    for name, labels in place.items():
        labels = labels if isinstance(labels, list) else [labels]
        choices = [labels[0] if len(labels) == 1 else labels] if "atz" in name and name != "Absatz" else labels
        result = [r | {name: label} for r in result for label in choices]
    return result


def selector(place):
    text = lambda name, v: text("Satz", v) if name == "Innensatz" else f"Sätze {', '.join(v[:-1])} und {v[-1]}" if isinstance(v, list) else f"{name} {v}"
    return " ".join(text(name, place[name]) for name in LEVELS[1:] if name in place)


def label(unit, key):
    return {"Absatz": f"({key})", "Nummer": f"{key}.", "Buchstabe": f"{key})", "Doppelbuchstabe": f"{key})"}[unit]


class Reader:
    """articles: Das Gesetz zählt Artikel statt Paragraphen. Intern heißt beides „§“."""

    def __init__(self, articles=False):
        self.sign, self.steps = "Artikel" if articles else "§", []

    def emit(self, operation, place, where=None, **values):
        if "§" not in place:
            raise Unknown
        self.steps.append(Step(Instruction(
            law="", paragraph=f"{self.sign} {place['§']}", operation=operation, selector=selector(place) if where is None else where, **values), origin="Regeln"))

    def walk(self, entries, context):
        while entries:
            (depth, _, text), *entries = entries
            size = next((n for n, entry in enumerate(entries) if entry[0] <= depth), len(entries))
            self.walk(entries[:size], self.attempt(text, context))
            entries = entries[size:]

    def attempt(self, text, context):
        """Liest einen Befehl ganz oder gar nicht; liefert den Zusammenhang für seine Untergliederung."""
        before = len(self.steps)
        self.quotes = []

        def hide(m):
            self.quotes.append(m[0][1:-1])
            return f"«{len(self.quotes) - 1}»"

        hidden = " ".join(re.sub(QUOTE, hide, text).split())
        inner = False
        if self.sign == "Artikel":
            # „Artikel 229 § 5“ ist ein Paragraph im Artikel, den kennt der Text nicht. „durch Artikel 2 des Gesetzes vom“ nennt keine Stelle.
            inner = "§" in hidden
            hidden = re.sub(r"(?<!durch )\bArtikel[ns]? (?=\d)", "§ ", hidden)
        # „§ 2 Absatz 1 des X-Gesetzes vom ... (BGBl. ...) wird“: Name und Fundstelle stören nur.
        hidden = re.sub(rf"({UNIT}\s*{LABEL}) (?:des|der) [A-ZÄÖÜ\[](?:[^«:]|«\d+»(?=[^«:]*? vom \d))*?(?= {VERB}\b)", r"\1", hidden)
        try:
            if inner:
                raise Unknown
            return self.command(hidden, context)
        except (Unknown, ValueError):  # ValueError: Eine Stelle ist nicht eindeutig (place, = ...).
            where = f"{self.sign} {context['§']}, " if "§" in context else ""
            self.steps[before:] = [Step(None, unread=f"{where}keine Regel passt: {' '.join(text.split())[:200]}", origin="Regeln")]
            return context

    def command(self, text, context):
        text = text.strip()
        if not re.search(r"\w", text):
            return context
        frame = re.match(rf"(.*?)\s*{VERB} wie folgt geändert:?\s*", text)
        if frame and ("«" not in frame[1] or re.search(r"^D(?:as|ie|er) [^«]*«\d+»[^«]* vom \d", frame[1])):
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
        m = re.match(rf"(?:In {OPEN}(?P<place>{PLACES}) {VERB} {OPEN}bisherigen? {old} (?:zu )?{new}"
                     rf"){end}", text) or re.match(rf"(?i:{OPEN})(?:bisherigen? )?(?:(?P<place>{PLACE}) )?{old} {VERB} (?:zu )?{new}{end}", text)
        if not m:
            return None
        unit, before, after = level(m["unit"]), spread(m["old"], counted=True), spread(m["new"], counted=True)
        if unit != level(m["to"]) or len(before) != len(after):
            raise Unknown
        place, = places(m["place"] or "", context)
        place = {k: v for k, v in place.items() if LEVELS.index(k) < LEVELS.index(unit)}
        if unit == "§":
            for a, b in zip(before, after):
                self.emit("change", {"§": a}, "", oldvalue=f"{self.sign} {a}", newvalue=f"{self.sign} {b}")
        elif unit != "Satz":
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
        gefasst = r"(?:wie folgt (?:neu )?gefasst|durch (?:(?:den|die|das) )?folgenden? [\w§, ]+ ersetzt)"
        if m := re.fullmatch(rf"(?:Die Überschrift(?: (?:des|von) (?P<place>{PLACES}))?|In (?P<other>{PLACES}) wird die Überschrift)(?: wird)? (?:wie folgt (?:neu )?gefasst|durch die folgende Überschrift ersetzt)", head):
            for place in places(m["place"] or m["other"] or "", context):
                self.emit("change", place, "", title=re.sub(rf"^{SIGN}\s*\d+[a-z]?\s+", "", new))
        elif re.fullmatch(rf"{VERB} {gefasst}", head) and len(context) > 1:
            self.emit("change", context, newvalue=new)
        elif m := re.fullmatch(rf"(?:Dem|Der) (?P<place>{PLACE}) {VERB} (?P<what>.+) vorangestellt", head):
            place, = places(m["place"], context)
            if "Satz" in m["what"] and not {"Satz", "Innensatz"} & set(place):
                place = place | {"Innensatz" if ITEMS & set(place) else "Satz": "1"}
            self.emit("insert", place, f"vor {selector(place)}", newvalue=new)
        elif m := re.fullmatch(rf"(?i:{OPEN})(?P<place>{PLACES}) {VERB} {gefasst}", head) or \
                re.fullmatch(rf"In {OPEN}(?P<outer>{PLACES}) {VERB} {OPEN}(?P<place>{PLACES}) {gefasst}", head):
            outer = m.groupdict().get("outer")
            found = places(m["place"], places(outer, context)[0] if outer else context)
            unit = max(found[0], key=LEVELS.index)
            if len(found) > 1 and unit != "§" and len({repr({**p, unit: ""}) for p in found}) == 1:
                # Drei Absätze können durch zwei ersetzt werden, darum treten alle auf einmal an die Stelle der alten.
                where = f"{selector({k: v for k, v in found[0].items() if k != unit})} {unit} {', '.join(p[unit] for p in found)}".strip()
                self.emit("change", found[0], where, newvalue=new)
                return context
            if unit == "§" and len(found) > 1:
                parts = {re.match(rf"{SIGN}\s*(\d+[a-z]?)", part)[1]: part for part in self.split_sections(new)}
                for key in dict.fromkeys([*(p["§"] for p in found), *parts]):
                    operation = "insert" if {"§": key} not in found else "change" if key in parts else "drop"
                    self.emit(operation, {"§": key}, "", newvalue=parts.get(key, ""))
                return context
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
        elif m := re.fullmatch(rf"(?:(?:Dem|Der|Den|In) {OPEN}(?P<place>{PLACES}) {VERB} (?P<what>.+)|(?P<alone>(?:[Ff]olgende|(?:Der|Die|Das) folgende).+) {VERB}|Es {VERB} (?P<es>.+)) angefügt", head):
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
        if "Satz" in name or name == "Innensatz":
            raise Unknown
        heads = [re.escape(label(name, p[name])) if name != "§" else rf"{SIGN}\s*{p[name]}\s*$" for p in found]
        starts = [re.search(rf"^{head}", new, re.M) for head in heads]
        if not all(starts):
            raise Unknown
        cuts = [m.start() for m in starts] + [len(new)]
        return [new[a:b].strip() for a, b in zip(cuts, cuts[1:])]

    def split_sections(self, new):
        # Steht die Überschrift in derselben Zeile, muss davor ein Satz zu Ende sein.
        parts = [part.strip() for part in re.split(rf"^(?={SIGN}\s*\d+[a-z]?\s*$)|(?<=\.\n)(?={SIGN}\s*\d+[a-z]?[ \t]+{TITLE}$)", new, flags=re.M) if part.strip()]
        if not all(re.match(rf"{SIGN}\s*\d", part) for part in parts):
            raise Unknown
        return parts

    def sections(self, new):
        for part in self.split_sections(new):
            self.emit("insert", {"§": re.match(rf"{SIGN}\s*(\d+[a-z]?)", part)[1]}, "", newvalue=part)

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
        parts = re.split(rf"(?:^|(?:,|\s+und)\s+)(?=[Ii]n\s+{OPEN}(?:neuen\s+)?(?:{UNIT}\s*\d|{PART}|Wortlaut|Überschrift))", text)
        found = [context]
        for n, part in enumerate(parts):
            if not part.strip():
                continue
            following = " ".join(parts[n:])
            # „und in Satz 2“ bleibt im zuletzt genannten Absatz.
            tail, context_here = "", found[-1]
            if m := re.match(rf"(?:[Ii]n {OPEN}|[Ii]m )({PART})\s*", part):
                tail = " " + m[1]
            elif m := re.match(rf"[Ii]n der Überschrift(?: (?:zu|des|von) (?P<place>§ ?{LABEL}))?(?= {VERB}\b)", part):
                found = [{k: v for k, v in place.items() if k == "§"} for place in places(m["place"] or "", context_here)[:1]]
                tail = "Überschrift"
            elif m := re.match(rf"[Ii]n {OPEN}(?:Wortlaut|(?P<place>{PLACES}))\s*", part):
                found = places(m["place"] or "", context_here)
                if inner := re.match(rf"(?:{VERB} )?(?:in de[mr] |im )?({PART})\s*", part[m.end():]):
                    tail = " " + inner[1]
            elif re.match(r"[Ii]n\b", part):
                raise Unknown
            each = bool(re.search(r"\bjeweils\b", part)) or any(isinstance(v, list) for p in found for v in p.values())
            body = part.replace("jeweils ", "")
            def operand(text):
                mark, quote = re.match(rf"{MARK}|", text)[0], re.search(r"«(\d+)»", text)
                return " ".join(filter(None, [MARKS.get(mark), quote and self.quotes[int(quote[1])]]))

            for m in re.finditer(
                rf"(?P<side>[Nn]ach|[Vv]or) {FILL}(?P<anchor>{WORDS})(?P<atend> am Ende)? {FILL}(?P<new>{NEW})"
                rf"|(?P<old>{OLD})(?: am Ende)?(?: {VERB})?(?: am Ende)? durch {FILL}(?P<by>{NEW})"
                rf"|am Ende {FILL}(?P<last>«\d+») (?:angefügt|eingefügt)"
                rf"|(?P<gone>{OLD})(?: am Ende)?", body
            ):
                used |= set(re.findall(r"«\d+»", m[0]))
                verb = re.search(r"\b(ersetzt|eingefügt|angefügt|gestrichen)\b", m[0] + body[m.end():] + following)
                verb = verb and verb[1]
                end = " am Ende" if " am Ende" in m[0] or (m["old"] or m["gone"]) in MARKS else ""
                for place in found:
                    where = (selector(place) + tail).strip()
                    if m["side"] and verb == "eingefügt":
                        anchor, new = operand(m["anchor"]), operand(m["new"])
                        if m["side"].lower() == "nach":
                            self.emit("insert", place, where, oldvalue=anchor, newvalue=new, each=each)
                        else:
                            self.emit("change", place, where, oldvalue=anchor, newvalue=f"{new} {anchor}", each=each)
                    elif m["side"] and m["side"].lower() == "nach" and verb == "gestrichen":
                        anchor, gone = operand(m["anchor"]), operand(m["new"])
                        glue = "" if gone[0] in ".,;:" else " "
                        self.emit("change", place, where, oldvalue=f"{anchor}{glue}{gone}", newvalue=anchor, each=each)
                    elif m["old"] and verb == "ersetzt":
                        self.emit("change", place, (where + end).strip(), oldvalue=operand(m["old"]), newvalue=operand(m["by"]), each=each)
                    elif m["last"]:
                        self.emit("insert", place, f"am Ende von {where}".removesuffix(" von "), newvalue=operand(m["last"]))
                    elif m["gone"] and verb == "gestrichen":
                        self.emit("drop", place, (where + end).strip(), oldvalue=operand(m["gone"]), each=each)
                    else:
                        raise Unknown
        if not used or len(used) < len(set(re.findall(r"«\d+»", text))):
            if not (re.search(MARK, text) and "«" not in text):
                raise Unknown
        return context


def read(amendments, articles=False):
    """Befehle und nicht verstandene Textstellen in der Reihenfolge des Textes, als Schritte zum Einarbeiten"""
    reader = Reader(articles)
    for part in article_parts(without_page_headers(amendments)):
        lines, name = part.strip().splitlines(), ""
        if re.match(r"Artikel\s", lines[0]):
            # Die Artikelüberschrift kann mehrere Zeilen haben oder fehlen, der Befehl beginnt mit der Stelle oder dem Gesetz.
            start = next((n for n, line in enumerate(lines[1:], 1) if re.match(r"\s*(?:§|(?:In|Im|Nach|Vor|Dem|Der|Die|Das|Den|Artikel)\s|\d+\.\s)", line)), 1)
            part, name = "\n".join(lines[start:]), lines[0].strip()
        before = len(reader.steps)
        reader.walk(commands(part), {})
        reader.steps[before:] = [step._replace(part=name) for step in reader.steps[before:]]
    return reader.steps


def merge(state):
    """Wie graph.app.invoke, nur ohne Sprachmodell"""
    amendments = without_page_headers(state["amendments"])
    return replay(state["original"], amendments, read(amendments, has_articles(parse_original_law(state)["sections"])))


def wording(section):
    return flat(f"{section.title}\n{section.content}") if section else ""


def second_opinion(original, amendments, sections, decided=()):
    """Gegenprobe zu einem Ergebnis: ([(Ergebnis, Regeln)] der abweichenden Paragraphen, None wo einer fehlt; [nicht prüfbare Stellen])"""
    own = merge({"original": original, "amendments": amendments})
    sign = "Artikel" if has_articles(own["sections"]) else "§"
    # Wo die Regeln selbst unsicher sind, sagen sie nichts. Ihre Meldungen nennen den Paragraphen, Zitate zählen dabei nicht.
    named = [re.findall(rf"{ARTICLE if sign == 'Artikel' else '§'}\s*(\d+[a-z]?)", re.sub(QUOTE, "", problem)) for problem in own["problems"]]
    unsure = {key for keys in named for key in keys}
    old, got, rule = ({paragraph_key(s.identifier): s for s in part}
                      for part in (parse_original_law({"original": original})["sections"], sections, own["sections"]))
    # Ohne Paragraph in der Meldung kann der unverstandene Befehl überall hingehören, dann zählt nur, was die Regeln selbst ändern.
    vague = not all(named)
    keys = [key for key in sorted({**got, **rule}, key=order)
            if key not in unsure and key not in decided and wording(got.get(key)) != wording(rule.get(key)) and (not vague or wording(old.get(key)) != wording(rule.get(key)))]
    return [(got.get(key), rule.get(key)) for key in keys], \
        [f"{sign} {key}" for key in sorted(unsure, key=order)] + ["Befehle ohne erkennbaren Paragraphen"] * vague


def excerpts(a, b):
    """Die erste Stelle, an der sich zwei Texte unterscheiden, mit ein paar Wörtern davor und danach"""
    a, b = a.split(), b.split()
    _, i, j, k, l = next(code for code in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if code[0] != "equal")

    def cut(words, start, end):
        changed = words[start:end] if end - start <= 16 else [*words[start:start + 8], "[…]", *words[end - 8:end]]
        return " ".join(["…"] * (start > 5) + words[max(start - 5, 0):start] + changed + words[end:end + 5] + ["…"] * (end + 5 < len(words)))

    return cut(a, i, j), cut(b, k, l)


def objections(original, amendments, sections, decided=()):
    """Die Abweichungen der Gegenprobe als Hinweise"""
    old = {paragraph_key(s.identifier): s for s in parse_original_law({"original": original})["sections"]}
    hints = []
    for got, rule in second_opinion(original, amendments, sections, decided)[0]:
        name = (got or rule).identifier
        if not got or not rule:
            hints.append(f"Bitte prüfen, {name}: Den Paragraphen gibt es {'nur im Ergebnis, nicht' if got else 'nicht im Ergebnis, aber'} in der Gegenprobe mit festen Regeln.")
            continue
        before = wording(old.get(paragraph_key(name)))
        reason = "Hier wurde nichts geändert, nach festen Regeln steht dazu aber ein Befehl im Änderungsgesetz." if wording(got) == before else \
            "Hier wurde etwas geändert, feste Regeln finden dazu aber keinen Befehl." if wording(rule) == before else \
            "Die Gegenprobe mit festen Regeln kommt zu einem anderen Wortlaut."
        mine, other = excerpts(wording(got), wording(rule))
        hints.append(f"Bitte prüfen, {name}: {reason} Im Ergebnis steht: „{mine}“. Nach den Regeln: „{other}“.")
    return hints
