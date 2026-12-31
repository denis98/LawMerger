"""Der Rückweg: aus bisheriger und neuer Fassung die Befehle eines Änderungsgesetzes. Ohne Sprachmodell.

Jeder Befehl wird sofort mit denselben Funktionen eingearbeitet, die graph.py für den Hinweg nutzt. Führt das nicht genau zur
neuen Fassung, wird die nächstgrößere Einheit neu gefasst (Satz, dann Absatz, dann Paragraph).
"""
import re
from difflib import SequenceMatcher
from itertools import groupby
from string import ascii_lowercase
from typing import Callable, NamedTuple

from graph import EDITS, Instruction, LawSection, process
from lawtext import LEVELS, SIGN, Unresolved, find, has_articles, items, order, paragraph_key, scope, sentences, split_law, subsections

ARTICLES = {"Absatz": ("der", "Der", "folgender"), "Nummer": ("die", "Die", "folgende"),
            "Buchstabe": ("der", "Der", "folgender"), "Doppelbuchstabe": ("der", "Der", "folgender")}
PLURAL = {"Absatz": "Absätze", "Nummer": "Nummern", "Buchstabe": "Buchstaben", "Doppelbuchstabe": "Doppelbuchstaben"}
MARKS = {".": ("der Punkt", "einen Punkt"), ",": ("das Komma", "ein Komma"), ";": ("das Semikolon", "ein Semikolon")}


class Command(NamedTuple):
    path: tuple  # z.B. ("§ 2", "Absatz 1", "neuer Satz 3"), "neuer" nach einer Verschiebung
    render: Callable[[str], str]  # bekommt den Teil des Pfads, den die Gliederung darüber noch nicht nennt


class Draft(NamedTuple):
    text: str  # leer, wenn sich nichts geändert hat
    hints: list
    failed: list  # Paragraphen, bei denen die Gegenprobe nicht aufgeht
    old: list
    new: list


def no_model(*args):
    raise Unresolved("Die Stelle ist ohne Sprachmodell nicht eindeutig")


def flat(text):
    """Text zum Vergleichen: Leerraum und Platzhalter für Aufgehobenes zählen nicht."""
    return " ".join(re.sub(r"^(?:\(\d+[a-z]?\)\s+)?\(weggefallen\)$", "", text, flags=re.M).split())


def similarity(a, b):
    return SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def align(old, new, labels=None):
    """Ordnet Einheiten einander zu, ohne die Reihenfolge zu ändern: [(Index alt, Index neu)], None = fehlt dort."""
    def value(i, j):
        same = bool(labels) and labels[0][i] == labels[1][j]
        ratio = similarity(old[i], new[j])
        return ratio + 0.3 * same if same or ratio >= 0.5 else -1

    best = [[(0, None)] * (len(new) + 1) for _ in range(len(old) + 1)]
    for i in range(len(old) - 1, -1, -1):
        for j in range(len(new) - 1, -1, -1):
            best[i][j] = max((best[i + 1][j + 1][0] + value(i, j), 2), (best[i + 1][j][0], 1), (best[i][j + 1][0], 0))
    pairs, i, j = [], 0, 0
    while i < len(old) or j < len(new):
        step = 1 if j == len(new) else 0 if i == len(old) else best[i][j][1]
        pairs.append((i if step else None, j if step != 1 else None))
        i, j = i + (step > 0), j + (step != 1)
    return pairs


def selector_of(path):
    return " ".join(path[1:]).replace("neuer ", "")


def refer(rest, new):
    """'neuer Satz 7' -> 'dem neuen Satz 7' (new='dem neuen'), sonst nur die Stelle"""
    return (f"{new} {rest[6:]}" if rest.startswith("neuer ") else rest).replace("neuer ", "")


def noun(text):
    """(Bezeichnung im Nominativ, im Dativ, Verb) für ein Zitat"""
    words = text.split()
    if re.fullmatch(r"(?:(?:§+|Abs(?:atz(?:es)?|ätzen?|\.)|S(?:atz(?:es)?|ätzen?)|Nummern?|Nr\.|Buchstaben?|und|bis|\d+[a-z]?)[\s,]*)+", text) and re.search(r"\d", text):
        return "die Angabe", "der Angabe", "wird"
    return ("das Wort", "dem Wort", "wird") if len(words) == 1 else ("die Wörter", "den Wörtern", "werden")


def cite(text):
    """Zitate im Zitat stehen in halben Anführungszeichen, sonst endet das äußere zu früh."""
    return f"„{half_quotes(text)}“"


def half_quotes(text):
    return text.replace("„", "‚").replace("“", "‘")


def counted(count, one, many):
    return one if count == 1 else many


def chunks(old, new):
    """Geänderte Stellen als Wortbereiche [(a0, a1, b0, b1)] samt Wörtern beider Texte."""
    a, b = ([m.span() for m in re.finditer(r"\w+(?:[-\u2010\u2011/]\w+)*|[^\w\s]", text)] for text in (old, new))
    blocks = SequenceMatcher(None, [old[slice(*s)] for s in a], [new[slice(*s)] for s in b], autojunk=False).get_opcodes()
    result = []
    for tag, a0, a1, b0, b1 in blocks:
        if tag == "equal":
            continue
        if result:
            p0, p1, q0, q1 = result[-1]
            # Kurze Übereinstimmungen zwischen langen Änderungen sind Zufall.
            if a0 - p1 <= 3 and a0 - p1 < max(p1 - p0, q1 - q0, a1 - a0, b1 - b0):
                result[-1] = (p0, a1, q0, b1)
                continue
        result.append((a0, a1, b0, b1))
    return result, a, b


class Drafter:
    """Ändert content Befehl für Befehl zur neuen Fassung und merkt sich die Befehle."""

    def __init__(self, name, content):
        self.name, self.content = name, content
        self.commands, self.instructions = [], []

    def apply(self, operation, selector="", **values):
        inst = Instruction(law="", paragraph=self.name, selector=selector, operation=operation, **values)
        self.content = EDITS[operation](self.content, inst, no_model)
        self.instructions.append(inst)

    def add(self, path, render):
        self.commands.append(Command(tuple(path), render))

    def attempt(self, fine, coarse):
        saved = self.content, len(self.commands), len(self.instructions)
        try:
            fine()
        except Unresolved:
            self.content = saved[0]
            del self.commands[saved[1]:], self.instructions[saved[2]:]
            coarse()

    def span(self, path):
        ranges, exact = scope(self.content, selector_of(path))
        if not exact or len(ranges) != 1:
            raise Unresolved("Die Stelle ist nicht eindeutig")
        return ranges[0]

    def text(self, path):
        return self.content[slice(*self.span(path))]

    def check(self, path, target):
        if flat(self.text(path)) != flat(target):
            raise Unresolved("Die Befehle ergeben nicht die neue Fassung")

    # Paragraph

    def section(self, old, new):
        def fine():
            if old.title != new.title:
                if not new.title:
                    raise Unresolved("Eine Überschrift lässt sich nur mit dem Paragraphen streichen")
                self.instructions.append(Instruction(law="", paragraph=self.name, operation="change", title=new.title))
                self.add([self.name], lambda rest: f"Die Überschrift{f' des {rest}'.replace('Artikel', 'Artikels') if rest else ''} wird wie folgt gefasst:\n{cite(new.title)}")
            if flat(old.content) == flat(new.content):
                return
            target, here = subsections(new.content), [self.name]
            if not target and not subsections(self.content):
                self.sentences(here, new.content)
            elif not target or new.content[:target[0][1]].strip() or similarity(old.content, new.content) < 0.3:
                raise Unresolved("Der Aufbau ist ein anderer")
            else:
                if not subsections(self.content):
                    self.apply("insert", "am Anfang", newvalue="(1)")
                    self.add(here, lambda rest: f"Der Wortlaut{f' des {rest}'.replace('Artikel', 'Artikels') if rest else ''} wird Absatz 1.")
                now = [(f"({key})", self.content[a:b]) for key, a, b in subsections(self.content)]
                self.units(here, "Absatz", now, [(f"({key})", new.content[a:b]) for key, a, b in target], self.sentences)
            self.check(here, new.content)

        def coarse():
            text = "\n".join(filter(None, [self.name, new.title, new.content]))
            self.instructions.append(Instruction(law="", paragraph=self.name, operation="change", title=new.title, newvalue=text))
            self.content = new.content
            self.add([self.name], lambda rest: f"{rest} wird wie folgt gefasst:\n{cite(text)}")

        self.attempt(fine, coarse)

    # Absätze, Nummern und Buchstaben

    def units(self, path, kind, old, new, edit, tail=False):
        """old und new: [(Bezeichnung wie '(2)' oder '3.', Text samt Bezeichnung)]"""
        article, start, following = ARTICLES[kind]
        selector = selector_of(path)
        name = lambda label: f"{kind} {label.strip('().')}"
        at = lambda label: " ".join(filter(None, [selector, name(label)]))
        body = lambda unit: flat(unit[1][len(unit[0]):])
        gone = lambda unit: unit[1][len(unit[0]):].strip() == "(weggefallen)"

        def several(labels):
            keys = [label.strip("().") for label in labels]
            return f"{PLURAL[kind]} {keys[0]} {'und' if len(keys) == 2 else 'bis'} {keys[-1]}"

        pairs = []
        for i, j in align([body(u) for u in old], [body(u) for u in new], ([u[0] for u in old], [u[0] for u in new])):
            pairs.append((i, None) if j is not None and gone(new[j]) and i is not None and not gone(old[i]) else (i, j))
        pairs = [(i, j) for i, j in pairs if not (j is None and gone(old[i])) and not (i is None and gone(new[j]))]
        state = lambda pair: "drop" if pair[1] is None else "insert" if pair[0] is None else "keep"
        done, remaining = None, len(pairs)
        for what, run in groupby(pairs, key=state):
            run = list(run)
            remaining -= len(run)
            if what == "drop":
                labels = [old[i][0] for i, _ in run]
                for label in labels:
                    self.apply("drop", at(label))
                for label in labels:
                    self.add([*path, name(label)], lambda rest: f"{refer(rest, 'Der neue')} wird aufgehoben.")
            elif what == "insert":
                fresh, previous = [new[j] for _, j in run], done
                for label, text in fresh:
                    where = f"nach {at(done)}" if done else f"vor {at(old[0][0])}"
                    self.apply("insert", where, newvalue=text)
                    done = label
                labels = [label for label, _ in fresh]
                what_new = f"{following} {name(labels[0])}" if len(labels) == 1 else f"die folgenden {several(labels)}"
                verb, quoted = counted(len(labels), "wird", "werden"), "\n".join(text for _, text in fresh)
                if previous and not remaining and not tail:
                    self.add(path, lambda rest, v=verb, w=what_new, q=quoted:
                             (f"Dem {rest} {v} {w} angefügt" if rest.startswith(("§", "Artikel", "Absatz")) else
                              f"In {refer(rest, 'dem neuen')} {v} {w} angefügt" if rest else f"{w[0].upper()}{w[1:]} {v} angefügt") + f":\n{cite(q)}")
                else:
                    lead, anchor = ("Nach", name(previous)) if previous else ("Vor", name(old[0][0]))
                    self.add(path, lambda rest, l=lead, a=anchor, v=verb, w=what_new, q=quoted:
                             f"{l} {refer(rest, 'dem neuen')}{' ' if rest else ''}{a} {v} {w} eingefügt:\n{cite(q)}")
            else:
                moved = [(old[i][0], new[j][0]) for i, j in run if old[i][0] != new[j][0]]
                for before, after in moved:
                    self.apply("change", at(before), oldvalue=before, newvalue=after)
                if len(moved) == 1:
                    (before, after), = moved
                    self.add(path, lambda rest, b=name(before), a=name(after):
                             f"In {refer(rest, 'dem neuen')} wird {article} bisherige {b} {a}." if rest else f"{start} bisherige {b} wird {a}.")
                elif moved:
                    if len({label_shift(before, after) for before, after in moved}) != 1:
                        raise Unresolved("Die Nummern verschieben sich uneinheitlich")
                    self.add(path, lambda rest, b=several([m[0] for m in moved]), a=several([m[1] for m in moved]):
                             f"In {refer(rest, 'dem neuen')} werden die bisherigen {b} die {a}." if rest else f"Die bisherigen {b} werden die {a}.")
                for i, j in run:
                    done, target = new[j]
                    here = [*path, name(done)]
                    if body(old[i]) != body(new[j]):
                        self.attempt(lambda: (edit(here, target), self.check(here, target)), lambda: self.restate(here, target))

    def restate(self, path, target):
        self.span(path)
        self.apply("change", selector_of(path), newvalue=target)
        self.check(path, target)
        self.add(path, lambda rest: f"{refer(rest, 'Der neue')} wird wie folgt gefasst:\n{cite(target)}")

    # Sätze

    def sentences(self, path, target):
        now, then = self.text(path), [target[slice(*s)] for s in sentences(target, 0, len(target))]
        old = [now[slice(*s)] for s in sentences(now, 0, len(now))]
        if len(old) == len(then) == 1:
            return self.wording(path, target)
        if similarity(now, target) < 0.4:
            raise Unresolved("Fast alles ist neu")
        selector = selector_of(path)
        at = lambda which: " ".join(filter(None, [selector, which]))
        position, pairs = 0, align([flat(s) for s in old], [flat(s) for s in then])
        remaining = len([1 for i, _ in pairs if i is not None])
        for keep, run in groupby(pairs, key=lambda pair: None not in pair):
            run = list(run)
            gone, fresh = [i for i, _ in run if i is not None], [j for _, j in run if j is not None]
            # Gestrichen und an derselben Stelle ersetzt ist eine Neufassung.
            both = len(gone) if keep else min(len(gone), len(fresh))
            for i, j in zip(gone[:both], fresh):
                position, remaining = position + 1, remaining - 1
                if flat(old[i]) == flat(then[j]):
                    continue
                here, sentence = [*path, f"{'neuer ' * (position != i + 1)}Satz {position}"], then[j]
                again = lambda: self.restate(here, sentence)
                if keep:
                    self.attempt(lambda: (self.wording(here, sentence), self.check(here, sentence)), again)
                else:
                    again()
            if len(gone) > both:
                count = len(gone) - both
                numbers = [position + n + 1 for n in range(count)]
                shifted = position != gone[both]
                which = f"Satz {numbers[0]}" if count == 1 else f"Sätze {numbers[0]} {'und' if count == 2 else 'bis'} {numbers[-1]}"
                self.apply("drop", at(which))
                remaining -= count
                if count == 1:
                    self.add([*path, "neuer " * shifted + which], lambda rest: f"{refer(rest, 'Der neue')} wird aufgehoben.")
                else:
                    self.add(path, lambda rest, w=" neuen " * shifted + which: " ".join((f"In {rest} werden die {w} aufgehoben." if rest else f"Die {w} werden aufgehoben.").split()))
            elif len(fresh) > both:
                new = [then[j] for j in fresh[both:]]
                text = new[0]
                for previous, following in zip(new, new[1:]):
                    text += ("\n" if "\n" in previous else " ") + following
                verb = counted(len(new), "wird folgender Satz", "werden die folgenden Sätze")
                if not remaining:
                    self.apply("insert", f"am Ende von {selector}" if selector else "am Ende", newvalue=text)
                    self.add(path, lambda rest, v=verb, t=text:
                             (f"Dem {rest} {v}" if rest else {"wird folgender Satz": "Folgender Satz wird"}.get(v, "Die folgenden Sätze werden"))
                             + f" angefügt:\n{cite(t)}")
                else:
                    lead, anchor = ("Nach", f"Satz {position}") if position else ("Vor", "Satz 1")
                    self.apply("insert", f"{lead.lower()} {at(anchor)}", newvalue=text)
                    self.add(path, lambda rest, l=lead, a=anchor, v=verb, t=text: f"{l} {f'{rest} ' if rest else ''}{a} {v} eingefügt:\n{cite(t)}")
                position += len(new)

    # Wortlaut eines Satzes oder Gliederungspunkts

    def wording(self, path, target):
        now = self.text(path)
        depth = next((n + 1 for n, (kind, _) in enumerate(LEVELS) if path[-1].startswith(kind)), 0)
        for level in range(depth, len(LEVELS)):
            old, new = items(now, 0, len(now), level), items(target, 0, len(target), level)
            if bool(old) != bool(new):
                raise Unresolved("Eine Aufzählung kommt hinzu oder entfällt")
            if old:
                self.words(path, target[:new[0][1]] + now[old[0][1]:])
                self.units(path, LEVELS[level][0], [(l, now[a:b]) for l, a, b in old], [(l, target[a:b]) for l, a, b in new],
                           self.wording, tail=bool(now[old[-1][2]:].strip()))
                break
        else:
            if similarity(now, target) < 0.4:
                raise Unresolved("Fast alles ist neu")
        self.words(path, target)

    def words(self, path, target):
        phrases = []
        while flat(self.text(path)) != flat(target):
            if len(phrases) == 3:
                raise Unresolved("Zu viele einzelne Änderungen, eine Neufassung ist lesbarer")
            phrases.append(self.phrase(path, self.text(path), target))
        if phrases:
            self.add(path, lambda rest: f"In {refer(rest, 'dem neuen') or 'dem Wortlaut'} {join(phrases)}.")

    def phrase(self, path, now, target):
        """Setzt die erste Abweichung um; liefert (Satzteil, Verb)."""
        found, a, b = chunks(now, target)
        if not found:
            raise Unresolved("Nur die Zeichensetzung im Leerraum ist anders")
        selector, (a0, a1, b0, b1) = selector_of(path), found[0]
        old, new = (text[spans[x][0]:spans[y - 1][1]] if y > x else "" for text, spans, x, y in ((now, a, a0, a1), (target, b, b0, b1)))
        if "\n" in old + new:
            raise Unresolved("Die Änderung geht über eine Zeile hinaus")
        if old in MARKS and new in MARKS and a1 == len(a):
            self.apply("change", f"{selector} am Ende".strip(), oldvalue=old, newvalue=new)
            return f"wird {MARKS[old][0]} am Ende durch {MARKS[new][1]}", "ersetzt"

        word = lambda text: re.match(r"[^\W\d]|§", text)
        if not old and re.search(r"\w", new):
            for first in range(a0 - 1, max(a0 - 9, -1), -1):
                anchor = now[a[first][0]:a[a0 - 1][1]]
                if "\n" in anchor:
                    break
                if word(anchor) and len(find(now, anchor)) == 1:
                    self.apply("insert", selector, oldvalue=anchor, newvalue=new)
                    return f"{noun(new)[2]} nach {noun(anchor)[1]} {cite(anchor)} {noun(new)[0]} {cite(new)}", "eingefügt"
        if not new and re.search(r"\w", old) and word(old) and len(find(now, old)) == 1:
            self.apply("drop", selector, oldvalue=old)
            return f"{noun(old)[2]} {noun(old)[0]} {cite(old)}", "gestrichen"

        # So viele Nachbarwörter mitnehmen, bis die Stelle eindeutig ist; am Satzanfang nach rechts.
        for extra in range(9):
            left = min(extra, a0)
            right = extra - left
            if a1 + right > len(a) or b1 + right > len(b) or a1 + right == a0 - left or b1 + right == b0 - left:
                continue
            x, y = now[a[a0 - left][0]:a[a1 + right - 1][1]], target[b[b0 - left][0]:b[b1 + right - 1][1]]
            if "\n" in x + y:
                break
            if not word(x) or left == 0 and not word(y) and a0:
                continue
            hits = len(find(now, x))
            everywhere = now
            for start, end in reversed(find(now, x)):
                everywhere = everywhere[:start] + y + everywhere[end:]
            each = hits > 1 and len(chunks(everywhere, target)[0]) <= len(found) - hits
            if hits == 1 or each:
                self.apply("change", selector, oldvalue=x, newvalue=y, each=each)
                accusative = noun(y)[0]
                return f"{noun(x)[2]}{' jeweils' if each else ''} {noun(x)[0]} {cite(x)} durch {accusative} {cite(y)}", "ersetzt"
        raise Unresolved("Die Stelle lässt sich nicht eindeutig zitieren")


def label_shift(before, after):
    number = lambda label: int(re.sub(r"\D", "", label)) if re.search(r"\d", label) else ord(label[0])
    return number(after) - number(before)


def join(phrases):
    """'wird A durch B und wird C durch D ersetzt, werden nach E die Wörter F eingefügt und wird G gestrichen'"""
    listed = lambda parts: " und ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
    return listed([f"{listed([text for text, _ in group])} {verb}" for verb, group in groupby(phrases, key=lambda p: p[1])])


NUMBERING = (lambda n: f"{n + 1}.", lambda n: f"{letter(n)})", lambda n: f"{letter(n) * 2})")


def letter(n):
    # shortcut: nach z folgen z1, z2 ..., ändern, falls je ein Paragraph mehr als 26 Befehle braucht.
    return ascii_lowercase[n] if n < 26 else f"z{n - 25}"


def outline(commands, depth=0, level=0, law=""):
    """Gliedert nach Paragraph und Absatz: 1. / a) / aa). law steht in der Überschrift, wenn nur ein Paragraph betroffen ist."""
    def group(command):
        head = command.path[depth] if len(command.path) > depth else ""
        # Alles unterhalb des Absatzes bleibt in einem Satz: "In Satz 1 Nummer 2 wird ..."
        return head if depth == 0 and head or head.startswith("Absatz") else id(command)

    groups = [list(members) for _, members in groupby(commands, key=group)]
    entries = []
    for members in groups:
        if len(members) == 1:
            entries.append(members[0].render(" ".join(members[0].path[depth:])))
            continue
        below = depth + 1
        if all(len(c.path) > below and c.path[below] == members[0].path[below] and c.path[below].startswith("Absatz") for c in members):
            below += 1
        head = " ".join(members[0].path[depth:below]) + (f" {law}" if law and len(groups) == 1 else "")
        inner = level if law and len(groups) == 1 else level + 1
        entries.append(f"{head} wird wie folgt geändert:\n{outline(members, below, inner)}")
    return "\n".join(entries if len(entries) == 1 else [f"{NUMBERING[level](n)} {entry}" for n, entry in enumerate(entries)])


def law_name(law):
    """Erste Zeile des Gesetzestexts, falls sie ein Name ist."""
    first = next((line.strip() for line in law.splitlines() if line.strip()), "")
    return "" if re.match(rf"{SIGN}\s*\d", first) else re.sub(r"\s*\(Auszug\)$", "", first)


def heading(name):
    """(Das Gesetz, des Gesetzes)"""
    if not name:
        return "[Name des Gesetzes]", "[Name des Gesetzes]"
    if re.search(r"(?:ordnung|satzung)$", name):
        return f"Die {name}", f"der {name}"
    if re.search(r"(?:gesetz|buch)$", name):
        return f"Das {name}", f"des {name}{'es' if name.endswith('gesetz') else 's'}"
    # „Grundgesetz für die Bundesrepublik Deutschland“
    if m := re.match(r"(\w*gesetz)( (?:für|zum|zur) .*)", name):
        return f"Das {name}", f"des {m[1]}es{m[2]}"
    return name, name


def sections_of(law):
    sections = [LawSection(law="", identifier=i, title=t, content=c, above=above) for i, t, c, above in split_law(law)]
    if not sections:
        raise ValueError("Im Gesetzestext wurde kein Paragraph und kein Artikel gefunden (Zeilen, die mit „§ 1“ oder „Artikel 1“ beginnen).")
    return sections


def draft(old_law, new_law, name=""):
    """Artikel eines Änderungsgesetzes, der old_law zu new_law macht."""
    all_old, all_new = sections_of(old_law), sections_of(new_law)
    sign = "Artikel" if has_articles(all_old) else "§"
    old, new = ({key: s for s in part if (key := paragraph_key(s.identifier))[0].isdigit()} for part in (all_old, all_new))
    commands, instructions = [], []
    for key in sorted({**old, **new}, key=order):
        label = f"{sign} {key}"
        before, after = old.get(key), new.get(key)
        if after and not flat(after.content) and before and flat(before.content) or before and flat(before.content) and not after:
            instructions.append(Instruction(law="", paragraph=label, operation="drop"))
            commands.append(Command((label,), lambda rest: f"{rest} wird aufgehoben."))
        elif before and after:
            drafter = Drafter(label, before.content)
            drafter.section(before, after)
            commands += drafter.commands
            instructions += drafter.instructions
        elif after and flat(after.content):
            text = "\n".join(filter(None, [label, after.title, after.content]))
            instructions.append(Instruction(law="", paragraph=label, operation="insert", title=after.title, newvalue=text))
            smaller = [k for k in {**old, **new} if order(k) < order(key)]
            larger = [k for k in old if order(k) > order(key)]
            where = "Folgender {} wird angefügt" if not larger else \
                f"Nach {sign} {max(smaller, key=order)} wird folgender {{}} eingefügt" if smaller else \
                f"Vor {sign} {min(larger, key=order)} wird folgender {{}} eingefügt"
            commands.append(Command((), lambda rest, w=where.format(label), t=text: f"{w}:\n{cite(t)}"))
    hints = []
    preamble = lambda law: flat(re.split(rf"^[ \t]*{SIGN}", law, maxsplit=1, flags=re.M)[0])
    if preamble(old_law) != preamble(new_law):
        hints.append("Änderungen vor dem ersten Paragraphen (Name, Inhaltsübersicht) sind nicht enthalten.")
    if [s.above for s in old.values() if s.above] != [s.above for s in new.values() if s.above]:
        hints.append("Änderungen an Gliederungsüberschriften (Abschnitt, Kapitel …) sind nicht enthalten.")
    annexes = lambda sections: [(s.identifier, s.title, flat(s.content)) for s in sections if not paragraph_key(s.identifier)[0].isdigit()]
    if annexes(all_old) != annexes(all_new):
        hints.append("Änderungen an Anlagen sind nicht enthalten.")
    if not commands:
        return Draft("", hints, [], all_old, all_new)
    subject, genitive = heading(name.strip())
    citation = "[Datum, Fundstelle, letzte Änderung]"
    body = outline(commands, law=f"{genitive} {citation}")
    if citation not in body:
        body = f"{subject} {citation} wird wie folgt geändert:\n{body}"
    text = f"Artikel [Nummer]\nÄnderung {genitive}\n{body}"
    return Draft(text, hints, verify(old, new, text, instructions, sign), all_old, all_new)


def verify(old, new, text, instructions, sign):
    """Gegenprobe: arbeitet alle Befehle in die bisherige Fassung ein; liefert die Paragraphen, die dann nicht stimmen."""
    cited = [i.model_copy(update={f: half_quotes(getattr(i, f)) for f in ("oldvalue", "newvalue", "title")}) for i in instructions]
    state = {"sections": list(old.values()), "instructions": cited, "problems": [], "amendments": text}
    while state["instructions"]:
        state |= process(state, lambda content, inst: EDITS[inst.operation](content, inst, no_model))
    result = {paragraph_key(s.identifier): (s.title, flat(s.content)) for s in state["sections"] if flat(s.content)}
    target = {key: (s.title, flat(s.content)) for key, s in new.items() if flat(s.content)}
    return [f"{sign} {key}" for key in sorted({**result, **target}, key=order) if result.get(key) != target.get(key)]
