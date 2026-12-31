"""Das Änderungsgesetz als Ganzes, ohne Sprachmodell: Abschnitte, betroffenes Gesetz und Inkrafttreten."""
import re
from datetime import date, timedelta
from typing import NamedTuple

from lawtext import MONTHS, QUOTE, article_parts, entries, sentences, split_articles, without_page_headers

LONG = 4000  # Zeichen, ab hier geht eine Nummer buchstabenweise ans Modell


class Part(NamedTuple):
    """Ein Abschnitt, der für sich gelesen und eingearbeitet wird"""
    path: tuple  # ('1', '4', 'a') für Artikel 1 Nummer 4 Buchstabe a, der Artikel ist leer, wenn keiner genannt ist
    name: str
    context: tuple  # Überschriften und Einleitungssätze darüber, von außen nach innen
    text: str


def parts(amendments, split=()):
    """Alle Abschnitte in der Reihenfolge des Textes. split: Pfade, die einen eigenen Abschnitt brauchen."""
    result = []
    for article in article_parts(without_page_headers(amendments)):
        number = re.match(r"\s*Artikel\s+(\w+)", article)
        result += divide((number[1] if number else "",), f"Artikel {number[1]}" if number else "", (), "", article, split)
    return result


def divide(path, name, context, head, body, split):
    """head ist die Bezeichnung des Glieds im Text ('4. '), body alles danach."""
    whole = Part(path, name, context, head + body)
    found = entries(body)
    kids = [entry for entry in found[1:] if entry[0] == min(e[0] for e in found[1:])]
    finer = any(len(p) > len(path) and p[:len(path)] == path for p in split)
    intro = body[:kids[0][2]] if kids else body
    # „Der Wortlaut wird Absatz 1 und wie folgt geändert:“ ordnet selbst etwas an.
    plain = re.sub(QUOTE, "", re.sub(r"zuletzt durch.*?geändert worden (?:ist|sind)", "", intro, flags=re.S))
    orders = re.search(r"\b(?:ersetzt|gefasst|eingefügt|angefügt|gestrichen|aufgehoben)\b|\b(?:wird|werden)\s+(?:zu\s+)?(?:die\s+)?(?:§|Absatz|Absätze|Nummer|Buchstabe|Artikel)", plain)
    if not kids or len(path) > 1 and not finer and (len(whole.text) <= LONG or orders):
        return [whole]
    result = [Part(path, name, context, head + intro)] if orders else []
    ends = [start for _, _, start, _ in kids[1:]] + [len(body)]
    for (depth, label, start, own), end in zip(kids, ends):
        below = (*path, *[""] * (depth + 1 - len(path)), label.split()[-1])
        result += divide(below, f"{name} {label}".strip(), (*context, head + intro), body[start:own], body[own:end], split)
    return result


def join(chosen):
    """Abschnitte wieder als Änderungsgesetz, jede Einleitung nur einmal"""
    text, before = "", ()
    for part in chosen:
        same = next((n for n, (a, b) in enumerate(zip(before, part.context)) if a != b), min(len(before), len(part.context)))
        text += "".join(part.context[same:]) + part.text
        before = part.context
        text += "" if text.endswith("\n") else "\n"
    return text


# Welches Gesetz?

def words(text):
    """Stämme der großgeschriebenen Wörter: 'des Ersten Buches' passt zu 'Erstes Buch', 'Schiffahrt' zu 'Schifffahrt'"""
    found = [re.sub(r"(.)\1\1", r"\1\1", word.lower()) for word in re.findall(r"\b[A-ZÄÖÜ][^\W\d_]+", text)]
    return {re.sub(r"(?<=\w{3})(?:es|en|em|er|e|s|n)$", "", word) for word in found}


def amended_law(article):
    """Name des Gesetzes, das ein Artikel ändert, wie er im Text steht (gebeugt). Leer, wenn er keins nennt."""
    text = " ".join(re.sub(QUOTE, lambda m: m[0] if "\n" not in m[0] else "", article)[:1500].split())
    title = re.search(r"\b(?:Weitere )?Änderung(?:en)? (?:de[sr]|von) (.+?)(?= (?:Das|Die|Der|Dem|In|Im|Nach|Vor|§+|Artikel|\d+\.) |$)", text)
    intro = re.search(r"\b(?:Das|Die|Der|des|der) ((?:[A-ZÄÖÜ]|\w+-)[^:;„]*?) (?:vom \d|in der (?:Fassung|im Bundesgesetzblatt)|\(BGBl)", text)
    return (title or intro or ("", ""))[1]


def fits(law, article):
    """Ändert der Artikel dieses Gesetz? None, wenn eine Seite keinen Namen nennt."""
    front = re.split(r"^[ \t]*(?:§|Art(?:ikel|\.)?)\s*\d", law, maxsplit=1, flags=re.M)[0]
    name = next((line for line in front.splitlines() if line.strip()), "")
    own, other = words(re.sub(r"\(.*", "", name)), words(amended_law(article))
    generic = {"gesetz", "verordnung"}
    if not own - generic or not other - generic or re.fullmatch(r"\S*[A-ZÄÖÜ]", name.strip()):  # „BGB“ lässt sich nicht vergleichen.
        return None
    return other <= words(front) or own <= other


def foreign(law, amendments):
    """Warnung, wenn das Änderungsgesetz ein anderes Gesetz nennt"""
    others = [amended_law(part) for part in article_parts(without_page_headers(amendments)) if fits(law, part) is False]
    if not others:
        return ""
    name = next(line.strip() for line in law.splitlines() if line.strip())
    return f"Passen die Texte zusammen? Das bisherige Gesetz heißt „{name}“, der Text enthält aber Änderungen des {', des '.join(dict.fromkeys(others))}."


# Inkrafttreten

DATE = rf"\b(\d{{1,2}})\.\s*({MONTHS})\s+(\d{{4}})"
STEPS = ("Artikel", "Nummer", "Buchstabe", "Doppelbuchstabe")
KEY = r"\b(?:\d+[a-z]?|[a-z]{1,2})\b"
PLACE = rf"\b(?P<unit>Artikel[ns]?|Nummern?|Buchstaben?|Doppelbuchstaben?)\s+(?P<keys>{KEY}(?:\s*(?:,|und|sowie|bis)\s*{KEY})*)"


class Force(NamedTuple):
    default: date | None  # None, wenn der Text es nicht hergibt
    special: dict  # {Pfad wie in Part: Datum}
    unread: list  # Sätze, die offen bleiben
    waiting: bool  # hängt vom Tag der Verkündung ab, der nicht bekannt ist

    def of(self, path):
        """Datum für einen Abschnitt, die genaueste Angabe zählt"""
        return next((self.special[path[:n]] for n in range(len(path), 0, -1) if path[:n] in self.special), self.default)

    @property
    def dates(self):
        return sorted({day for day in (self.default, *self.special.values()) if day})


def read_date(match):
    return date(int(match[3]), MONTHS.split("|").index(match[2]) + 1, int(match[1]))


def published_on(amendments):
    """Tag der Verkündung aus dem Kopf des Bundesgesetzblatts"""
    found = re.search(rf"ausgegeben zu \w+ am\s+{DATE}", amendments)
    return read_date(found) if found else None


def when(sentence, published):
    """(Datum, hängt von der Verkündung ab); ValueError, wenn der Satz keins nennt, das sich berechnen lässt"""
    exact = list(re.finditer(DATE, sentence))
    if len(exact) == 1:
        return read_date(exact[0]), False
    if not exact and re.search(r"\bam Tag(?:e)? nach (?:der|ihrer|seiner) Verkündung\b", sentence):
        return published and published + timedelta(days=1), True
    if not exact and (m := re.search(r"\bam ersten Tag des (?:auf die Verkündung folgenden|nächsten auf die Verkündung folgenden) (Kalendermonats|Monats|Quartals|Kalendervierteljahres)", sentence)):
        if not published:
            return None, True
        step = 1 if "onats" in m[1] else 3 - (published.month - 1) % 3
        month = published.month - 1 + step
        return date(published.year + month // 12, month % 12 + 1, 1), True
    raise ValueError(sentence)


def paths(sentence):
    """'Artikel 1 Nummer 2 und 3 Buchstabe a und Artikel 5' -> [('1', '2'), ('1', '3', 'a'), ('5',)]"""
    result, last = [], ()
    for m in re.finditer(PLACE, sentence):
        depth = next(n for n, name in reversed(list(enumerate(STEPS))) if m["unit"].startswith(name))
        base = last[:depth]
        if len(base) < depth:
            raise ValueError(sentence)
        if result and result[-1] == base:
            result.pop()  # „Nummer 3 Buchstabe a“ meint nicht die ganze Nummer 3.
        keys = []
        for word, key in re.findall(rf"(bis\s+)?({KEY})", m["keys"]):
            if word and keys[-1].isdigit() and key.isdigit():
                keys += map(str, range(int(keys[-1]) + 1, int(key)))
            elif word and len(keys[-1]) == len(key) == 1 and key.isalpha():
                keys += map(chr, range(ord(keys[-1]) + 1, ord(key)))
            elif word:
                raise ValueError(sentence)
            keys.append(key)
        result += [(*base, key) for key in keys]
        last = result[-1]
    return result


def in_force(amendments, published=None):
    """Liest die Vorschrift zum Inkrafttreten. None, wenn das Änderungsgesetz keine enthält."""
    published = published or published_on(amendments)  # steht in der Kopfzeile
    amendments = without_page_headers(amendments)
    changing = {text for _, text in split_articles(amendments)}
    rules = [part for part in article_parts(amendments) if part not in changing and re.search(r"\btr(?:itt|eten)\b.*\bin\s+Kraft\b", part, re.S)
             and re.match(r"\s*Artikel\s", part)]
    if not rules:
        return None
    default, special, unread, waiting = None, {}, [], False
    for rule in rules:
        body = "\n".join(line for line in rule.strip().splitlines()[1:] if not re.fullmatch(r"\s*(?:In|Außer)kraft[^.]*", line))
        for block in re.split(r"^(?=\s*\(\d+[a-z]?\)\s)", body, flags=re.M):
            flat = " ".join(block.split())
            for start, end in sentences(flat, 0, len(flat)) if flat else ():
                sentence = flat[start:end]
                if not re.search(r"\bin Kraft\b", sentence):
                    continue
                plain = re.sub(r"\bvorbehaltlich (?:de[rs] )(?:Abs[aä]tze?s?|S[aä]tze?s?)\s+\d[\d, undbis]*", "", sentence)
                try:
                    day, depends = when(plain, published)
                    places = paths(re.sub(DATE, "", plain))
                    whole = re.search(r"\b(?:[Dd]ieses Gesetz|[Dd]iese Verordnung|[Ii]m Übrigen)\b", plain)
                    if bool(places) == bool(whole):
                        raise ValueError(sentence)
                except ValueError:
                    unread.append(sentence)
                    continue
                waiting |= depends and not published
                if whole:
                    default = day
                else:
                    special |= dict.fromkeys(places, day)
    return Force(default, special, unread, waiting)


def as_of(amendments, force, day):
    """(Text der am Stichtag geltenden Abschnitte nach Inkrafttreten geordnet, noch nicht geltende Abschnitte). Ohne Datum gilt ein Abschnitt als in Kraft."""
    found = [(force.of(part.path), part) for part in parts(amendments, force.special)]
    later = [(start, part) for start, part in found if start and start > day]
    # Bleibt alles in einem Zug, bleibt auch der Text, wie er ist.
    if not later and len({start for start, _ in found}) < 2:
        return amendments, []
    active = sorted((pair for pair in found if pair not in later), key=lambda pair: pair[0] or date.min)
    return "".join(join([part for start, part in active if start == day_]) for day_ in dict.fromkeys(start for start, _ in active)), later


def german(day):
    return f"{day.day}. {MONTHS.split('|')[day.month - 1]} {day.year}"
