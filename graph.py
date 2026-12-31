

import re
from collections import Counter
from functools import partial

from langgraph.graph import END
from langgraph.graph import StateGraph, START
from langchain.output_parsers import OutputFixingParser, PydanticOutputParser
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from amendment import Part, parts
from lawtext import (
    ARTICLE, ENUM, KEY, TITLE, Unresolved, find, has_articles, insert, is_unit, label_order, missing_sentences, numbering_ok, order, paragraph_key, quote, renumber, replace, scope,
    sentences, siblings, slot, split_heading, split_law, subsections, unused_quotes, without_page_headers, without_placeholder,
)
from providers import llm

from typing import Literal, NamedTuple, TypedDict
from pydantic import BaseModel, Field

class Instruction(BaseModel):
    law: str = Field(description="Name des betroffenen Gesetzes")
    paragraph: str = Field(description="Nur der betroffene Paragraph (oder Artikel, Anlage), ohne Absatz. Beispiel: '§ 1'")
    selector: str = Field(default="", description="Stelle im Paragraphen, z.B. 'Absatz 1 Satz 2', 'nach Absatz 1 Satz 1', 'am Ende von Absatz 3'. Leer, wenn der ganze Paragraph gemeint ist.")
    operation: Literal["change", "drop", "insert"]
    oldvalue: str = Field(default="", description="Wörter, die ersetzt oder gestrichen werden oder nach denen eingefügt wird. Leer, wenn die ganze Stelle neu gefasst oder aufgehoben wird.")
    newvalue: str = Field(default="", description="Neuer Text im vollen Wortlaut")
    each: bool = Field(default=False, description="true nur, wenn das Änderungsgesetz hier 'jeweils' sagt")
    title: str = Field(default="", description="Neue Überschrift des Paragraphen, nur wenn das Änderungsgesetz sie nennt")


class Instructions(BaseModel):
    instructions: list[Instruction]


class Location(BaseModel):
    passages: list[str] = Field(description="Zeichengenaue Ausschnitte aus dem Text")
    before: bool = Field(default=False, description="Nur beim Einfügen: true, wenn vor statt nach dem Ausschnitt eingefügt wird")


OPERATIONS = {"change": "Ändern", "drop": "Streichen", "insert": "Einfügen"}


class LawSection(BaseModel):
    law: str = Field(description="Name des Gesetzes")
    identifier: str = Field(description="Paragraph, z.B. '§ 1'")
    title: str = Field(default="", description="Überschrift des Paragraphen")
    content: str = Field(description="Inhalt des Paragraphen")
    above: str = Field(default="", description="Gliederungsüberschrift davor, z.B. 'Abschnitt 2'")


def complete(message: AIMessage) -> AIMessage:
    """Bricht ab, statt mit einer abgeschnittenen Antwort weiterzurechnen."""
    if message.response_metadata.get("finish_reason") == "length":
        raise RuntimeError("Das Modell hat sein Ausgabelimit erreicht, die Antwort ist unvollständig.")
    return message


checked_llm = llm | complete

extract_template = """
Zerlege das folgende Änderungsgesetz in einzelne Änderungen, eine je Eintrag in "instructions", in der Reihenfolge des Textes.
Lass keine Änderung aus, kürze nichts und schreibe alle Texte zeichengenau ab.

So bildest du die Befehle ab:
- „In Satz 1 wird X durch Y ersetzt“: change, oldvalue X, newvalue Y. Werden mehrere Wörter ersetzt, ein Eintrag je Ersetzung.
- „In den Sätzen 1 und 2 wird jeweils X durch Y ersetzt“: ein Eintrag, each true, selector nennt beide Sätze. Betrifft es mehrere Absätze oder Paragraphen, ein Eintrag je Absatz.
- „Absatz 1 wird wie folgt gefasst: Y“: change, oldvalue leer, newvalue Y.
- „§ 47 wird wie folgt gefasst“: change, selector leer, oldvalue leer, Überschrift in title, übriger Text in newvalue.
- „Die Überschrift wird wie folgt gefasst“: change, nur title befüllen.
- „Das Wort X wird gestrichen“: drop, oldvalue X.
- „Satz 3 wird aufgehoben“: drop, selector "Absatz 1 Satz 3", oldvalue leer.
- „Nach dem Wort X wird Y eingefügt“: insert, oldvalue X, newvalue nur Y.
- „In dem neuen Satz 8 ...“: selector "Absatz 1 Satz 8". Übernimm Satznummern immer.
- „Nach Satz 1 wird folgender Satz eingefügt“: insert, selector "nach Absatz 1 Satz 1". Ebenso „Nach Nummer 1 ...“: selector "Absatz 1, nach Nummer 1".
- „In Nummer 2 wird der Punkt am Ende durch ein Komma ersetzt“: change, selector "Absatz 1 Nummer 2 am Ende", oldvalue ".", newvalue ",".
- „Vor Satz 1 wird folgender Satz eingefügt“: insert, selector "vor Absatz 1 Satz 1".
- „Dem Absatz 3 wird folgender Satz angefügt“: insert, selector "am Ende von Absatz 3".
- „Folgender Absatz 2 wird angefügt“: insert, selector "Absatz 2", newvalue beginnt mit "(2)".
- „Der Wortlaut wird Absatz 1“: insert, selector "am Anfang", newvalue "(1)".
- „Nach § 1 wird folgender § 1a eingefügt“: insert, paragraph "§ 1a", selector leer, Überschrift in title, übriger Text in newvalue.
- „Absatz 3 wird durch den folgenden Absatz 3 ersetzt: Y“ bedeutet „wird wie folgt gefasst“, „Nummer 1 wird gestrichen“ bedeutet „wird aufgehoben“.
- „§ 4 wird zu § 3“ oder „Der bisherige § 4 wird § 3“: change, paragraph "§ 4", selector leer, oldvalue "§ 4", newvalue "§ 3".
- „In der Angabe vor Nummer 1“ oder „Im Satzteil vor Nummer 1“: selector "Absatz 1 Satzteil vor Nummer 1".
- „Die bisherige Nummer 2 wird (zu) Nummer 3“: change, selector "Nummer 2", oldvalue "2.", newvalue "3.". Bei „Die bisherigen Absätze 2 und 3 werden die Absätze 3 und 4“ ein Eintrag je Absatz: oldvalue "(2)", newvalue "(3)", dann oldvalue "(3)", newvalue "(4)".

Nenne im selector immer auch den Absatz, wenn das Änderungsgesetz ihn an übergeordneter Stelle nennt.
Zählt das geänderte Gesetz Artikel statt Paragraphen (Grundgesetz), steht in paragraph der Artikel, z.B. "Artikel 5". Bei Anlagen steht dort z.B. "Anlage 1".

{format_instructions}

{input}
"""


instructions_parser = PydanticOutputParser(pydantic_object=Instructions)
extract_prompt = ChatPromptTemplate.from_template(extract_template).partial(
    format_instructions=instructions_parser.get_format_instructions()
)
extract_chain = extract_prompt | checked_llm | OutputFixingParser.from_llm(
    parser=instructions_parser, llm=checked_llm, max_retries=3
)

locate_template = """
Du bestimmst Fundstellen in einem Gesetzestext. Du änderst den Text nicht.
Eine Aufzählung gehört zu dem Satz, der sie einleitet. Abkürzungen wie "Abs." beenden keinen Satz.

Text:
{content}

Stelle: {selector}
Aufgabe: {task}

Schreibe jeden Ausschnitt in "passages" zeichengenau und zusammenhängend aus dem Text ab. Jeder muss dort genau einmal vorkommen.
{feedback}
{format_instructions}
"""

location_parser = PydanticOutputParser(pydantic_object=Location)
locate_chain = ChatPromptTemplate.from_template(locate_template).partial(
    format_instructions=location_parser.get_format_instructions()
) | checked_llm | OutputFixingParser.from_llm(parser=location_parser, llm=checked_llm, max_retries=2)


class Step(NamedTuple):
    """Ein Befehl und was beim Einarbeiten daraus wurde"""
    instruction: Instruction | None  # None: Text, den die Regeln nicht verstanden haben
    problems: tuple = ()
    part: str = ""  # Abschnitt des Änderungsgesetzes
    unread: str = ""  # der nicht verstandene Text
    accepted: bool = True
    origin: str = "Modell"  # oder "Regeln", "Hand"

    @property
    def open(self):
        return self.accepted and any(problem.startswith("Nicht eingearbeitet") for problem in self.problems)


class AmendmentParserState(TypedDict):
    text: str
    original: str
    amendments: str
    parts: list[Part]  # noch nicht gelesene Abschnitte
    part: str  # Name des zuletzt gelesenen
    instructions: list[Instruction]  # gelesen, aber noch nicht eingearbeitet
    done: list[Step]
    sections: list[LawSection]
    problems: list[str]
    found: dict  # vom Modell benannte Fundstellen, damit sich der Lauf ohne Modell wiederholen lässt


def reading_gaps(amendments, instructions):
    """Was beim Lesen offenbar verloren ging"""
    used = [text for i in instructions for text in (i.oldvalue, i.newvalue, f"{i.title} {i.newvalue}")]
    return [f"Übersehen, bitte prüfen: „{' '.join(q.split())[:100]}“ aus dem Änderungsgesetz gehört zu keiner Änderung."
            for q in unused_quotes(amendments, used)] + \
        [f"Bitte prüfen, nicht alle Sätze übernommen: {command}"
         for command in missing_sentences(amendments, [(i.selector, i.oldvalue) for i in instructions])]


def load_amendments(state: AmendmentParserState) -> AmendmentParserState:
    """Lässt das Modell den nächsten Abschnitt lesen."""
    part, *rest = state["parts"]
    instructions = extract_chain.invoke({"input": section_prompt(part)}).instructions
    return {**state, "parts": rest, "part": part.name, "instructions": instructions,
            "problems": state["problems"] + reading_gaps(part.text, instructions)}


def section_prompt(part):
    if not part.context:
        return part.text
    return f"Zusammenhang, nur zum Einordnen der Stellen, daraus keine Einträge bilden:\n{''.join(part.context).strip()}\n\nZu zerlegender Abschnitt:\n{part.text}"


def parse_original_law(state: AmendmentParserState) -> AmendmentParserState:
    original = state.get("original")
    sections = [
        LawSection(law=original.strip().split("\n")[0], identifier=identifier, title=title, content=content, above=above)
        for identifier, title, content, above in split_law(original)
    ]
    if not sections:
        raise ValueError("Im Gesetzestext wurde kein Paragraph und kein Artikel gefunden (Zeilen, die mit „§ 1“ oder „Artikel 1“ beginnen).")
    return {**state, "sections": sections}


def locate(content: str, inst: Instruction, start: int, end: int, task: str, check, found=None, ask=True):
    """Lässt das Modell die Stelle benennen. check macht daraus das Ergebnis oder wirft Unresolved. found merkt sich die Antworten, ohne ask zählen nur diese."""
    feedback, known = "", (content[start:end], inst.selector, task)
    if not ask and known not in (found or {}):
        raise Unresolved("Die Stelle ist ohne Sprachmodell nicht eindeutig")
    for attempt in range(2):
        answer = found[known] if not ask else locate_chain.invoke({
            "content": content[start:end], "selector": inst.selector or "ganzer Paragraph", "task": task, "feedback": feedback
        })
        try:
            spans = []
            for passage in answer.passages:
                hits = find(content[start:end], passage)
                if len(hits) != 1:
                    raise Unresolved(f"Ausschnitt kommt {len(hits)}-mal vor: {passage[:80]}")
                spans.append((start + hits[0][0], start + hits[0][1]))
            if not spans:
                raise Unresolved("Stelle nicht gefunden")
            result = check(spans, answer.before)
            if found is not None:
                found[known] = answer
            return result
        except Unresolved as e:
            error, feedback = e, f"Dein letzter Versuch war ungültig: {e}\n"
    raise error


def target_spans(content: str, inst: Instruction, locate=locate):
    """Stellen, die ersetzt oder gestrichen werden oder hinter denen eingefügt wird."""
    # „vor Nummer 1“ ist beim Ändern der Satzteil davor, nur beim Einfügen eine Stelle.
    selector = re.sub(r"\b(?<!Satzteil )(?<!Angabe )(?<!teil )(?<!Teil )(?=vor (?:Nummer|Buchstabe|Doppelbuchstabe)\b)", "Satzteil ", inst.selector)
    ranges, exact = scope(content, selector)
    start, end = ranges[0][0], ranges[-1][1]
    if exact and inst.oldvalue and re.search(r"\bEnde\b", inst.selector):
        last = find(content[start:end], inst.oldvalue)[-1:]
        if last and start + last[0][1] == end:
            return [(start + last[0][0], end)]
        if re.fullmatch("[.,;:]", inst.oldvalue):
            raise Unresolved(f"„{inst.oldvalue}“ steht nicht am Ende dieser Stelle")
    if inst.oldvalue:
        if not inst.selector and len(subsections(content)) > 1:
            raise Unresolved("Der Absatz ist nicht angegeben")
        hits = [(a + x, a + y) for a, b in ranges for x, y in find(content[a:b], inst.oldvalue)]
        if not hits:
            raise Unresolved(f"„{inst.oldvalue}“ steht nicht an dieser Stelle")
        if len(hits) == 1 or exact and inst.each:
            return hits

        def inside(spans, before):
            result = []
            for a, b in spans:
                hits = find(content[a:b], inst.oldvalue)
                if len(hits) != 1:
                    raise Unresolved(f"„{inst.oldvalue}“ kommt im Ausschnitt {len(hits)}-mal vor: {content[a:b][:80]}")
                result.append((a + hits[0][0], a + hits[0][1]))
            if len(set(result)) > 1 and not inst.each:
                raise Unresolved(f"„{inst.oldvalue}“ kommt hier mehrfach vor, gemeint ist nur eine Stelle")
            return result

        return locate(content, inst, start, end, f"„{inst.oldvalue}“ ist an dieser Stelle gemeint. Gib für jedes gemeinte Vorkommen einen eigenen kurzen Ausschnitt an, der „{inst.oldvalue}“ genau einmal enthält.", inside)

    if exact:
        return ranges

    def whole(spans, before):
        if len(spans) != 1 or not is_unit(content, *spans[0]):
            raise Unresolved("Der Ausschnitt muss genau die vollständige Stelle sein")
        return spans

    return locate(content, inst, start, end, "Gib genau diese Stelle vollständig als einen Ausschnitt an.", whole)


def change(content: str, inst: Instruction, locate=locate) -> str:
    if not inst.oldvalue and not inst.newvalue:
        if inst.title:
            return content
        raise Unresolved("Der neue Text fehlt")
    if not inst.oldvalue and not inst.selector:
        # Ein Paragraph mit nur einem gezählten Absatz kommt nicht vor, da fehlt im Befehl „Absatz 1“.
        if len(subsections(content)) > 1 and len(subsections(inst.newvalue)) == 1:
            raise Unresolved("Neu gefasst ist nur ein Absatz, der Befehl nennt aber den ganzen Paragraphen")
        return inst.newvalue
    if re.fullmatch(ENUM, inst.oldvalue) and re.fullmatch(ENUM, inst.newvalue):
        # Die letzte Nummer im Selector ist hier die umbenannte selbst, gesucht wird in der Einheit darüber.
        old, new = inst.oldvalue.strip("()."), inst.newvalue.strip("().")
        around = re.sub(r"\W*\b(?:Absatz|Nummer|(?:Doppelb|B)uchstabe)\s+(\w+)$", lambda m: "" if m[1] in (old, new) else m[0], inst.selector)
        absatz = re.match(r"Absatz\s+\d+[a-z]?", inst.selector)
        for place in dict.fromkeys(("",) if inst.oldvalue[0] == "(" else (around, absatz[0] if absatz else "")):
            spans, exact = scope(content, place)
            if exact and len(spans) == 1:
                return renumber(content, *spans[0], inst.oldvalue, inst.newvalue)
        raise Unresolved("Die Aufzählung ist nicht eindeutig")
    spans, new = target_spans(content, inst, locate), inst.newvalue
    if not inst.oldvalue and len(spans) > 1:
        # „Satz 1 und 2 wird wie folgt gefasst“: Der neue Wortlaut tritt einmal an die Stelle aller genannten Einheiten.
        if any(content[left[1]:right[0]].strip() for left, right in zip(spans, spans[1:])):
            raise Unresolved("Die neu gefassten Stellen stehen nicht hintereinander")
        spans = [(spans[0][0], spans[-1][1])]
    label = re.match(rf"{ENUM}\s", content[spans[0][0]:])
    if not inst.oldvalue and label and not re.match(ENUM, new):
        new = label[0] + new
    listed = re.match(rf"(?!\(){ENUM}\s", new)
    if not inst.oldvalue and listed and (not label or label[0][0] == "("):
        # Sonst ginge die Einleitung vor der Aufzählung verloren.
        raise Unresolved(f"Neu gefasst ist „{listed[0].strip()}“, der Befehl nennt aber eine größere Stelle")
    return replace(content, spans, new)


def drop(content: str, inst: Instruction, locate=locate) -> str:
    if not inst.oldvalue:
        if not inst.selector:
            return "(weggefallen)"
        if re.fullmatch(r"Abs[aä]tz\w*\s+\d+[a-z]?(?:\s*(?:,|und|bis)\s*\d+[a-z]?)*", inst.selector):
            for start, end in sorted(target_spans(content, inst, locate), reverse=True):
                label = re.match(r"\(\d+[a-z]?\)", content[start:])
                if not label:
                    raise Unresolved("Der Paragraph hat keine Absätze")
                content = replace(content, [(start, end)], f"{label[0]} (weggefallen)")
            return content
    return replace(content, target_spans(content, inst, locate), "")


def insert_text(content: str, inst: Instruction, locate=locate) -> str:
    new = inst.newvalue
    if not new:
        raise Unresolved("Der einzufügende Text fehlt")
    if re.fullmatch(r"\(\d+[a-z]?\)", new):
        return f"{new} {content}"
    number = re.match(r"\((\d+[a-z]?)\)\s", new)
    if number:
        parts = subsections(content)
        after = re.search(r"\bnach Absatz\s+(\d+[a-z]?)$", inst.selector)
        position = slot(parts, number[1], after and after[1])
        return without_placeholder(insert(content, position or (0 if parts else len(content)), new), f"({number[1]})")
    if inst.oldvalue:
        for _, end in sorted(target_spans(content, inst, locate), reverse=True):
            content = insert(content, end, new)
        return content
    in_front = re.match(r"vor\s", inst.selector, re.I)
    ranges, exact = scope(content, inst.selector[in_front.end():] if in_front else inst.selector)
    if exact and in_front:
        return insert(content, ranges[0][0], new)
    named = re.search(r"(?:Nummer|[Bb]uchstabe)\s+(\w+)$", inst.selector)
    if exact and named and re.match(rf"{ENUM}\s", new) and label_order(re.match(ENUM, new)[0]) > label_order(named[1]) \
            or exact and re.search(r"\bnach\b", inst.selector) and named:
        if not re.match(rf"{ENUM}\s", new):
            raise Unresolved("Die Nummer fehlt im neuen Text")
        units = siblings(content, ranges[-1][0])
        label = re.match(ENUM, new)[0]
        content = insert(content, slot(units, label, units[0][0]), new)
        return without_placeholder(content, label, units[0][1], siblings(content, units[0][1])[-1][2])
    if exact:
        if not re.search(r"\bSatz|\bEnde\b", inst.selector):
            raise Unresolved("Die genaue Einfügestelle fehlt")
        if not inst.each and re.search(r"^\(", content[ranges[0][1]:ranges[-1][0]], re.M):
            raise Unresolved("Der Befehl nennt mehrere Absätze, aber nicht „jeweils“")
        for span in reversed(ranges if inst.each else ranges[-1:]):
            last = sentences(content, *span)[-1]
            content = insert(content, last[1], new, after_list="\n" in content[slice(*last)])
        return content

    def position(spans, before):
        if len(spans) != 1:
            raise Unresolved("Es muss genau ein Ausschnitt sein")
        return insert(content, spans[0][0] if before else spans[0][1], new)

    return locate(content, inst, ranges[0][0], ranges[-1][1], f"Dort wird „{new}“ eingefügt. Gib als einen Ausschnitt die letzten fünf bis zehn Wörter unmittelbar vor der Einfügestelle an, samt Satzzeichen.", position)


FORMS = {"Absatz": "({})", "Nummer": "{}.", "Buchstabe": "{})", "Doppelbuchstabe": "{})"}


def place_not_words(operation, texts, amendments, content):
    """„Nummer 1 wird gestrichen“ nennt eine Stelle. Manche Modelle melden sie als Wörter, die im Text stehen sollen."""
    names = "|".join(FORMS)
    old, new, selector = (texts[field] for field in ("oldvalue", "newvalue", "selector"))
    before, after = (re.fullmatch(rf"(?:({names})\s+|\(?)({KEY})[.)]?", text) for text in (old, new))
    if not before or operation == "insert" or operation == "change" and not after:
        return {}
    if f"„{old}“" in amendments:
        # Zitierte Wörter sind wirklich gemeint, wenn sie an der Stelle auch stehen.
        try:
            ranges, _ = scope(content, selector)
        except Unresolved:
            return {}
        if any(find(content[a:b], old) for a, b in ranges):
            return {}
    last = re.search(rf"\b({names})\s+({KEY})$", selector)
    named = last and last[2] in (before[2], after and after[2]) and last[1]
    starts = lambda name: re.search(rf"^{re.escape(FORMS[name].format(before[2]))}\s", content, re.M)
    if named and old == f"({before[2]})" and old[1].isdigit() and starts("Absatz") and not starts(named):
        named = "Absatz"  # „(2)“ mit der Stelle „Nummer 2“, aber es gibt nur den Absatz.
    unit = before[1] or operation == "change" and named
    if not unit:
        # Nur „17f“: Die Schreibweise am Zeilenanfang zeigt, was gemeint ist.
        found = {name for name, form in FORMS.items() if re.search(rf"^{re.escape(form.format(before[2]))}\s", content, re.M)
                 and (name != "Buchstabe" or len(before[2]) == 1) and (name != "Doppelbuchstabe" or len(before[2]) == 2)}
        if operation == "drop" and named:
            found.add(named)
        if len(found) > 1:
            raise Unresolved(f"„{old}“ kann mehrere Stellen meinen")
        if not found:
            return {}
        unit, = found
    if operation == "drop":
        place = f"{unit} {before[2]}"
        return {"oldvalue": "", "selector": selector if selector.endswith(place) else f"{selector} {place}".strip()}
    return {"oldvalue": FORMS[unit].format(before[2]), "newvalue": FORMS[unit].format(after[2])}


def process(state: AmendmentParserState, edit, literal=True) -> AmendmentParserState:
    """Arbeitet die nächste Änderung ein. Was nicht eindeutig geht, bleibt unverändert und kommt in problems. literal: Neuer Text muss im Änderungsgesetz stehen."""
    inst, *rest = state.get("instructions")
    sections, problems, read = list(state.get("sections")), [], inst
    # Neue Paragraphen heißen wie die vorhandenen: „§ 5a“, „Art 5a“
    articles, prefix = has_articles(sections), re.match(r"\D*", sections[0].identifier)[0]
    sign = ARTICLE if articles else "§"
    name = f"{OPERATIONS[inst.operation]} {inst.paragraph} {inst.selector}".strip()

    # Manche Modelle übernehmen die Anführungszeichen um das Zitat.
    texts = {field: re.sub(r"^„(.*)“[.,]?$", r"\1", getattr(inst, field).strip(), flags=re.S)
             for field in ("newvalue", "oldvalue", "title", "selector")}
    # Manche schreiben „§ 16 Absatz 1“ ins Feld für den Paragraphen, dann gehört der Absatz zur Stelle.
    absatz = re.match(rf"\s*{sign}\s*\d+[a-z]?\s+(Absatz\s+\d+[a-z]?.*)", inst.paragraph)
    if absatz and "Absatz" not in texts["selector"]:
        texts["selector"] = f"{absatz[1].strip()} {texts['selector']}".strip()
    # Oder die Wörter, nach denen eingefügt wird, stehen mit in der Stelle.
    words = inst.operation == "insert" and re.fullmatch(r"(.*?),?\s*nach (?:dem Wort|den Wörtern|der Angabe|den Angaben) „([^“]+)“", texts["selector"])
    if words and texts["oldvalue"] in ("", words[2]):
        texts["selector"], texts["oldvalue"] = words.groups()
    content = next((s.content for s in sections if paragraph_key(s.identifier) == paragraph_key(inst.paragraph)), "")
    unclear = None
    try:
        texts |= place_not_words(inst.operation, texts, state.get("amendments"), content)
    except Unresolved as e:
        unclear = e
    if articles and "§" in inst.paragraph + texts["selector"]:
        # „Artikel 229 § 5“ im Einführungsgesetz zum BGB: Der Absatz 1 davon ist nicht der erste des Artikels.
        unclear = Unresolved("Paragraphen innerhalb eines Artikels lassen sich nicht ansteuern")
    heading = None
    if inst.operation == "insert":
        # "nach Satz 1" mit "Satz 1" als oldvalue meint die Stelle, nicht die Wörter. Zitierte Wörter stehen in Anführungszeichen.
        quoted = f"„{texts['oldvalue']}“" in state.get("amendments")
        if texts["oldvalue"] in texts["selector"] and (not quoted or re.match(r"(?:nach|vor)\s", texts["selector"], re.I)):
            texts["oldvalue"] = ""
        # „Nach § 1 wird folgender § 1a eingefügt“: Es zählt der Paragraph, der den neuen Text überschreibt.
        heading = re.match(rf"{sign}\s*\d+[a-z]?(?=\s*\n|[ \t]+{TITLE}\n)", texts["newvalue"]) or re.match(rf"{sign}\s*\d+[a-z]?\b", texts["title"])
        if heading:
            inst = inst.model_copy(update={"paragraph": heading[0]})
            texts["selector"] = texts["oldvalue"] = ""
    key = paragraph_key(inst.paragraph)
    whole = inst.operation == "insert" and not texts["selector"] and not texts["oldvalue"] and bool(texts["title"] or heading)
    # „§ 4 wird zu § 3“. „In § 4 wird die Angabe „§ 4“ durch die Angabe „§ 3“ ersetzt“ steht dagegen in Anführungszeichen.
    target = re.fullmatch(rf"{sign}\s*(\d+[a-z]?)", texts["newvalue"] or texts["title"])
    renamed = target and inst.operation == "change" and not texts["selector"] and target[1] != key \
        and texts["oldvalue"] in ("", inst.paragraph.strip()) and f"„{texts['newvalue'] or texts['title']}“" not in state.get("amendments")
    if not texts["selector"] and not texts["oldvalue"]:
        texts["title"], texts["newvalue"] = split_heading(key, texts["title"], texts["newvalue"])
    for field in ("newvalue", "title"):
        # Nummern wie "(1)" oder "3." und Satzzeichen ("durch ein Komma") ergeben sich aus dem Befehl, nicht aus einem Zitat.
        if texts[field] and not re.fullmatch(rf"{ENUM}|[.,;:]", texts[field]):
            wording = quote(state.get("amendments"), texts[field])
            if not wording and literal:
                problems.append(f"Bitte prüfen, {name}: Der neue Text steht so nicht wörtlich im Änderungsgesetz.")
            # Zitate im Zitat stehen im Änderungsgesetz in halben Anführungszeichen.
            texts[field] = re.sub("‚([^‚‘]*)‘", r"„\1“", wording or texts[field])
    texts["oldvalue"] = re.sub("‚([^‚‘]*)‘", r"„\1“", texts["oldvalue"])
    inst = inst.model_copy(update=texts)

    # Ein neuer Paragraph kann eine Nummer bekommen, die der bisherige erst danach abgibt. Umnummeriert wird darum der letzte.
    places = {paragraph_key(s.identifier): i for i, s in enumerate(sections)} if renamed else \
        {paragraph_key(s.identifier): i for i, s in reversed(list(enumerate(sections)))}
    index = places.get(key)
    empty = lambda section: section.content.strip() in ("", "(weggefallen)")
    try:
        if unclear:
            raise unclear
        if renamed and index is not None:
            sections[index] = sections[index].model_copy(update={"identifier": f"{prefix}{target[1]}"})
            sections = [s for i, s in enumerate(sections) if i == index or paragraph_key(s.identifier) != target[1] or not empty(s)]
        elif whole and index is not None and inst.newvalue:
            new = sections[index].model_copy(update={"title": inst.title, "content": inst.newvalue})
            sections[index:index + empty(sections[index])] = [new]
        elif index is not None and "Überschrift" in inst.selector:
            if not inst.oldvalue and inst.operation != "change":
                raise Unresolved("Die Stelle in der Überschrift fehlt")
            title = edit(sections[index].title, inst.model_copy(update={"selector": ""})) if inst.oldvalue else inst.title or inst.newvalue
            sections[index] = sections[index].model_copy(update={"title": title})
        elif index is not None:
            section = sections[index]
            repealed = inst.operation == "drop" and not inst.selector and not inst.oldvalue
            sections[index] = section.model_copy(update={
                "content": edit(section.content, inst),
                "title": "" if repealed else inst.title or section.title,
            })
        elif inst.operation == "insert" and re.fullmatch(r"\d+[a-z]?", key) and not inst.selector and inst.newvalue:
            index = sum(order(paragraph_key(s.identifier)) < order(key) for s in sections)
            sections.insert(index, LawSection(law=sections[0].law, identifier=f"{prefix}{key}", title=inst.title, content=inst.newvalue))
        else:
            raise Unresolved("Den Paragraphen gibt es im Gesetzestext nicht")
    except Unresolved as e:
        problems.append(f"Nicht eingearbeitet, {name}: {e}")
    return {"sections": sections, "instructions": rest, "problems": [*(state.get("problems") or []), *problems],
            "done": [*(state.get("done") or []), Step(read, tuple(problems), state.get("part") or "")]}

EDITS = {"change": change, "drop": drop, "insert": insert_text}


def finish(state, second=True, decided=()):
    """Prüfungen am fertigen Text. second: mit Gegenprobe, decided: Paragraphen, über die schon ein Mensch entschieden hat"""
    sections, before = state["sections"], {paragraph_key(i): c for i, _, c, _ in split_law(state["original"])}
    problems = [f"Bitte prüfen, {s.identifier}: Die Absätze oder Nummern sind nicht fortlaufend nummeriert, vermutlich fehlt eine Änderung."
                for s in sections if not numbering_ok(s.content) and numbering_ok(before.get(paragraph_key(s.identifier), ""))]
    count = Counter(s.identifier for s in sections)
    problems += [f"Bitte prüfen, {name}: Den Paragraphen gibt es jetzt doppelt, vermutlich fehlt eine Umnummerierung." for name in count if count[name] > 1]
    if second:
        problems += cross_check(state, decided)
    return {**state, "problems": state["problems"] + problems}


def cross_check(state, decided=()):
    """Die Regeln lesen dasselbe Änderungsgesetz ohne Sprachmodell. Was sie anders ändern, wird zum Hinweis, der Text bleibt."""
    import rules  # rules.py baut auf diesem Modul auf

    try:
        return rules.objections(state["original"], state["amendments"], state["sections"], decided)
    except Exception as e:
        # Der Lauf mit dem Sprachmodell ist bezahlt und fertig, die Gegenprobe darf ihn nicht verwerfen.
        return [f"Die Gegenprobe mit festen Regeln ist ausgefallen ({type(e).__name__}: {e})."]


def replay(original, amendments, steps, found=None, notes=(), second=False):
    """Arbeitet die angenommenen Befehle von vorn ein, ohne Sprachmodell. found: was es im ersten Lauf an Fundstellen benannt hat"""
    state = parse_original_law({"original": original, "amendments": amendments, "problems": [], "done": []})
    look = partial(locate, found=found or {}, ask=False)
    done, decided = [], set()
    for step in steps:
        if not step.accepted or step.origin == "Hand":
            decided.add(paragraph_key(step.instruction.paragraph) if step.instruction else "")
        if not step.accepted:
            done.append(step._replace(problems=()))
        elif step.instruction is None:
            done.append(step._replace(problems=(f"Nicht eingearbeitet, {step.unread}",)))
        else:
            before = {paragraph_key(s.identifier) for s in state["sections"]}
            try:
                state |= process({**state, "instructions": [step.instruction], "done": []},
                                 lambda content, inst: EDITS[inst.operation](content, inst, look), literal=step.origin == "Modell")
            except Exception:
                if step.origin != "Hand":
                    raise
                # Eingaben von Hand folgen keinem Muster, eine unmögliche darf nicht das ganze Ergebnis kosten.
                done.append(step._replace(problems=("Nicht eingearbeitet, die Angaben passen nicht zusammen.",)))
                continue
            if step.origin == "Hand":
                decided |= {paragraph_key(s.identifier) for s in state["sections"]} - before
            done.append(step._replace(problems=state["done"][0].problems))
    gaps = reading_gaps(amendments, [step.instruction for step in steps if step.instruction]) if notes else ()
    return finish({**state, "done": done, "problems": [note for note in notes if note in gaps] + [p for step in done for p in step.problems]}, second, decided)


# Ablauf

def init(state: AmendmentParserState) -> AmendmentParserState:
    """Ein abgebrochener Lauf bringt seinen Stand mit und macht dort weiter."""
    if state.get("sections"):
        return {**state}
    amendments = without_page_headers(state["amendments"])
    return {**state, "amendments": amendments, "parts": parts(amendments), "part": "", "instructions": [], "done": [], "problems": [], "found": {}}

def load_original(state: AmendmentParserState) -> AmendmentParserState:
    return state if state.get("sections") else parse_original_law(state)

def editing(edit):
    def node(state: AmendmentParserState) -> AmendmentParserState:
        found = dict(state["found"])
        return {**process(state, lambda content, inst: edit(content, inst, partial(locate, found=found))), "found": found}
    return node

def router(state: AmendmentParserState) -> AmendmentParserState:
    return {**state}

def route(state: AmendmentParserState) -> Literal["change", "drop", "insert"]:
    return state["instructions"][0].operation

def instruction_end(state: AmendmentParserState) -> AmendmentParserState:
    return {**state}

def following(state: AmendmentParserState) -> Literal["Instruction", "Section", "Empty"]:
    return "Instruction" if state["instructions"] else "Section" if state["parts"] else "Empty"


workflow = StateGraph(AmendmentParserState)
workflow.add_node("init", init)
workflow.add_node("load_original", load_original)
workflow.add_node("load_instructions", load_amendments)
workflow.add_node("router", router)
for operation, edit in EDITS.items():
    workflow.add_node(operation, editing(edit))
    workflow.add_edge(operation, "instruction_end")
workflow.add_node("instruction_end", instruction_end)
workflow.add_node("finish", lambda state: finish(state))

workflow.add_edge(START, "init")
workflow.add_edge("init", "load_original")
for node in ("load_original", "load_instructions", "instruction_end"):
    # Erst alle Befehle eines Abschnitts einarbeiten, dann den nächsten lesen.
    workflow.add_conditional_edges(node, following, {"Instruction": "router", "Section": "load_instructions", "Empty": "finish"})
workflow.add_conditional_edges("router", route, {operation: operation for operation in EDITS})
workflow.add_edge("finish", END)


app = workflow.compile()

if __name__ == "__main__":
    # Zeichnet das Workflow-Diagramm für die README neu (braucht Internet).
    drawing = app.get_graph()
    # LangGraph zeichnet bei Schleifen zusätzlich Kanten zum Ende, die es nicht gibt.
    drawing.edges = [edge for edge in drawing.edges if edge.target != END or edge.source == "finish"]
    with open("graph.png", "wb") as file:
        file.write(drawing.draw_mermaid_png())
