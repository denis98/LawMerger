

from dotenv import load_dotenv
import os
import re

from langgraph.graph import END
from langgraph.graph import StateGraph, START
from langchain.output_parsers import OutputFixingParser, PydanticOutputParser
from langchain_groq import ChatGroq
from langchain_community.chat_models.deepinfra import ChatDeepInfra
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import ConfigurableField

from lawtext import (
    ENUM, Unresolved, find, insert, is_unit, missing_sentences, numbering_ok, order, paragraph_key, quote, renumber, replace, scope,
    sentences, split_heading, split_law, subsections, unused_quotes, without_page_headers,
)

load_dotenv(override=True)

from typing import TypedDict, Literal
from pydantic import BaseModel, Field

class Instruction(BaseModel):
    law: str = Field(description="Name des betroffenen Gesetzes")
    paragraph: str = Field(description="Nur der betroffene Paragraph, ohne Absatz. Beispiel: '§ 1'")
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


# Auswahl in der App: Anzeigename -> "anbieter/modell-id". Neues Modell = neue Zeile, das erste ist vorausgewählt.
MODELS = {
    "Qwen 3.8 27B (Groq)": "groq/qwen/qwen3.8-27b",
    "Llama 4 Scout (DeepInfra)": "deepinfra/meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "Llama 3.3 70B (DeepInfra)": "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "Gemma 3 27B (DeepInfra)": "deepinfra/google/gemma-3-27b-it",
    "GPT-OSS 120B (Groq)": "groq/openai/gpt-oss-120b",
    "GPT-OSS 20B (Groq)": "groq/openai/gpt-oss-20b",
    "Qwen 3.6 27B (Groq)": "groq/qwen/qwen3.6-27b",
}
API_KEYS = {"deepinfra": "DEEPINFRA_API_TOKEN", "groq": "GROQ_API_KEY"}


def model_config(model_id: str) -> dict:
    """LangGraph-Config, mit der ein Lauf das Modell "anbieter/modell-id" benutzt."""
    provider, _, model = model_id.strip().partition("/")
    if provider not in API_KEYS or not model:
        raise ValueError(f"'{model_id}' ist ungültig. Erwartet: anbieter/modell-id, Anbieter: {', '.join(API_KEYS)}")
    if not os.environ.get(API_KEYS[provider]):
        raise ValueError(f"Für {provider} fehlt {API_KEYS[provider]} in der .env")
    return {"recursion_limit": 1000, "configurable": {"provider": provider, "model": model}}


# Anbieter und Modell kommen pro Lauf aus der Config, damit parallele Sitzungen sich nicht beeinflussen.
model_field = ConfigurableField(id="model")
llm = ChatDeepInfra(
    model_name="meta-llama/Llama-4-Scout-17B-16E-Instruct", max_tokens=100000, temperature=0
).configurable_fields(model_name=model_field).configurable_alternatives(
    ConfigurableField(id="provider"),
    default_key="deepinfra",
    # shortcut: 16384 ist das Ausgabelimit der Qwen-Modelle bei Groq, höher setzen, falls lange Gesetze abgeschnitten werden.
    groq=lambda: ChatGroq(
        model_name="openai/gpt-oss-120b", max_tokens=16384, temperature=0
    ).configurable_fields(model_name=model_field),
)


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
- „Die bisherige Nummer 2 wird Nummer 3“: change, selector "Nummer 2", oldvalue "2.", newvalue "3.". Bei „Die bisherigen Absätze 2 und 3 werden die Absätze 3 und 4“ ein Eintrag je Absatz: oldvalue "(2)", newvalue "(3)", dann oldvalue "(3)", newvalue "(4)".

Nenne im selector immer auch den Absatz, wenn das Änderungsgesetz ihn an übergeordneter Stelle nennt.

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


class AmendmentParserState(TypedDict):
    text: str
    original: str
    amendments: str
    instructions: list[Instruction]
    sections: list[LawSection]
    problems: list[str]



def load_amendments(state: AmendmentParserState) -> AmendmentParserState:
    amendments = without_page_headers(state.get("amendments"))
    instructions = extract_chain.invoke({"input": amendments}).instructions
    used = [text for i in instructions for text in (i.oldvalue, i.newvalue, i.title)]
    problems = [f"Übersehen, bitte prüfen: „{' '.join(q.split())[:100]}“ aus dem Änderungsgesetz gehört zu keiner Änderung."
                for q in unused_quotes(amendments, used)]
    problems += [f"Bitte prüfen, nicht alle Sätze übernommen: {command}"
                 for command in missing_sentences(amendments, [(i.selector, i.oldvalue) for i in instructions])]
    return {**state, "amendments": amendments, "instructions": instructions, "problems": problems}


def parse_original_law(state: AmendmentParserState) -> AmendmentParserState:
    original = state.get("original")
    sections = [
        LawSection(law=original.strip().split("\n")[0], identifier=identifier, title=title, content=content, above=above)
        for identifier, title, content, above in split_law(original)
    ]
    if not sections:
        raise ValueError("Im Gesetzestext wurde kein Paragraph gefunden (Zeilen, die mit '§ 1' beginnen).")
    return {**state, "sections": sections}


def locate(content: str, inst: Instruction, start: int, end: int, task: str, check):
    """Lässt das Modell die Stelle benennen. check macht daraus das Ergebnis oder wirft Unresolved."""
    feedback = ""
    for attempt in range(2):
        found = locate_chain.invoke({
            "content": content[start:end], "selector": inst.selector or "ganzer Paragraph", "task": task, "feedback": feedback
        })
        try:
            spans = []
            for passage in found.passages:
                hits = find(content[start:end], passage)
                if len(hits) != 1:
                    raise Unresolved(f"Ausschnitt kommt {len(hits)}-mal vor: {passage[:80]}")
                spans.append((start + hits[0][0], start + hits[0][1]))
            if not spans:
                raise Unresolved("Stelle nicht gefunden")
            return check(spans, found.before)
        except Unresolved as e:
            error, feedback = e, f"Dein letzter Versuch war ungültig: {e}\n"
    raise error


def target_spans(content: str, inst: Instruction, locate=locate):
    """Stellen, die ersetzt oder gestrichen werden oder hinter denen eingefügt wird."""
    ranges, exact = scope(content, inst.selector)
    start, end = ranges[0][0], ranges[-1][1]
    if exact and re.fullmatch("[.,;:]", inst.oldvalue) and re.search(r"\bEnde\b", inst.selector):
        if content[end - 1] != inst.oldvalue:
            raise Unresolved(f"„{inst.oldvalue}“ steht nicht am Ende dieser Stelle")
        return [(end - 1, end)]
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
        # Die Nummer im Selector ist hier die bisherige, gesucht wird nur im Absatz.
        absatz = re.match(r"Absatz\s+\d+[a-z]?", inst.selector) if not inst.oldvalue.startswith("(") else None
        (span,), _ = scope(content, absatz[0] if absatz else "")
        return renumber(content, *span, inst.oldvalue, inst.newvalue)
    spans, new = target_spans(content, inst, locate), inst.newvalue
    label = re.match(rf"{ENUM}\s", content[spans[0][0]:])
    if not inst.oldvalue and label and not re.match(ENUM, new):
        new = label[0] + new
    return replace(content, spans, new)


def drop(content: str, inst: Instruction, locate=locate) -> str:
    if not inst.oldvalue:
        if not inst.selector:
            return "(weggefallen)"
        absatz = re.fullmatch(r"Absatz\s+(\d+[a-z]?)", inst.selector)
        if absatz:
            return replace(content, target_spans(content, inst, locate), f"({absatz[1]}) (weggefallen)")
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
        previous = [end for key, _, end in parts if after and key == after[1]][:1] or \
                   [end for key, _, end in parts if order(key) < order(number[1])]
        return insert(content, max(previous) if previous else 0 if parts else len(content), new)
    if inst.oldvalue:
        for _, end in sorted(target_spans(content, inst, locate), reverse=True):
            content = insert(content, end, new)
        return content
    in_front = re.match(r"vor\s", inst.selector, re.I)
    ranges, exact = scope(content, inst.selector[in_front.end():] if in_front else inst.selector)
    if exact and in_front:
        return insert(content, ranges[0][0], new)
    if exact and re.search(r"\bnach\b.*(?:Nummer|[Bb]uchstabe)\s+\w+$", inst.selector):
        if not re.match(rf"{ENUM}\s", new):
            raise Unresolved("Die Nummer fehlt im neuen Text")
        return insert(content, ranges[0][1], new)
    if exact:
        if not re.search(r"\bSatz|\bEnde\b", inst.selector):
            raise Unresolved("Die genaue Einfügestelle fehlt")
        last = sentences(content, *ranges[-1])[-1]
        return insert(content, last[1], new, after_list="\n" in content[slice(*last)])

    def position(spans, before):
        if len(spans) != 1:
            raise Unresolved("Es muss genau ein Ausschnitt sein")
        return insert(content, spans[0][0] if before else spans[0][1], new)

    return locate(content, inst, ranges[0][0], ranges[-1][1], f"Dort wird „{new}“ eingefügt. Gib als einen Ausschnitt die letzten fünf bis zehn Wörter unmittelbar vor der Einfügestelle an, samt Satzzeichen.", position)


def process(state: AmendmentParserState, edit) -> AmendmentParserState:
    """Arbeitet die nächste Änderung ein. Was nicht eindeutig geht, bleibt unverändert und kommt in problems."""
    inst, *rest = state.get("instructions")
    sections, problems = list(state.get("sections")), list(state.get("problems") or [])
    name = f"{OPERATIONS[inst.operation]} {inst.paragraph} {inst.selector}".strip()

    # Manche Modelle übernehmen die Anführungszeichen um das Zitat.
    texts = {field: re.sub(r"^„(.*)“[.,]?$", r"\1", getattr(inst, field).strip(), flags=re.S)
             for field in ("newvalue", "oldvalue", "title", "selector")}
    # Manche schreiben „§ 16 Absatz 1“ ins Feld für den Paragraphen, dann gehört der Absatz zur Stelle.
    absatz = re.match(r"\s*§\s*\d+[a-z]?\s+(Absatz\s+\d+[a-z]?.*)", inst.paragraph)
    if absatz and "Absatz" not in texts["selector"]:
        texts["selector"] = f"{absatz[1].strip()} {texts['selector']}".strip()
    if inst.operation == "insert":
        # "nach Satz 1" mit "Satz 1" als oldvalue meint die Stelle, nicht die Wörter. Zitierte Wörter stehen in Anführungszeichen.
        quoted = f"„{texts['oldvalue']}“" in state.get("amendments")
        if texts["oldvalue"] in texts["selector"] and (not quoted or re.match(r"(?:nach|vor)\s", texts["selector"], re.I)):
            texts["oldvalue"] = ""
        # „Nach § 1 wird folgender § 1a eingefügt“: Es zählt der Paragraph, der den neuen Text überschreibt.
        heading = re.match(r"§\s*\d+[a-z]?(?=\s*\n)", texts["newvalue"]) or re.match(r"§\s*\d+[a-z]?\b", texts["title"])
        if heading:
            inst = inst.model_copy(update={"paragraph": heading[0]})
            texts["selector"] = texts["oldvalue"] = ""
    key = paragraph_key(inst.paragraph)
    if not texts["selector"] and not texts["oldvalue"]:
        texts["title"], texts["newvalue"] = split_heading(key, texts["title"], texts["newvalue"])
    for field in ("newvalue", "title"):
        # Nummern wie "(1)" oder "3." und Satzzeichen ("durch ein Komma") ergeben sich aus dem Befehl, nicht aus einem Zitat.
        if texts[field] and not re.fullmatch(rf"{ENUM}|[.,;:]", texts[field]):
            wording = quote(state.get("amendments"), texts[field])
            if not wording:
                problems.append(f"Bitte prüfen, {name}: Der neue Text steht so nicht wörtlich im Änderungsgesetz.")
            # Zitate im Zitat stehen im Änderungsgesetz in halben Anführungszeichen.
            texts[field] = re.sub("‚([^‚‘]*)‘", r"„\1“", wording or texts[field])
    texts["oldvalue"] = re.sub("‚([^‚‘]*)‘", r"„\1“", texts["oldvalue"])
    inst = inst.model_copy(update=texts)

    index = next((i for i, s in enumerate(sections) if paragraph_key(s.identifier) == key), None)
    try:
        if index is not None:
            section = sections[index]
            repealed = inst.operation == "drop" and not inst.selector and not inst.oldvalue
            sections[index] = section.model_copy(update={
                "content": edit(section.content, inst),
                "title": "" if repealed else inst.title or section.title,
            })
        elif inst.operation == "insert" and re.fullmatch(r"\d+[a-z]?", key) and not inst.selector and inst.newvalue:
            index = sum(order(paragraph_key(s.identifier)) < order(key) for s in sections)
            sections.insert(index, LawSection(law=sections[0].law, identifier=f"§ {key}", title=inst.title, content=inst.newvalue))
        else:
            raise Unresolved("Den Paragraphen gibt es im Gesetzestext nicht")
    except Unresolved as e:
        problems.append(f"Nicht eingearbeitet, {name}: {e}")
    if not rest:
        problems += [f"Bitte prüfen, {s.identifier}: Die Absätze sind nicht fortlaufend nummeriert, vermutlich fehlt eine Änderung."
                     for s in sections if not numbering_ok(s.content)]
    return {"sections": sections, "instructions": rest, "problems": problems}

def change_passage(state: AmendmentParserState) -> AmendmentParserState:
    return process(state, change)

def drop_passage(state: AmendmentParserState) -> AmendmentParserState:
    return process(state, drop)

def insert_passage(state: AmendmentParserState) -> AmendmentParserState:
    return process(state, insert_text)

def router(state: AmendmentParserState) -> AmendmentParserState:
    return {**state}

def route(state: AmendmentParserState) -> Literal["change", "drop", "insert", END]:
    return state.get("instructions")[0].operation

def empty(state: AmendmentParserState) -> Literal["Empty", "Not Empty"]:
    if len(state.get("instructions", [])) == 0:
        return "Empty"
    return "Not Empty"

def instruction_end(state: AmendmentParserState) -> AmendmentParserState:
    return {**state}

def init(state: AmendmentParserState) -> AmendmentParserState:
    return {**state}


workflow = StateGraph(AmendmentParserState)
workflow.add_node("init", init)
workflow.add_node("load_instructions", load_amendments)
workflow.add_node("load_original", parse_original_law)
workflow.add_node("router", router)
workflow.add_node("change", change_passage)
workflow.add_node("drop", drop_passage)
workflow.add_node("insert", insert_passage)
workflow.add_node("instruction_end", instruction_end)

workflow.add_edge(START, "init")
workflow.add_edge("init", "load_instructions")
workflow.add_edge("load_original", "router")

workflow.add_conditional_edges("load_instructions", empty, {
    "Empty": END,
    "Not Empty": 'load_original'
})

workflow.add_conditional_edges("router", route, {
    "change": "change",
    "drop": "drop",
    "insert": "insert",
})

workflow.add_edge("change", "instruction_end")
workflow.add_edge("drop", "instruction_end")
workflow.add_edge("insert", "instruction_end")

workflow.add_conditional_edges("instruction_end", empty, {
    "Empty": END,
    "Not Empty": "router"
})


app = workflow.compile()

if __name__ == "__main__":
    # Zeichnet das Workflow-Diagramm für die README neu (braucht Internet).
    with open("graph.png", "wb") as file:
        file.write(app.get_graph().draw_mermaid_png())
