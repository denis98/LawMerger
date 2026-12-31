"""Vergleicht Methoden und Sprachmodelle: Wie korrekt setzen sie ein Änderungsgesetz um?

python benchmark.py [anbieter/modell-id ...] [fall ...]
"""
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Callable, NamedTuple

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.prompts import ChatPromptTemplate

import rules
from draft import sections_of
from amendment import parts
from graph import LawSection, app, checked_llm, section_prompt
from lawtext import QUOTE, SIGN, join_law, order, paragraph_key
from providers import MODELS, NotConnected, model_config

FOLDER = Path(__file__).parent / "vergleiche"

direct_chain = ChatPromptTemplate.from_template("""
Arbeite den Abschnitt eines Änderungsgesetzes in die Paragraphen eines Gesetzes ein und gib sie vollständig in der neuen Fassung aus.

- Gib alle Paragraphen aus, auch die unveränderten, jeweils beginnend mit einer eigenen Zeile „§ Nummer Überschrift“ (oder „Art Nummer“, wenn das Gesetz Artikel zählt).
- Ändere nur, was das Änderungsgesetz anordnet. Übernimm jeden anderen Text zeichengenau, samt Absatznummern, Aufzählungszeichen und Zeilenumbrüchen.
- Kürze nichts, kommentiere nichts, benutze kein Markdown.
- Für einen aufgehobenen Paragraphen oder Absatz schreibe an seine Stelle „(weggefallen)“.

Paragraphen des Gesetzes:
{law}

Änderungsgesetz:
{amendments}
""") | checked_llm


def write_directly(state, config):
    """Abschnitt für Abschnitt. Das Modell sieht und schreibt nur die Paragraphen, die der Abschnitt außerhalb von Zitaten nennt."""
    sections = sections_of(state["original"])
    for part in parts(state["amendments"]):
        # Fundstellen wie „durch Artikel 4 des Gesetzes vom“ sind keine Stellen im Gesetz.
        text = re.sub(r"durch\s+Artikel\s+\w+", "", re.sub(QUOTE, "", "".join(part.context) + part.text))
        named = set()
        for listed in re.findall(rf"{SIGN}+n?\s*(\d+[a-z]?\b(?:\s*(?:,|und|bis)\s*\d+[a-z]?\b)*)", text):  # „Die §§ 47 bis 49“
            keys = re.findall(r"\d+[a-z]?", listed)
            named |= {s.identifier for s in sections if paragraph_key(s.identifier) in keys
                      or "bis" in listed and order(keys[0]) < order(paragraph_key(s.identifier)) < order(keys[-1])}
        shown = [s for s in sections if s.identifier in named] or sections
        answer = direct_chain.invoke({"law": join_law("", shown), "amendments": section_prompt(part)}, config=config).content
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
        # Formatierung ist kein inhaltlicher Fehler.
        answer = re.sub(r"^[ \t]*(?:```.*|#+[ \t]*)|\*\*", "", answer, flags=re.M)
        written = sections_of(answer)
        gone = {paragraph_key(s.identifier) for s in [*shown, *written]}
        sections = sorted([s for s in sections if paragraph_key(s.identifier) not in gone] + written, key=lambda s: order(paragraph_key(s.identifier)))
    return {"sections": sections, "problems": []}


class Method(NamedTuple):
    description: str
    run: Callable  # (state, config) -> {"sections": [LawSection], "problems": [str]}
    needs_model: bool = True


# Neue Methode = neuer Eintrag
METHODS = {
    "Regeln": Method("Code liest und ändert, ohne Sprachmodell", lambda state, config: rules.merge(state), False),
    "Modell liest": Method("Das Modell liest die Befehle, der Code ändert den Text", lambda state, config: app.invoke(state, config=config)),
    "Modell schreibt": Method("Das Modell schreibt die neue Fassung der betroffenen Paragraphen selbst", write_directly),
}


# Bewertung

LIST_LABEL = r"^\s*(?:\d+[a-z]?\.|[a-z]{1,2}\))\s"


GONE = re.compile(r"^\s*(?:\(\d+[a-z]*\)|\d+[a-z]*\.|[a-z]+\))?\s*\(weggefallen\)[.,;]?\s*$", re.M)


def words(section, loose):
    if section is None:
        return ()
    # Ob an der Stelle einer Streichung „3c. (weggefallen)“ steht oder nichts, ist nur eine Frage der Darstellung.
    text = GONE.sub("", f"{section.title}\n{section.content}").replace("(weggefallen)", "")
    if "(weggefallen)" in section.title or section.content.strip() and not GONE.sub("", section.content).strip():
        return ()
    if loose:
        text = re.sub(LIST_LABEL, "", text, flags=re.M)
    return tuple(re.sub("[\u2010\u2011]", "-", text).split())


@lru_cache(maxsize=20000)  # Die Ansicht bewertet jeden Lauf bei jedem Aufbau der Seite neu.
def edits(old, new):
    """Alle Textstellen, an denen new von old abweicht"""
    return Counter((a, b, tuple(new[c:d])) for kind, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes() if kind != "equal")


class Score(NamedTuple):
    needed: int  # Textstellen, die sich laut Soll ändern
    right: int  # davon genau wie im Soll
    extra: int  # Abweichungen vom alten Text, die das Soll nicht kennt
    wrong: list  # Paragraphen, die nicht dem Soll entsprechen

    @property
    def perfect(self):
        return not self.wrong


parsed = lru_cache(maxsize=500)(sections_of)


def aligned(data, sections):
    """Je Paragraph (Nummer, alt, Soll, Ergebnis, ohne Aufzählungszeichen vergleichen?)"""
    old, target, got = ({paragraph_key(s.identifier): s for s in part}
                        for part in (parsed(data["law"]), parsed(data["expected"]), sections))
    for key in dict.fromkeys([*old, *target, *got]):
        # Manche Quellen lassen die Aufzählungszeichen im alten Text weg. Dann kann sie auch das Ergebnis nicht haben.
        loose = bool(key in old and key in target and not re.search(LIST_LABEL, old[key].content, re.M) and re.search(LIST_LABEL, target[key].content, re.M))
        yield key, old.get(key), target.get(key), got.get(key), loose


def score(data, sections):
    needed = right = extra = 0
    wrong = []
    for key, old, target, got, loose in aligned(data, sections):
        old, target, got = (words(section, loose) for section in (old, target, got))
        want, have = edits(old, target), edits(old, got)
        needed += want.total()
        right += (want & have).total()
        extra += (have - want).total()
        if target != got:
            wrong.append(f"§ {key}")
    return Score(needed, right, extra, wrong)


# Läufe

def outage(error):
    """Liegt es am Anbieter (Schlüssel, Kontingent, Verbindung) und nicht am Modell?"""
    status = getattr(error, "status_code", None) or 0
    return status in (401, 403, 404, 429) or status >= 500 or bool(re.search("Connect|Timeout", type(error).__name__)) or isinstance(error, NotConnected) or "credit balance" in str(error)


def attempt(method, model, data):
    """Ein Lauf als Dictionary, das sich als JSON speichern lässt. Fehler des Anbieters landen in error."""
    result = {"method": method, "model": model, "sections": [], "problems": [], "seconds": 0, "tokens": 0, "error": "", "outage": False}
    state = {"text": data["law"], "original": data["law"], "amendments": data["changes"], "instructions": [], "sections": [], "problems": []}
    usage, start = UsageMetadataCallbackHandler(), time.monotonic()
    try:
        config = model_config(model) | {"callbacks": [usage]} if METHODS[method].needs_model else None
        done = METHODS[method].run(state, config)
        result |= {"sections": [s.model_dump() for s in done["sections"]], "problems": done["problems"]}
    except Exception as e:
        result |= {"error": f"{type(e).__name__}: {str(e)[:300]}", "outage": outage(e)}
    result["seconds"] = round(time.monotonic() - start, 1)
    result["tokens"] = sum(u["total_tokens"] for u in usage.usage_metadata.values())
    return result


def variants(methods, models):
    return [(method, model) for method in methods for model in (models if METHODS[method].needs_model else [""])]


def compare(methods, models, cases, repeats=1):
    """cases: {Name: {'law', 'changes', 'expected'}}. Liefert nach jedem Lauf den Stand des Vergleichs."""
    # Regeln liefern immer dasselbe, mehrere Läufe wären sinnlos.
    jobs = [(method, model, case, run) for run in range(repeats) for case in cases for method, model in variants(methods, models)
            if run == 0 or METHODS[method].needs_model]
    report = {"started": datetime.now().strftime("%Y-%m-%d %H.%M.%S"), "planned": len(jobs), "cases": cases, "runs": []}
    # shortcut: drei Läufe gleichzeitig, mehr stößt bei Groq schnell an das Minutenlimit.
    pool = ThreadPoolExecutor(3)
    try:
        waiting = {pool.submit(attempt, method, model, cases[case]): (case, run) for method, model, case, run in jobs}
        for future in as_completed(waiting):
            case, run = waiting[future]
            report["runs"].append(future.result() | {"case": case, "run": run + 1})
            save(report)
            yield report
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def save(report):
    FOLDER.mkdir(exist_ok=True)
    draft = FOLDER / f"{report['started']}.tmp"
    draft.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    draft.replace(FOLDER / f"{report['started']}.json")


def saved():
    """Gespeicherte Vergleiche, der neueste zuerst"""
    return sorted((path.stem for path in FOLDER.glob("*.json")), reverse=True)


def load(name):
    return json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8"))


def sections(run):
    return [LawSection(**section) for section in run["sections"]]


def result(report, run):
    data = report["cases"][run["case"]]
    return score(data, sections_of(data["law"]) if run["error"] else sections(run))


def short(model):
    return next((name for name, model_id in MODELS.items() if model_id == model), model)


def title(run):
    return " · ".join(filter(None, [run["method"], short(run["model"])]))


def summary(report):
    """Je Methode und Modell eine Zeile, die beste zuerst. Vergleichbar erst, wenn alle dieselben Gesetze hinter sich haben."""
    groups = {}
    for run in report["runs"]:
        groups.setdefault((run["method"], run["model"]), []).append(run)
    rows = []
    for runs in groups.values():
        # Scheitert das Modell, zählt das Gesetz als nicht geändert. Ausfälle des Anbieters zählen nicht.
        done = [run for run in runs if not run["outage"]]
        scores = [result(report, run) for run in done]
        needed = sum(s.needed for s in scores)
        rows.append({
            "Methode": runs[0]["method"],
            "Modell": short(runs[0]["model"]) or "keins",
            "Richtig": 100 * sum(s.right for s in scores) / needed if needed else None,
            "Fehlerfrei": f"{sum(s.perfect for s in scores)} von {len(done)}",
            "Falsch geändert": sum(s.extra for s in scores),
            "Unbemerkt falsch": sum(not s.perfect and not run["problems"] and not run["error"] for s, run in zip(scores, done)),
            "Abgebrochen": sum(bool(run["error"]) for run in runs),
            "Sekunden je Gesetz": round(sum(run["seconds"] for run in done) / len(done), 1) if done else None,
            "Tokens je Gesetz": round(sum(run["tokens"] for run in done) / len(done)) if done else None,
        })
    share = lambda text: int(text.split()[0]) / max(int(text.split()[2]), 1)
    return sorted(rows, key=lambda row: (-share(row["Fehlerfrei"]), -(row["Richtig"] or 0), row["Falsch geändert"], row["Sekunden je Gesetz"] or 0))


def deviation(data, run):
    """(Soll, Ergebnis) nur der Paragraphen, die voneinander abweichen"""
    pairs = []
    for key, old, target, got, loose in aligned(data, sections(run)):
        if words(target, loose) != words(got, loose):
            pairs.append([s and s.model_copy(update={"above": "", "content": re.sub(LIST_LABEL, "", s.content, flags=re.M) if loose else s.content})
                          for s in (target, got)])
    return tuple([s for s in side if s] for side in zip(*pairs)) or ([], [])


def verdict(report, run):
    if run["error"]:
        return "abgebrochen"
    s = result(report, run)
    return "✓" if s.perfect else f"{s.right} von {s.needed}" + (f", {s.extra} falsch" if s.extra else "")


if __name__ == "__main__":
    import datasets
    from demo import CASES, DEMO

    models = [arg for arg in sys.argv[1:] if "/" in arg] or [next(iter(MODELS.values()))]
    chosen = [arg for arg in sys.argv[1:] if "/" not in arg] or CASES
    for report in compare(METHODS, models, {case: datasets.read(DEMO / case) for case in chosen}):
        run = report["runs"][-1]
        print(f"{len(report['runs']):3}/{report['planned']} {run['case']:15} {title(run):45} {verdict(report, run)} {run['error'][:150]}", flush=True)
    print()
    for row in summary(report):
        print(", ".join(f"{key}: {value:.1f} %" if key == "Richtig" and value is not None else f"{key}: {value}" for key, value in row.items()))
