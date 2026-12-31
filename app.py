import html
import re
from collections import Counter

import streamlit as st
import benchmark
import datasets
import synopsis
import tree
from amendment import as_of, fits, foreign, german, in_force, parts
from demo import CASES, DEMO, GROUPS
from draft import draft, law_name, sections_of
from graph import OPERATIONS, Instruction, LawSection, Step, app, replay
from lawtext import join_law, paragraph_key, split_articles
from providers import MODELS, PROVIDERS, connect, connected, explain, model_config, provider_of
from rules import merge, second_opinion
from view import CLEAN, CSS, INLINE, SYNOPSIS, lines, markup, render

OWN = "Eigener Text"
TREE = "Baum"
MODEL, RULES = "Sprachmodell", "Feste Regeln"
NEW_COMMAND = "Neuer Befehl"
SAVED = "gespeichert:"  # Kennung eigener Datensätze in der Auswahl

st.set_page_config(
    page_title="LexMerger",
    page_icon="🚀",
    layout="wide",
)
st.logo("logo.png")
st.markdown(CSS + tree.CSS + """<style>
.law.brief { margin: 0; padding: .6rem 1rem; max-width: none; }
.law.now { max-height: 18rem; overflow-y: auto; }
[data-baseweb="tag"], [data-baseweb="tag"] span { max-width: none !important; }
</style>""", unsafe_allow_html=True)


def load(case):
    """{'law': ..., 'changes': ..., 'expected': ...} zum gewählten Eintrag"""
    if case == OWN:
        return dict.fromkeys(datasets.FILES, "")
    return datasets.load(case.removeprefix(SAVED)) if case.startswith(SAVED) else datasets.read(DEMO / case)


def filename(name, ending):
    """Dateiname ohne Umlaute und Leerzeichen, die beim Herunterladen verstümmelt werden"""
    plain = name.translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"}))
    return (re.sub(r"[^A-Za-z0-9-]+", "_", plain).strip("_") or "Gesetz") + ending


def compare(old, new, unresolved=None):
    """Beide Fassungen in der gewählten Ansicht. unresolved: {Paragraph: Anzahl offener Änderungen}"""
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    mode = left.radio("Ansicht", [TREE, SYNOPSIS, INLINE, CLEAN], horizontal=True)
    if mode == TREE:
        expand = right.radio("Aufklappen", [tree.CHANGED, tree.ALL, tree.NONE], horizontal=True)
        st.html(tree.render(old, new, expand, unresolved))
        return
    only = right.toggle("Nur geänderte Paragraphen", value=True, disabled=mode == CLEAN)
    body, hidden = render(old, new, mode, only)
    st.html(body)
    if hidden:
        st.caption(f"{hidden} {'unveränderter Paragraph' if hidden == 1 else 'unveränderte Paragraphen'} ausgeblendet.")


def export_box(name, law, changes, expected=""):
    """Datensatz herunterladen oder in die eigene Liste legen"""
    data = {"law": law, "changes": changes, "expected": expected}
    with st.expander("Als Datensatz sichern"):
        title = st.text_input("Name des Datensatzes", name or "Mein Datensatz")
        left, right, _ = st.columns([1, 1, 2])
        if left.button("In der Liste speichern", use_container_width=True):
            select(datasets.save(title, data))
        right.download_button("Als ZIP exportieren", datasets.pack({title: data}), filename(datasets.clean(title), ".zip"), use_container_width=True)
        st.caption("Enthält " + ", ".join(label for label, text in (
            ("Gesetz", law), ("Änderungsgesetz", changes), ("neue Fassung", expected)) if text.strip()) + ".")


def select(name, notice=""):
    """Wählt einen eigenen Datensatz aus und zeichnet die Seite neu."""
    # Eine schon gezeichnete Auswahl lässt sich nicht ändern, das passiert am Anfang des nächsten Durchlaufs.
    st.session_state["wechsel"] = SAVED + name
    st.session_state["hinweis"] = notice or f"„{name}“ steht jetzt in der Liste."
    st.rerun()


def dataset_panel():
    """Import, Sammelexport und Löschen eigener Datensätze"""
    with st.expander("Datensätze verwalten"):
        # Ein neuer Schlüssel leert das Feld nach dem Import.
        number = st.session_state.setdefault("importe", 0)
        upload = st.file_uploader("ZIP importieren", type="zip", key=f"import-{number}",
                                  help="Je Datensatz ein Ordner mit law.txt (Gesetz), changes.txt (Änderungsgesetz) und expected.txt (neue Fassung). Nur law.txt ist Pflicht.")
        if upload:
            try:
                found, skipped = datasets.unpack(upload.getvalue(), upload.name)
            except ValueError as e:
                found, skipped = {}, [str(e)]
            for hint in skipped:
                st.warning(hint)
            if found:
                saved = [datasets.save(name, data) for name, data in found.items()]
                st.session_state["importe"] += 1
                count = "1 Datensatz" if len(saved) == 1 else f"{len(saved)} Datensätze"
                select(saved[0], " ".join([f"{count} importiert.", *skipped]))
        own = datasets.names()
        if own:
            st.download_button(f"Alle eigenen exportieren ({len(own)})", datasets.pack({name: datasets.load(name) for name in own}),
                               "datensaetze.zip", use_container_width=True)
        current = st.session_state["auswahl"]
        if current.startswith(SAVED):
            name = current.removeprefix(SAVED)
            with st.popover("Diesen Datensatz löschen", use_container_width=True):
                st.write(f"„{name}“ endgültig löschen?")
                if st.button("Ja, löschen"):
                    datasets.delete(name)
                    st.session_state["wechsel"], st.session_state["hinweis"] = OWN, f"„{name}“ ist gelöscht."
                    st.rerun()


def model_choice(widget, label, default):
    """Auswahlfeld für Modelle, das seine Wahl behält, wenn sich ein Anbieter verbindet"""
    ready = {name for name in MODELS if connected(provider_of(MODELS[name]))}
    # Mit den Beschriftungen ändert sich für Streamlit das ganze Feld, die Wahl wandert deshalb von Hand mit.
    key = f"{label}-{'-'.join(filter(connected, PROVIDERS))}"
    st.session_state.setdefault(key, st.session_state.get(f"wahl-{label}", default))
    chosen = widget(label, list(MODELS), key=key, help="🔑 = Der Anbieter ist noch nicht verbunden.",
                    format_func=lambda name: name if name in ready else f"🔑 {name}")
    st.session_state[f"wahl-{label}"] = chosen
    return chosen


def connect_panel(needed=()):
    """Schlüssel der Anbieter prüfen und speichern. needed: Anbieter der gewählten Modelle"""
    missing = [provider for provider in needed if provider in PROVIDERS and not connected(provider)]
    # Fehlt ein anderer Schlüssel, ist es ein neues Feld. Sonst bliebe der zuletzt gewählte Anbieter stehen.
    state = "-".join(missing)
    with model_box.expander("Anbieter verbinden", expanded=bool(missing), icon=":material/key:"):
        provider = st.selectbox("Anbieter", list(PROVIDERS), index=list(PROVIDERS).index(missing[0]) if missing else 0, key=f"anbieter-{state}",
                                format_func=lambda p: f"{PROVIDERS[p].name} ✓" if connected(p) else f"🔑 {PROVIDERS[p].name}", help="✓ = verbunden, 🔑 = Schlüssel fehlt noch")
        chosen = PROVIDERS[provider]
        with st.form(f"verbinden-{provider}", border=False):
            key = st.text_input("Neuer API-Schlüssel" if connected(provider) else "API-Schlüssel", type="password", key=f"schluessel-{provider}-{st.session_state.get('verbindungen', 0)}")
            sent = st.form_submit_button("Prüfen und ersetzen" if connected(provider) else "Prüfen und verbinden", use_container_width=True)
        st.caption(f"[Schlüssel bei {chosen.name} anlegen]({chosen.page}). Er wird nur in der Datei .env auf diesem Rechner gespeichert. "
                   "Die Nutzung rechnet der Anbieter mit dir ab.")
        if sent:
            try:
                with st.spinner("Der Schlüssel wird geprüft …"):
                    connect(provider, key)
            except ValueError as e:
                st.error(str(e))
            else:
                # Ein neuer Name leert das Feld, der Schlüssel bleibt nicht im Browser stehen.
                st.session_state["verbindungen"] = st.session_state.get("verbindungen", 0) + 1
                st.session_state["hinweis"] = f"{chosen.name} ist verbunden."
                st.rerun()


def text_field(label, name, **options):
    """Textfeld, dessen Inhalt auch erhalten bleibt, während eine andere Ansicht offen ist."""
    texts = st.session_state.setdefault("texts", {})
    # Streamlit vergisst Felder, die nicht zu sehen sind. Der Name der Ansicht im Schlüssel trennt gleiche Texte in zwei Ansichten.
    key = f"feld-{label}-{name}"
    st.session_state.setdefault(key, texts.get(name, ""))
    texts[name] = st.text_area(label, key=key, height=420, **options)
    return texts[name]


def choose_changes(law, raw):
    """Welche Artikel eines Mantelgesetzes und welcher Stand eingearbeitet werden: (Änderungsgesetz, Hinweise für die Synopse)"""
    articles = split_articles(raw)
    force = in_force(raw)
    if len(articles) < 2 and not force:
        return raw, []
    mark = hash((law_name(law), raw))  # Ein anderes Gesetz bekommt eine neue Vorauswahl.
    chosen = articles
    if len(articles) > 1:
        chosen = st.multiselect("Welche Artikel ändern dieses Gesetz?", articles, [a for a in articles if fits(law, a[1])], key=f"artikel-{mark}",
                                format_func=lambda a: a[0], placeholder="Artikel wählen", help="Vorausgewählt sind die Artikel, die dieses Gesetz nennen.")
    amendments = "".join(text for title, text in articles if title in [c[0] for c in chosen])
    if not force or not chosen:
        return amendments, []
    if force.waiting:
        published = st.date_input("Tag der Verkündung", None, format="DD.MM.YYYY", key=f"verkündet-{mark}", help="Davon hängt das Inkrafttreten ab. Der Tag steht im Kopf des Bundesgesetzblatts.")
        force = in_force(raw, published)
    starts = {}
    for part in parts(amendments, force.special):
        starts.setdefault(force.of(part.path), []).append(part)
    dates = sorted(day for day in starts if day)
    for sentence in force.unread:
        st.warning(f"Diesen Satz zum Inkrafttreten konnte die App nicht auswerten, bitte bei der Auswahl der Artikel beachten: „{sentence}“")
    if not dates:
        return amendments, []
    day = dates[0]
    if len(dates) > 1:
        day = st.selectbox("Fassung, die gilt ab", dates, len(dates) - 1, format_func=german, key=f"stand-{mark}",
                           help="Das Änderungsgesetz tritt in Stufen in Kraft. Eingearbeitet wird alles, was an diesem Tag gilt.")
    amendments, later = as_of(amendments, force, day)
    if later:
        st.info("An diesem Tag noch nicht in Kraft und deshalb nicht eingearbeitet: " + ", ".join(f"{part.name} (ab {german(start)})" for start, part in later) + ".")
    elif len(dates) == 1:
        st.caption(f"Tritt am {german(day)} in Kraft." + (" Für einzelne Teile ist kein Datum bekannt." if None in starts else ""))
    return amendments, [f"Fassung, die ab {german(day)} gilt."]


def merge_view(case):
    """Hinweg: Gesetz + Änderungsgesetz -> neue Fassung"""
    with_model = model_box.radio("Wer liest das Änderungsgesetz?", [MODEL, RULES], 0 if any(map(connected, PROVIDERS)) else 1, key="leser", captions=[
        "Versteht freie Formulierungen, braucht einen Schlüssel", "Sofort, kostenlos, nur übliche Formulierungen"]) == MODEL
    reader = RULES
    if with_model:
        model_name = model_choice(model_box.selectbox, "Sprachmodell", next(iter(MODELS)))
        custom_model = model_box.text_input(
            "Anderes Modell (optional)",
            placeholder="groq/openai/gpt-oss-20b",
            help=f"Format: anbieter/modell-id, Anbieter: {', '.join(PROVIDERS)}. Hat Vorrang vor der Auswahl oben.",
        )
        reader = custom_model.strip() or MODELS[model_name]
        connect_panel([provider_of(reader)])
    if case == OWN:
        chain = st.session_state.get("kette", [])
        if chain:
            st.button(f"Zurück zur {len(chain)}. Änderung", on_click=step_back, icon=":material/undo:", help="Holt Gesetz, Änderungsgesetz und Ergebnis von davor zurück.")
        left, right = st.columns(2)
        with left:
            law = text_field("Bisheriger Gesetzestext", "gesetz", placeholder="Nachweisgesetz\n\n§ 1 Anwendungsbereich\nDieses Gesetz gilt für …")
        with right:
            amendments = text_field("Änderungsgesetz", "änderung", placeholder="§ 2 wird wie folgt geändert:\n1. In Satz 1 wird das Wort „schriftlich“ durch …")
        expected = ""
    else:
        data = load(case)
        law, amendments, expected = data["law"], data["changes"], data["expected"]
    amendments, status = choose_changes(law, amendments) if law.strip() else (amendments, [])
    left, right = st.columns(2)
    if law.strip():
        with left.expander("Bisheriges Gesetz ansehen"):
            try:
                sections = sections_of(law)
                st.html(tree.render(sections, sections))
            except ValueError as e:
                st.write(str(e))
    if amendments.strip():
        with right.expander("Änderungsgesetz ansehen"):
            st.html(tree.render_amendment(amendments))
    elif case != OWN:
        right.info("Dieser Datensatz enthält kein Änderungsgesetz.")
    if law.strip() and amendments.strip() and (warning := foreign(law, amendments)):
        st.warning(warning)
    ready = law.strip() and amendments.strip()
    started = st.button("Änderungen einarbeiten", type="primary")
    if started and not ready:
        st.warning("Es fehlt noch der Gesetzestext oder das Änderungsgesetz.")
    source = (law, amendments, reader)
    slot = st.empty()
    paused = st.session_state.get("lauf")
    if paused and paused["source"] == source and not started:
        with slot.container():
            waiting = paused["state"]["parts"]
            st.error(f"Der Lauf mit {reader} ist stehen geblieben{': ' + paused['error'] if paused['error'] else '.'}")
            st.caption(f"Eingearbeitet sind {len(paused['state']['done'])} Befehle, noch nicht gelesen {len(waiting)} {'Abschnitt' if len(waiting) == 1 else 'Abschnitte'}.")
            started = st.button("Dort fortsetzen")
        state = paused["state"]
    else:
        state = {"text": law, "original": law, "amendments": amendments}
    if started and ready:
        try:
            run(slot, state, source)
        except Exception as e:
            if "lauf" in st.session_state:
                st.session_state["lauf"]["error"] = explain(e)
            else:
                st.error(f"Lauf mit {reader} abgebrochen: {explain(e)}")
                return
        st.rerun()
    result = st.session_state.get("result")
    # Ein Ergebnis bleibt stehen, bis sich eine Eingabe ändert.
    result = result if result and result["source"] == source else None
    if result:
        with slot.container():
            show_result(result, case, status)
    if law.strip():
        # Bei den Demos ist die amtliche neue Fassung bekannt, sonst ist es das Ergebnis.
        new = join_law(law_name(law), result["sections"]) if result and case not in CASES else expected
        export_box(case.removeprefix(SAVED) if case != OWN else law_name(law), law, amendments, new)


def run(slot, state, source):
    """Arbeitet ein und legt das Ergebnis ab. Der Stand nach jedem Schritt bleibt liegen, falls der Lauf abbricht."""
    law, _, reader = source
    for name in ("result", "bearbeiten"):
        st.session_state.pop(name, None)
    if reader == RULES:
        done = merge(state)
    else:
        config = model_config(reader)
        old, total = sections_of(law), 0
        with slot.container():
            st.info("Das Sprachmodell liest das Änderungsgesetz …")
        for event in app.stream(state, config=config):
            done = state = {**state, **next(iter(event.values()))}  # Ein Schritt meldet nur, was er geändert hat.
            st.session_state["lauf"] = {"source": source, "state": done, "error": ""}
            total = total or len(parts(done["amendments"]))
            if done.get("sections"):
                with slot.container():
                    left = len(done["parts"])
                    st.progress(1 - left / max(total, 1), f"{total - left} von {total} Abschnitten gelesen, {len(done['done'])} {'Änderung' if len(done['done']) == 1 else 'Änderungen'} bearbeitet …")
                    st.html(tree.render(old, done["sections"]))
        st.session_state.pop("lauf", None)
    st.session_state["result"] = {
        "source": source, "old": sections_of(law), "sections": done["sections"], "steps": done["done"], "read": done["done"], "problems": done["problems"], "first": done["problems"],
        "notes": [p for p in done["problems"] if p.startswith(("Übersehen", "Bitte prüfen, nicht alle"))], "found": done.get("found")}


# Nachbearbeiten: Die Befehle werden geändert, das Ergebnis entsteht jedes Mal von vorn aus dem alten Gesetz.

def revise(steps):
    result = st.session_state["result"]
    law, amendments, reader = result["source"]
    done = replay(law, amendments, steps, result["found"], result["notes"], second=reader != RULES)
    result |= {"steps": done["done"], "sections": done["sections"], "problems": done["problems"]}
    st.session_state.pop("bearbeiten", None)  # Die Nummern der Befehle können sich verschoben haben.


def accept(n, accepted):
    steps = list(st.session_state["result"]["steps"])
    steps[n] = steps[n]._replace(accepted=accepted)
    revise(steps)


def remove(n):
    """Nur für selbst ergänzte Befehle, die noch leer sind"""
    steps = list(st.session_state["result"]["steps"])
    del steps[n]
    revise(steps)


def save_command(n, prefix):
    """Übernimmt das Formular, danach zählt der Befehl als von Hand geändert."""
    value = lambda field: st.session_state[f"{prefix}-{field}"]
    steps = list(st.session_state["result"]["steps"])
    fields = {field: value(field).strip() for field in ("paragraph", "selector", "oldvalue", "newvalue", "title")}
    steps[n] = steps[n]._replace(instruction=Instruction(law="", operation=value("operation"), each=value("each"), **fields), accepted=True, origin="Hand")
    revise(steps)


def add_command():
    result = st.session_state["result"]
    revise([*result["steps"], Step(None, unread=NEW_COMMAND, origin="Hand")])
    st.session_state["hinweis"] = "Der neue Befehl steht oben unter „Noch offen“."


def undo_edits():
    result = st.session_state["result"]
    result |= {"steps": result["read"]}
    revise(result["read"])
    result["problems"] = result["first"]


def command_title(step):
    inst = step.instruction
    return f"{OPERATIONS[inst.operation]}: {inst.paragraph} {inst.selector}".strip() if inst else step.unread.removeprefix("keine Regel passt: ")


def command_words(inst):
    """Was der Befehl ändert, in wenigen Wörtern"""
    old, new = (f"„{flat[:45].rstrip()}{' …' * (len(flat) > 45)}“" if (flat := " ".join(text.split())) else "" for text in (inst.oldvalue, inst.newvalue or inst.title))
    return f"{old} → {new}" if old and new and inst.operation == "change" else old if inst.operation == "drop" else new


def command_form(n, step):
    """Alle Angaben eines Befehls zum Ändern. Was hier steht, arbeitet nur noch Code ein."""
    mention = re.search(r"(?:§|\bArt(?:ikel|\.)?)\s*\d+[a-z]?|\b(?:Anlage|Anhang)(?:\s+\d+)?", step.unread)
    inst = step.instruction or Instruction(law="", paragraph=mention[0] if mention else "", operation="change")
    # Der Inhalt im Schlüssel sorgt dafür, dass nach einer Änderung keine alten Eingaben stehen bleiben.
    prefix = f"befehl-{n}-{hash((inst.model_dump_json(), step.unread))}"
    with st.form(prefix, border=False):
        kind, paragraph, place = st.columns([1, 1, 2])
        kind.selectbox("Was geschieht?", list(OPERATIONS), list(OPERATIONS).index(inst.operation), format_func=OPERATIONS.get, key=f"{prefix}-operation")
        paragraph.text_input("Paragraph oder Artikel", inst.paragraph, key=f"{prefix}-paragraph", placeholder="§ 2")
        place.text_input("Stelle", inst.selector, key=f"{prefix}-selector", placeholder="Absatz 1 Satz 2",
                         help="Zum Beispiel „Absatz 1 Satz 2“, „Absatz 1 Nummer 3“, „nach Absatz 2 Satz 1“ oder „am Ende von Absatz 3“. Leer für den ganzen Paragraphen.")
        left, right = st.columns(2)
        left.text_area("Bisherige Wörter", inst.oldvalue, key=f"{prefix}-oldvalue", help="Was ersetzt oder gestrichen wird oder wonach eingefügt wird. Leer, wenn die ganze Stelle gemeint ist.")
        right.text_area("Neuer Text", inst.newvalue, key=f"{prefix}-newvalue", help="Leer beim Streichen.")
        left.text_input("Neue Überschrift (optional)", inst.title, key=f"{prefix}-title")
        right.checkbox("Jeweils, an allen genannten Stellen", inst.each, key=f"{prefix}-each")
        st.form_submit_button("Befehl einarbeiten", type="primary", on_click=save_command, args=(n, prefix))


def command_box(n, step, opened=False):
    """Ein Befehl mit Wortlaut, Meldungen und Bedienung"""
    state = "nicht übernommen" if not step.accepted else "offen" if step.open else "bitte prüfen" if step.problems else "von Hand" if step.origin == "Hand" else ""
    title = " ".join(command_title(step).split())
    if step.instruction and (words := command_words(step.instruction)):
        title += f" · {words}"
    title = re.sub(r"([\\`*_\[\]$:~])", r"\\\1", title[:150] + " …" * (len(title) > 150))
    with st.expander(f"{title} · **{state}**" if state else title, expanded=opened):
        if step.part:
            st.caption(f"Aus {step.part}")
        inst, editing = step.instruction, step.open or st.session_state.get("bearbeiten") == n
        for problem in step.problems:
            # Welcher Befehl gemeint ist, steht schon in der Kopfzeile.
            reason = re.sub(r"^(?:Nicht eingearbeitet|Bitte prüfen), " + (r"[^:]*: " if inst else ""), "", problem)
            if reason != NEW_COMMAND:
                st.write(reason[:1].upper() + reason[1:])
        if inst and not editing:
            st.html('<div class="law brief">' + "".join(f"<div><b>{label}:</b> {markup([(kind, text)])}</div>" for label, text, kind in (
                ("Nach" if inst.operation == "insert" else "Bisher", inst.oldvalue, None if inst.operation == "insert" else "del"),
                ("Überschrift", inst.title, "ins"), ("Neu", inst.newvalue, "ins"),
            ) if text) + "</div>")
        if editing:
            key = paragraph_key(inst.paragraph if inst else step.unread)
            if section := next((s for s in st.session_state["result"]["sections"] if paragraph_key(s.identifier) == key), None):
                st.caption(f"So lautet {section.identifier} im Moment:")
                st.html(f'<div class="law brief now">{lines([(None, section.content)])}</div>')
            command_form(n, step)
        left, right, _ = st.columns([1, 1, 2])
        if step.unread == NEW_COMMAND:
            left.button("Entfernen", key=f"weg-{n}", on_click=remove, args=(n,), use_container_width=True)
        elif step.accepted:
            left.button("Nicht übernehmen", key=f"ab-{n}", on_click=accept, args=(n, False), use_container_width=True)
        else:
            left.button("Doch übernehmen", key=f"an-{n}", on_click=accept, args=(n, True), use_container_width=True)
        if not step.open and step.accepted:
            right.button("Abbrechen" if editing else "Bearbeiten", key=f"ändern-{n}", use_container_width=True,
                         on_click=lambda: st.session_state.update(bearbeiten=None if editing else n))


# Mit dem Ergebnis weiterarbeiten

def set_texts(law, changes):
    texts = st.session_state.setdefault("texts", {})
    for name, label, text in (("gesetz", "Bisheriger Gesetzestext", law), ("änderung", "Änderungsgesetz", changes)):
        texts[name] = st.session_state[f"feld-{label}-{name}"] = text


def go_on():
    """Die neue Fassung wird zum bisherigen Gesetz für die nächste Änderung."""
    result = st.session_state.pop("result")
    law = result["source"][0]
    texts = st.session_state.setdefault("texts", {})
    st.session_state.setdefault("kette", []).append({"result": result, "auswahl": st.session_state["auswahl"], "texte": (texts.get("gesetz", ""), texts.get("änderung", ""))})
    set_texts(join_law(law_name(law), result["sections"]), "")
    st.session_state["wechsel"], st.session_state["hinweis"] = OWN, "Die neue Fassung steht jetzt links. Rechts das nächste Änderungsgesetz einfügen."


def step_back():
    before = st.session_state["kette"].pop()
    st.session_state.pop("bearbeiten", None)
    set_texts(*before["texte"])
    st.session_state["result"], st.session_state["wechsel"] = before["result"], before["auswahl"]


@st.cache_data(show_spinner=False, max_entries=20)
def synopsis_file(kind, name, old, new, notes, only_changed):
    sections = [[LawSection(**dict(fields)) for fields in side] for side in (old, new)]
    return getattr(synopsis, kind)(name, *sections, notes, only_changed)


def synopsis_box(place, name, old, new, notes=()):
    with place.popover("Synopse herunterladen", icon=":material/table_chart:", use_container_width=True):
        only = st.toggle("Nur geänderte Paragraphen", True, key="synopse-umfang")
        plain = [tuple(tuple(s.model_dump().items()) for s in side) for side in (old, new)]
        for label, kind, ending in (("Word", "word", ".docx"), ("PDF", "pdf", ".pdf")):
            st.download_button(f"Als {label}-Datei", synopsis_file(kind, name, *plain, tuple(notes), only), filename(name, f"_Synopse{ending}"), use_container_width=True)


def cross_check_box(result):
    """Womit die Regeln nicht einverstanden sind, im Wortlaut, und was sie nicht prüfen konnten"""
    law, amendments, reader = result["source"]
    if reader == RULES:
        st.info("**Ohne Gegenprobe.** Gelesen haben nur die festen Regeln, eine zweite Lesung zur Kontrolle gibt es dann nicht. Bitte das Ergebnis mit dem Änderungsgesetz vergleichen.")
        return
    try:
        differences, unchecked = second_opinion(law, amendments, result["sections"])
    except Exception:
        return  # Den Ausfall meldet schon der Lauf.
    if differences:
        with st.expander(f"Gegenprobe ansehen ({len(differences)} {'Abweichung' if len(differences) == 1 else 'Abweichungen'})"):
            st.caption("Feste Regeln haben das Änderungsgesetz ein zweites Mal gelesen, ohne Sprachmodell. Auch sie können falsch liegen, "
                       "maßgeblich ist das Änderungsgesetz. Rot steht nur in der Gegenprobe, Grün nur im Ergebnis.")
            body, _ = render(*([s for s in side if s] for side in ([rule for _, rule in differences], [got for got, _ in differences])), INLINE)
            st.html(body)
    if unchecked:
        st.caption(f"Die Gegenprobe mit festen Regeln konnte nicht alles prüfen: {', '.join(unchecked)}.")
    elif not differences:
        st.caption("Die Gegenprobe mit festen Regeln kommt zum selben Ergebnis.")


def show_result(result, case, status):
    steps, (law, amendments, reader) = result["steps"], result["source"]
    waiting = [(n, step) for n, step in enumerate(steps) if step.open]
    refused = [step for step in steps if not step.accepted]
    if not steps:
        st.warning("Im Änderungsgesetz wurde keine Änderung gefunden. Der Gesetzestext bleibt, wie er ist.")
    else:
        text = f"{len(steps) - len(waiting) - len(refused)} von {len(steps)} {'Änderung' if len(steps) == 1 else 'Änderungen'} eingearbeitet"
        text += f", {len(waiting)} offen" * bool(waiting) + f", {len(refused)} nicht übernommen" * bool(refused)
        (st.warning if waiting else st.success)(text)
    for problem in result["problems"]:
        if not problem.startswith("Nicht eingearbeitet"):
            st.warning(problem)
    if waiting:
        st.write("#### Noch offen")
        st.caption("Diese Befehle ließen sich nicht eindeutig einarbeiten. Angaben ergänzen und einarbeiten, oder bewusst nicht übernehmen.")
        for number, (n, step) in enumerate(waiting):
            command_box(n, step, opened=number == 0 or step.unread == NEW_COMMAND)
    cross_check_box(result)
    law_tab, command_tab = st.tabs(["Gesetzestext", f"Änderungsbefehle ({len(steps)})"])
    name = law_name(law)
    with law_tab:
        mentions = [step.instruction.paragraph if step.instruction else step.unread for _, step in waiting]
        compare(result["old"], result["sections"], Counter(paragraph_key(m) for m in mentions))
        left, middle, right = st.columns(3)
        left.download_button("Neue Fassung speichern", join_law(name, result["sections"]), filename(name, "_neue_Fassung.txt"), icon=":material/download:", use_container_width=True)
        titles = [" ".join(title.split()) for title, _ in split_articles(amendments)]
        synopsis_box(middle, name, result["old"], result["sections"], [
            f"Geändert durch {'; '.join(titles)}." if titles else "", *status,
            *(f"Achtung, nicht eingearbeitet: {command_title(step)}" for _, step in waiting), *(f"Bewusst nicht übernommen: {command_title(step)}" for step in refused)])
        with right:
            here = st.session_state.get("texts", {}).get("gesetz", "")
            st.button("Nächste Änderung einarbeiten", on_click=go_on, icon=":material/arrow_forward:", use_container_width=True,
                      help="Die neue Fassung wird zum bisherigen Gesetz." + (" Der Text unter „Eigener Text“ wird ersetzt, „Zurück“ holt ihn wieder." if case != OWN and here.strip() else ""))
        missing = f"**{len(waiting)} offene {'Änderung fehlt' if len(waiting) == 1 else 'Änderungen fehlen'} in der neuen Fassung.** " if waiting else ""
        st.caption(missing + "Enthalten sind Name, Gliederung, Paragraphen und Anlagen, nicht aber Vorspann und Inhaltsübersicht.")
    with command_tab:
        st.caption(f"Gelesen von {'festen Regeln' if reader == RULES else reader}")
        for n, step in enumerate(steps):
            if not step.open:
                command_box(n, step, opened=st.session_state.get("bearbeiten") == n)
        left, right, _ = st.columns([1, 1, 1])
        left.button("Befehl ergänzen", on_click=add_command, icon=":material/add:", use_container_width=True)
        if [s[:1] + s[4:] for s in steps] != [s[:1] + s[4:] for s in result["read"]]:
            right.button("Alle Eingriffe zurücknehmen", on_click=undo_edits, icon=":material/undo:", use_container_width=True)


def draft_view(case):
    """Rückweg: bisherige + neue Fassung -> Änderungsgesetz"""
    left, right = st.columns(2)
    data = load(case)
    with left:
        if case == OWN:
            old = text_field("Bisherige Fassung", "gesetz", placeholder="Nachweisgesetz\n\n§ 1 Anwendungsbereich\nDieses Gesetz gilt für …")
        else:
            old = re.sub(r"^[ \t]+", "", data["law"], flags=re.M).replace("\t", " ")
            st.text_area("Bisherige Fassung", old, height=420, disabled=True)
    texts, name, edited = st.session_state.setdefault("texts", {}), f"neu-{case}", "Neue Fassung (hier ändern)"
    if texts.get(f"basis-{name}") != old:
        # Die neue Fassung beginnt als Kopie, bei eigenen Datensätzen mit der gespeicherten. Wer dort schon geändert hat, behält seinen Text.
        if texts.get(name, "") in ("", texts.get(f"basis-{name}")):
            texts[name] = st.session_state[f"feld-{edited}-{name}"] = case.startswith(SAVED) and data["expected"] or old
        texts[f"basis-{name}"] = old
    with right:
        new = text_field(edited, name)
    st.button("Änderungsgesetz erstellen", type="primary")
    if not old.strip():
        st.info("Links den bisherigen Gesetzestext einfügen. Rechts erscheint eine Kopie, die du änderst.")
        return
    if new == old:
        st.info("Rechts den Text ändern, dann „Änderungsgesetz erstellen“ klicken.")
        return
    title = st.text_input("Name des Gesetzes", law_name(old))
    try:
        result = draft(old, new, title)
    except ValueError as e:
        st.error(str(e))
        return
    for hint in result.hints:
        st.warning(hint)
    if not result.text:
        st.info("Am Wortlaut der Paragraphen hat sich nichts geändert.")
        return
    st.write("### Änderungsgesetz")
    if result.failed:
        st.error(f"Gegenprobe nicht bestanden, bitte von Hand prüfen: {', '.join(result.failed)}")
    else:
        st.success("Gegenprobe bestanden: Eingearbeitet in die bisherige Fassung ergibt dieser Text genau deine neue Fassung.")
    tree_tab, text_tab = st.tabs(["Baum", "Text zum Kopieren"])
    tree_tab.html(tree.render_amendment(result.text))
    text_tab.code(result.text, language=None, wrap_lines=True)
    st.caption("Angaben in eckigen Klammern ergänzen: Artikelnummer, Datum, Fundstelle und letzte Änderung des Gesetzes.")
    left, right, _ = st.columns(3)
    left.download_button("Als Textdatei speichern", result.text, "aenderungsgesetz.txt", icon=":material/download:", use_container_width=True)
    synopsis_box(right, title.strip(), result.old, result.new)
    export_box(title.strip(), old, result.text, new)
    compare(result.old, result.new)


def compare_view(case):
    """Methoden und Sprachmodelle an Gesetzen mit bekannter neuer Fassung messen"""
    st.write("Wie korrekt setzen Methoden und Sprachmodelle ein Änderungsgesetz um? Gemessen wird gegen die bekannte neue Fassung.")
    data = {names[key]: load(key) for key in names}
    data = {name: texts for name, texts in data.items() if all(texts[field].strip() for field in datasets.FILES)}
    with st.expander("Neuer Vergleich", expanded=not benchmark.saved()):
        methods = st.multiselect("Methoden", list(benchmark.METHODS), list(benchmark.METHODS))
        st.caption("  \n".join(f"**{name}:** {method.description}" for name, method in benchmark.METHODS.items()))
        models = model_choice(st.multiselect, "Sprachmodelle", [name for name in MODELS if connected(provider_of(MODELS[name]))][:2])
        custom = st.text_input("Weitere Modelle (optional)", placeholder="anthropic/claude-opus-5-5, openai/…", help="anbieter/modell-id, mehrere mit Komma getrennt")
        groups = {f"{group} ({len(cases)})": [names[case] for case in cases] for group, cases in GROUPS.items()}
        if own := [name for name in data if name.endswith("(eigener Datensatz)")]:
            groups[f"Eigene Datensätze ({len(own)})"] = own
        chosen = st.pills("Gesetze", list(groups), selection_mode="multi", default=list(groups)[:1], help=(
            "Was die Methoden bei fremden Texten leisten, zeigt die zweite Auslosung. An den anderen beiden Gruppen sind Regeln, Prompt und "
            "Code entstanden oder nachgebessert worden, dort schneiden sie zu gut ab. Eigene Datensätze brauchen Änderungsgesetz und neue Fassung."))
        laws = [name for group in chosen for name in groups[group]]
        with st.popover("Einzelne Gesetze wählen"):
            laws = st.multiselect("Diese Gesetze messen", list(data), laws)
        repeats = st.number_input("Läufe je Gesetz und Modell", 1, 5, 1, help="Modelle antworten nicht immer gleich. Mehrere Läufe zeigen, wie stark sie schwanken.")
        model_ids = list(dict.fromkeys([MODELS[name] for name in models] + [part.strip() for part in custom.split(",") if part.strip()]))
        needed = list(dict.fromkeys(map(provider_of, model_ids))) if any(benchmark.METHODS[method].needs_model for method in methods) else []
        connect_panel(needed)
        missing = [PROVIDERS[provider].name for provider in needed if provider in PROVIDERS and not connected(provider)]
        asking = sum(benchmark.METHODS[method].needs_model for method in methods) * len(model_ids) * len(laws) * repeats
        st.caption(f"{asking} Läufe mit Sprachmodell. Sie verbrauchen dein Guthaben oder Kontingent beim Anbieter." if asking else "Ohne Sprachmodell.")
        if missing:
            st.warning(f"Noch nicht verbunden: {', '.join(missing)}. Das geht in der Seitenleiste unter „Anbieter verbinden“.")
        started = st.button("Vergleich starten", type="primary", disabled=bool(missing) or not laws or not benchmark.variants(methods, model_ids))
    slot = st.empty()
    if started:
        with slot.container():
            bar, table = st.progress(0.0, "Der Vergleich startet …"), st.empty()
        for report in benchmark.compare(methods, model_ids, {name: data[name] for name in laws}, repeats):
            bar.progress(len(report["runs"]) / report["planned"], f"{len(report['runs'])} von {report['planned']} Läufen fertig …")
            show_summary(table, report)
        st.session_state["vergleich"] = report["started"]
        st.rerun()
    saved = benchmark.saved()
    if not saved:
        return
    if st.session_state.get("vergleich") not in saved:
        st.session_state["vergleich"] = saved[0]
    report = benchmark.load(st.selectbox("Ergebnis vom", saved, key="vergleich", format_func=result_label))
    if len(report["runs"]) < report["planned"]:
        st.warning(f"Dieser Vergleich ist unvollständig, {len(report['runs'])} von {report['planned']} Läufen sind fertig. "
                   "Die Zeilen beruhen auf verschiedenen Gesetzen und lassen sich nicht direkt vergleichen.")
    show_summary(st, report)
    st.caption("**Richtig:** Anteil der Textstellen, die genau wie im Soll geändert wurden. **Falsch geändert:** Stellen, die vom Soll abweichen. "
               "**Unbemerkt falsch:** Läufe mit Fehlern, zu denen es keinen Hinweis gab. **Abgebrochen:** Scheitert das Modell selbst, zählt der Lauf als falsch, "
               "bei einer Störung des Anbieters zählt er nicht. Die Zeit enthält Wartezeiten beim Anbieter.")

    st.write("#### Je Gesetz")
    place = {(row["Methode"], row["Modell"]): number for number, row in enumerate(benchmark.summary(report))}
    titles = sorted(set(map(benchmark.title, report["runs"])), key=lambda title: place[tuple((title + " · keins").split(" · ")[:2])])
    badge = lambda text: f'<span class="tag {"new" if text == "✓" else "open" if text == "abgebrochen" else "gone"}">{html.escape(text)}</span>'
    cell = lambda law, title: " ".join(badge(benchmark.verdict(report, run)) for run in sorted(report["runs"], key=lambda r: r["run"])
                                         if run["case"] == law and benchmark.title(run) == title)
    head = "".join(f"<th>{'<br>'.join(html.escape(part) for part in title.split(' · '))}</th>" for title in titles)
    rows = "".join(f"<tr><th>{html.escape(law)}</th>" + "".join(
        f"<td>{cell(law, title)}</td>" for title in titles) + "</tr>" for law in report["cases"])
    st.html(f'<div class="tree matrix" lang="de"><table><thead><tr><th>Gesetz</th>{head}</tr></thead><tbody>{rows}</tbody></table></div>')

    st.write("#### Fehler ansehen")
    flawed = [run for run in report["runs"] if benchmark.verdict(report, run) != "✓"]
    if not flawed:
        st.success("Alle Läufe sind fehlerfrei.")
        return
    run = st.selectbox("Lauf", sorted(flawed, key=lambda r: (benchmark.title(r), r["case"], r["run"])), format_func=lambda r: (
        f"{benchmark.title(r)}: {r['case']}" + (f", Lauf {r['run']}" if r["run"] > 1 else "") + f" ({benchmark.verdict(report, r)})"))
    if run["error"]:
        st.error(run["error"])
        return
    for problem in run["problems"]:
        st.warning(problem)
    if not run["problems"]:
        st.info("Zu diesem Fehler gab es keinen Hinweis.")
    st.caption("Abweichung vom Soll: Rot fehlt im Ergebnis, Grün steht nur im Ergebnis.")
    body, _ = render(*benchmark.deviation(report["cases"][run["case"]], run), INLINE, True)
    st.html(body)


def result_label(name):
    report = benchmark.load(name)
    group = next((group for group, cases in GROUPS.items() if set(report["cases"]) == {names[case] for case in cases}), "eigene Auswahl")
    return f"{name.replace('.', ':')} · {len(report['cases'])} Gesetze, {group}"


def show_summary(place, report):
    place.dataframe(benchmark.summary(report), hide_index=True, use_container_width=True, column_config={
        "Richtig": st.column_config.ProgressColumn("Richtig", format="%.1f %%", min_value=0, max_value=100)})


st.title("LexMerger")
if notice := st.session_state.pop("hinweis", ""):
    st.toast(notice, icon="✅")
VIEWS = {"Änderungsgesetz einarbeiten": merge_view, "Änderungsgesetz erstellen": draft_view, "Methoden vergleichen": compare_view}
view = st.sidebar.radio("Aufgabe", list(VIEWS))
choice_box, model_box, manage_box = (st.sidebar.container() for _ in range(3))
names = {case: law_name(load(case)["law"]) for case in CASES}
names |= {case: f"{name} (Kurzfall)" for case, name in names.items() if case.endswith("-kurz")}
names |= {SAVED + name: f"{name} (eigener Datensatz)" for name in datasets.names()}
if "wechsel" in st.session_state:
    st.session_state["auswahl"] = st.session_state.pop("wechsel")
if st.session_state.get("auswahl") not in [OWN, *names]:
    st.session_state["auswahl"] = "nachweisg"
# Beim Vergleich fehlt das Auswahlfeld. Ohne diese Zuweisung zeigt es danach den ersten Eintrag statt der Wahl.
case = st.session_state["auswahl"] = st.session_state["auswahl"]
if VIEWS[view] is not compare_view:
    case = choice_box.selectbox("Gesetz", [OWN, *(n for n in names if n.startswith(SAVED)), *sorted(CASES, key=lambda c: names[c].casefold())], key="auswahl", format_func=lambda c: names.get(c, c))
with manage_box:
    dataset_panel()
VIEWS[view](case)
