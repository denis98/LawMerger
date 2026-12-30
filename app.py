import html
import re
from collections import Counter

import streamlit as st
import benchmark
import datasets
import tree
from demo import CASES, DEMO, GROUPS
from draft import draft, law_name, sections_of
from graph import OPERATIONS, app
from lawtext import join_law, paragraph_key, split_articles
from providers import MODELS, PROVIDERS, connect, connected, explain, model_config, provider_of
from rules import second_opinion
from view import CLEAN, CSS, INLINE, SYNOPSIS, markup, render

OWN = "Eigener Text"
TREE = "Baum"
SAVED = "gespeichert:"  # Kennung eigener Datensätze in der Auswahl

st.set_page_config(
    page_title="LexMerger",
    page_icon="🚀",
    layout="wide",
)
st.logo("logo.png")
st.markdown(CSS + tree.CSS, unsafe_allow_html=True)


def load(case):
    """{'law': ..., 'changes': ..., 'expected': ...} zum gewählten Eintrag"""
    if case == OWN:
        return dict.fromkeys(datasets.FILES, "")
    return datasets.load(case.removeprefix(SAVED)) if case.startswith(SAVED) else datasets.read(DEMO / case)


def filename(name, ending):
    """Dateiname ohne Umlaute und Leerzeichen, die beim Herunterladen verstümmelt werden"""
    plain = name.translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"}))
    return (re.sub(r"[^A-Za-z0-9-]+", "_", plain).strip("_") or "Gesetz") + ending


def compare(old, new, problems=()):
    """Beide Fassungen in der gewählten Ansicht"""
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    mode = left.radio("Ansicht", [TREE, SYNOPSIS, INLINE, CLEAN], horizontal=True)
    if mode == TREE:
        expand = right.radio("Aufklappen", [tree.CHANGED, tree.ALL, tree.NONE], horizontal=True)
        missing = [re.match(r"Nicht eingearbeitet, [^§]*(§\s*\d+[a-z]?)", problem) for problem in problems]
        st.html(tree.render(old, new, expand, Counter(paragraph_key(m[1]) for m in missing if m)))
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


def merge_view(case):
    """Hinweg: Gesetz + Änderungsgesetz -> neue Fassung"""
    model_name = model_choice(model_box.selectbox, "Sprachmodell", next(iter(MODELS)))
    custom_model = model_box.text_input(
        "Anderes Modell (optional)",
        placeholder="groq/openai/gpt-oss-20b",
        help=f"Format: anbieter/modell-id, Anbieter: {', '.join(PROVIDERS)}. Hat Vorrang vor der Auswahl oben.",
    )
    model_id = custom_model.strip() or MODELS[model_name]
    connect_panel([provider_of(model_id)])
    if case == OWN:
        left, right = st.columns(2)
        with left:
            law = text_field("Bisheriger Gesetzestext", "gesetz", placeholder="Nachweisgesetz\n\n§ 1 Anwendungsbereich\nDieses Gesetz gilt für …")
        with right:
            amendments = text_field("Änderungsgesetz", "änderung", placeholder="§ 2 wird wie folgt geändert:\n1. In Satz 1 wird das Wort „schriftlich“ durch …")
            articles = split_articles(amendments)
            if len(articles) > 1:
                # Ein Mantelgesetz ändert viele Gesetze, eingearbeitet werden darf nur der passende Artikel.
                stem = law_name(law)[:-2].lower()
                match = next((n for n, (title, _) in enumerate(articles) if stem and stem in title.lower()), None)
                chosen = st.selectbox("Welcher Artikel ändert dieses Gesetz?", articles, index=match, format_func=lambda a: a[0], placeholder="Artikel wählen")
                amendments = chosen[1] if chosen else ""
        expected = ""
    else:
        data = load(case)
        law, amendments, expected = data["law"], data["changes"], data["expected"]
    left, right = st.columns(2)
    if law.strip():
        with left.expander("Bisheriges Gesetz ansehen"):
            sections = sections_of(law)
            st.html(tree.render(sections, sections) if sections else "In diesem Text wurden keine Paragraphen gefunden.")
    if amendments.strip():
        with right.expander("Änderungsgesetz ansehen"):
            st.html(tree.render_amendment(amendments))
    elif case != OWN:
        right.info("Dieser Datensatz enthält kein Änderungsgesetz.")
    state = {"text": law, "original": law, "amendments": amendments, "instructions": [], "sections": [], "problems": []}
    ready = law.strip() and amendments.strip()
    started = st.button("Änderungen einarbeiten", type="primary")
    if started and not ready:
        st.warning("Es fehlt noch der Gesetzestext oder das Änderungsgesetz.")
    source = (law, amendments, model_id)

    slot = st.empty()
    if law.strip():
        export_box(case.removeprefix(SAVED) if case != OWN else law_name(law), law, amendments, expected)
    if started and ready:
        try:
            run(slot, state, model_id)
            st.rerun()
        except Exception as e:
            st.error(f"Lauf mit {model_id} abgebrochen: {explain(e)}")
    result = st.session_state.get("result")
    # Ein Ergebnis bleibt stehen, bis sich eine Eingabe ändert.
    if result and result["source"] == source and not started:
        show_result(slot, result)


def run(slot, state, model_id):
    config = model_config(model_id)
    source = (state["original"], state["amendments"], model_id)
    st.session_state.pop("result", None)
    result = {"source": source, "model": model_id, "instructions": None, "old": [], "sections": [], "problems": [], "open": 0, "done": False}
    with slot.container():
        st.info("Das Sprachmodell liest das Änderungsgesetz …")
    for event in app.stream(state, config=config):
        key, values = next(iter(event.items()))
        if key == "init":
            continue
        if result["instructions"] is None:
            result["instructions"] = values["instructions"]
        result["open"] = len(values["instructions"])
        result["problems"] = values.get("problems", [])
        result["sections"] = values.get("sections", [])
        result["old"] = result["old"] or result["sections"]
        show_result(slot, result)
    st.session_state["result"] = result | {"done": True}


def cross_check_box(result):
    """Womit die Regeln nicht einverstanden sind, im Wortlaut, und was sie nicht prüfen konnten"""
    law, amendments, _ = result["source"]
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


def show_result(slot, result):
    """Zwischenstand (ohne Bedienelemente) oder fertiges Ergebnis"""
    instructions, done = result["instructions"], result["done"]
    with slot.container():
        if not instructions:
            st.warning("Im Änderungsgesetz wurde keine Änderung gefunden. Der Gesetzestext bleibt, wie er ist.")
            for problem in result["problems"]:
                st.warning(problem)
            if done:
                cross_check_box(result)
            return
        failed = sum(problem.startswith("Nicht eingearbeitet") for problem in result["problems"])
        total = f"{len(instructions)} {'Änderung' if len(instructions) == 1 else 'Änderungen'}"
        if not done:
            st.progress(1 - result["open"] / len(instructions), f"{total}, davon {result['open']} offen …")
        elif failed:
            st.warning(f"{total}, davon {failed} nicht eingearbeitet")
        else:
            st.success(f"{total} eingearbeitet")
        for problem in result["problems"]:
            st.warning(problem)
        if not done:
            st.html(tree.render(result["old"], result["sections"]))
            return
        cross_check_box(result)
        law_tab, command_tab = st.tabs(["Gesetzestext", f"Änderungsbefehle ({len(instructions)})"])
        with law_tab:
            compare(result["old"], result["sections"], result["problems"])
            name = law_name(result["source"][0])
            st.download_button("Neue Fassung speichern", join_law(name, result["sections"]),
                               filename(name, "_neue_Fassung.txt"))
            missing = f"**Nicht eingearbeitete Änderungen ({failed}) fehlen in der Datei.** " if failed else ""
            st.caption(missing + "Enthalten sind Name, Gliederung und Paragraphen, nicht aber Vorspann und Inhaltsübersicht.")
        with command_tab:
            st.caption(f"Gelesen von {result['model']}")
            for item in instructions:
                with st.expander(f"{OPERATIONS[item.operation]}: {item.paragraph} {item.selector}"):
                    for label, text, kind in (
                        ("Nach" if item.operation == "insert" else "Bisher", item.oldvalue, None if item.operation == "insert" else "del"),
                        ("Überschrift", item.title, "ins"), ("Neu", item.newvalue, "ins"),
                    ):
                        if text:
                            st.html(f'<div class="law one"><b>{label}:</b> {markup([(kind, text)])}</div>')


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
    st.download_button("Als Textdatei speichern", result.text, "aenderungsgesetz.txt")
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
