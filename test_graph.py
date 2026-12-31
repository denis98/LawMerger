"""Tests ohne API-Aufrufe: python -m unittest"""
import datetime
import html
import io
import json
import os
import re
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from langchain_community.chat_models.deepinfra import ChatDeepInfra
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq

from streamlit.testing.v1 import AppTest

import amendment
import benchmark
import datasets
import demo
import draft
import graph
import lawtext
import providers
import rules
import synopsis
import tree
import view

LAW = """Testgesetz

§ 1\tEins
\t(1) Alt ist gut. Am 16. Dezember gilt Abs. 2 Satz 1. Rot und rot:
\t1. Apfel,
\t2. Birne.
\tDer Rest bleibt.
\t(2) Zweiter Absatz.

§ 2\tZwei
\tEinziger Satz.
"""
ABSATZ_1 = "(1) Alt ist gut. Am 16. Dezember gilt Abs. 2 Satz 1. Rot und rot:\n1. Apfel,\n2. Birne.\nDer Rest bleibt."
ORIGINAL = {"1": f"{ABSATZ_1}\n(2) Zweiter Absatz.", "2": "Einziger Satz."}


def fake_run(instructions, locations=(), model_id="groq/x", finish="stop", amendments=None):
    """Lässt den Graphen mit festen Antworten laufen; liefert Ergebnis und Aufrufe (Klasse, Modell). Der erste Abschnitt bringt alle Befehle."""
    calls = []
    reading, locating = iter([{"instructions": instructions}]), iter(locations)
    if amendments is None:
        # Der Anfang folgt keiner Regel, damit die Gegenprobe zu diesen erfundenen Texten schweigt.
        amendments = "Testbefehle: " + " ".join(f"„{i.get(k)}“" for i in instructions for k in ("oldvalue", "newvalue", "title") if i.get(k))

    def generate(self, messages, *args, **kwargs):
        calls.append((type(self).__name__, self.model_name))
        answer = next(locating) if "Du bestimmst Fundstellen" in messages[0].content else next(reading, {"instructions": []})
        return ChatResult(generations=[ChatGeneration(
            message=AIMessage(json.dumps(answer)), generation_info={"finish_reason": finish}
        )])

    keys = {"GROQ_API_KEY": "test", "DEEPINFRA_API_TOKEN": "test"}
    state = {"text": LAW, "original": LAW, "amendments": amendments, "instructions": [], "sections": [], "problems": []}
    with patch.dict(os.environ, keys), patch.object(ChatGroq, "_generate", generate), patch.object(ChatDeepInfra, "_generate", generate):
        result = graph.app.invoke(state, config=providers.model_config(model_id))
    return result, calls


def instruction(operation, paragraph="§ 1", selector="", **values):
    return {"law": "G", "paragraph": paragraph, "selector": selector, "operation": operation, **values}


class GraphTest(unittest.TestCase):
    def check(self, expected, *instructions, locations=(), problems=0):
        """expected: nur die Paragraphen, die sich ändern. Alle anderen müssen zeichengleich bleiben."""
        result, calls = fake_run(list(instructions), locations)
        self.assertEqual({lawtext.paragraph_key(s.identifier): s.content for s in result["sections"]}, {**ORIGINAL, **expected})
        self.assertEqual(len(result["problems"]), problems, result["problems"])
        self.assertEqual(len(calls), 1 + len(locations))
        return result

    def test_model_is_used_for_every_call(self):
        for model_id, cls in (("groq/openai/x", "ChatGroq"), ("deepinfra/meta/y", "ChatDeepInfra")):
            where = {"passages": ["Rot und rot:"]}
            _, calls = fake_run([instruction("change", selector="Absatz 1 Einleitung", newvalue="Neu:")], [where], model_id)
            self.assertEqual(calls, [(cls, model_id.partition("/")[2])] * 2)

    def test_change(self):
        one = ORIGINAL["1"]
        self.check({"1": one.replace("Alt ist", "Neu ist")}, instruction("change", "§\u202f1 Absatz 1", "Absatz 1 Satz 1", oldvalue="Alt", newvalue="Neu"))
        self.check({"1": one.replace("Zweiter Absatz.", "Ganz neu.")}, instruction("change", selector="Absatz 2 Satz 1", newvalue="Ganz neu."))
        self.check({"1": f"{ABSATZ_1}\n(2) Neu."}, instruction("change", selector="Absatz 2", newvalue="(2) Neu."))
        result = self.check({"2": "Alles neu."}, instruction("change", "§ 2", newvalue="§ 2\nNeue Überschrift\nAlles neu."))
        self.assertEqual(result["sections"][1].title, "Neue Überschrift")
        self.assertEqual(self.check({}, instruction("change", "§ 2", title="Nur Titel"))["sections"][1].title, "Nur Titel")

    def test_place_written_differently(self):
        one = ORIGINAL["1"]
        self.check({"2": "(1) Eins.\n(2) Neu.\n(3) Zwei."}, instruction("change", "§ 2", newvalue="(1) Eins.\n(2) Zwei."),
                   instruction("insert", "§ 2", "nach Absatz 1", newvalue="(2) Neu."), instruction("change", "§ 2", "Nummer 2", oldvalue="(2)", newvalue="(3)"))
        for old in ("", "Alt"):
            self.check({"1": one.replace("Alt ist", "Alt neu ist")}, instruction("insert", selector="Absatz 1 Satz 1 nach dem Wort „Alt“", oldvalue=old, newvalue="neu"))

    def test_drop(self):
        one = ORIGINAL["1"]
        self.check({"1": one.replace("Alt ist gut. ", "")}, instruction("drop", selector="Absatz 1 Satz 1"))
        self.check({"1": one.replace(" und rot", "")}, instruction("drop", selector="Absatz 1 Satz 3", oldvalue="und rot"))
        self.check({"1": f"{ABSATZ_1}\n(2) (weggefallen)"}, instruction("drop", selector="Absatz 2"))
        self.check({"2": "(weggefallen)"}, instruction("drop", "§ 2"))

    def test_insert(self):
        one = ORIGINAL["1"]
        self.check({"1": one.replace("gut.", "gut. Neu.")}, instruction("insert", selector="nach Absatz 1 Satz 1", newvalue="Neu."))
        self.check({"1": one.replace("Birne.", "Birne.\nNeu.")}, instruction("insert", selector="nach Absatz 1 Satz 3", newvalue="Neu."))
        self.check({"1": one + " Neu."}, instruction("insert", selector="am Ende von Absatz 2", newvalue="Neu."))
        self.check({"1": one.replace("Alt ist", "Alt immer ist")}, instruction("insert", selector="Absatz 1 Satz 1", oldvalue="Alt", newvalue="immer"))
        self.check({"1": one + "\n(3) Neu."}, instruction("insert", selector="Absatz 3", newvalue="(3) Neu."))
        self.check({"1a": "Ganz neu."}, instruction("insert", "§ 1a", title="Eins a", newvalue="Ganz neu."))
        self.check({"1a": "Ganz neu."}, instruction("insert", "§ 1", "nach § 1", newvalue="§ 1a\nEins a\nGanz neu."))
        self.check({"1": one.replace("gut.", "gut. Neu.")}, instruction("insert", selector="nach Absatz 1 Satz 1", oldvalue="Satz 1", newvalue="Neu."))
        self.check({"1": one.replace("Abs. 2 Satz 1.", "Abs. 2 Satz 1 und 3.")}, instruction("insert", selector="Absatz 1 Satz 2", oldvalue="Satz 1", newvalue="und 3"))

    def test_new_subsections_as_separate_commands(self):
        """Modelle machen aus „die folgenden Absätze 2 und 3“ zwei Befehle."""
        self.check({"1": f"{ABSATZ_1}\n(2) N.\n(3) M.\n(4) Zweiter Absatz."},
                   instruction("insert", selector="Absatz 2", newvalue="(2) N."), instruction("insert", selector="Absatz 3", newvalue="(3) M."),
                   instruction("change", selector="Absatz 2", oldvalue="(2)", newvalue="(4)"))

    def test_several_sentences_are_restated_once(self):
        self.check({"1": ABSATZ_1.replace("Alt ist gut. Am 16. Dezember gilt Abs. 2 Satz 1.", "Neu.") + "\n(2) Zweiter Absatz."},
                   instruction("change", selector="Absatz 1 Satz 1 und 2", newvalue="Neu."))

    def test_several_units_joined_by_und(self):
        """Das „d“ in „und“ ist kein Buchstabe d."""
        self.check({"1": ORIGINAL["1"].replace("1. Apfel,\n2. Birne.", "1. Kiwi,\n2. Nuss.")},
                   instruction("change", selector="Absatz 1 Nummern 1 und 2", newvalue="1. Kiwi,\n2. Nuss."))

    def test_numbers_missing_from_the_place(self):
        """Nennt das Modell nur den Absatz, der neue Text aber Nummer 1, ginge sonst die Einleitung verloren."""
        result, _ = fake_run([instruction("change", selector="Absatz 1", newvalue="1. Neu.")], amendments="Absatz 1 Nummer 1 wird ersetzt: „1. Neu.“")
        self.assertEqual((result["sections"][0].content, len(result["problems"])), (ORIGINAL["1"], 1))

    def test_place_reported_as_words(self):
        """„Nummer 1 wird gestrichen“: Manche Modelle nennen die Nummer als Wörter statt als Stelle."""
        for one, two, new in (("Nummer 1", "Nummer 2", "Nummer 1"), ("Nummer 1", "(2)", "(1)")):
            result, _ = fake_run([instruction("drop", selector="Absatz 1", oldvalue=one),
                                  instruction("change", selector="Absatz 1 Nummer 2", oldvalue=two, newvalue=new)],
                                 amendments="Nummer 1 wird gestrichen. Nummer 2 wird zu Nummer 1.")
            self.assertIn("rot:\n1. Birne.\nDer Rest", result["sections"][0].content)
            self.assertEqual(result["problems"], [])
        # „1“ kann der Absatz oder die Nummer sein. Lieber melden als den ganzen Absatz streichen.
        result, _ = fake_run([instruction("drop", selector="Absatz 1", oldvalue="1")], amendments="Nummer 1 wird gestrichen.")
        self.assertEqual((result["sections"][0].content, len(result["problems"])), (ORIGINAL["1"], 1))
        # In Anführungszeichen und im Text vorhanden: dann sind es Wörter.
        self.check({"1": ORIGINAL["1"].replace("Satz 1", "Satz 3")}, instruction("change", selector="Absatz 1", oldvalue="Satz 1", newvalue="Satz 3"))

    def test_renumber_after_insert(self):
        self.check(
            {"1": ORIGINAL["1"].replace("2. Birne.", "2. Kiwi,\n3. Birne.")},
            instruction("insert", selector="Absatz 1, nach Nummer 1", newvalue="2. Kiwi,"),
            instruction("change", selector="Absatz 1 Nummer 2", oldvalue="2.", newvalue="3."),
        )
        self.check(
            {"1": f"{ABSATZ_1}\n(2) Dritter."},
            instruction("insert", selector="Absatz 3", newvalue="(3) Dritter."),
            instruction("drop", selector="Absatz 2"),
            instruction("change", selector="Absatz 3", oldvalue="(3)", newvalue="(2)"),
        )

    def test_numbers_are_found_without_the_model(self):
        one = ORIGINAL["1"]
        self.check({"1": one.replace("Birne", "Kiwi")}, instruction("change", selector="Absatz 1 Satz 3 Nummer 2", newvalue="Kiwi."))
        self.check({"1": one.replace("1. Apfel,\n", "")}, instruction("drop", selector="Absatz 1 Nummer 1"))
        self.check({"1": one.replace("Birne.", "Birne,")}, instruction("change", selector="Absatz 1 Nummer 2 am Ende", oldvalue=".", newvalue=","))
        self.check({"1": one.replace("1. Apfel", "1. Kiwi,\n1. Apfel")}, instruction("insert", selector="vor Absatz 1 Nummer 1", newvalue="1. Kiwi,"))
        self.check({"1": one.replace("(1) Alt", "(1) Neu. Alt")}, instruction("insert", selector="vor Absatz 1 Satz 1", newvalue="Neu."))
        # Zwei Aufzählungen im Absatz: "Nummer 1" allein ist mehrdeutig.
        two = "A gilt:\n1. a,\n2. b.\nB gilt:\n1. c,\n2. d."
        self.assertFalse(lawtext.scope(two, "Nummer 1")[1])
        self.assertEqual([two[slice(*s)] for s in lawtext.scope(two, "Satz 2 Nummer 1")[0]], ["1. c,"])
        self.check(
            {"1": f"{ABSATZ_1}\n(2) Neu.\n(3) Zweiter Absatz."},
            instruction("insert", selector="Absatz 2", newvalue="(2) Neu."),
            instruction("change", selector="Absatz 2", oldvalue="(2)", newvalue="(3)"),
        )

    def test_unclear_changes_are_reported_and_leave_the_text_alone(self):
        for bad in (
            instruction("change", "§ 9", oldvalue="a", newvalue="b"),
            instruction("change", selector="Absatz 7", oldvalue="Alt", newvalue="b"),
            instruction("change", selector="Absatz 1 Satz 9", oldvalue="Alt", newvalue="b"),
            instruction("change", selector="Satz 1", oldvalue="Alt", newvalue="b"),
            instruction("change", oldvalue="Alt", newvalue="b"),
            instruction("change", selector="Absatz 1", oldvalue="fehlt", newvalue="b"),
            instruction("insert", selector="Absatz 1", newvalue="Neu."),
            instruction("change", "§ 2", oldvalue="2.", newvalue="3."),
        ):
            self.check({}, bad, problems=1)
        # Mehrdeutig und das Modell nennt zweimal einen unbrauchbaren Ausschnitt.
        self.check({}, instruction("change", selector="Absatz 1", oldvalue="2", newvalue="5"),
                   locations=[{"passages": ["erfunden"]}] * 2, problems=1)

    def test_each(self):
        self.check({"1": ORIGINAL["1"].replace("Abs. 2 Satz 1. Rot und rot:\n1. Apfel,\n2.", "Abs. 5 Satz 1. Rot und rot:\n1. Apfel,\n5.")},
                   instruction("change", selector="Absatz 1 Sätze 2 und 3", oldvalue="2", newvalue="5", each=True))

    def test_warnings(self):
        change = instruction("change", "§ 2", oldvalue="Einziger", newvalue="Neuer")
        result, _ = fake_run([change], amendments="„Einziger“ durch „Neuer“, „Vergessenes Zitat“")
        self.assertIn("Vergessenes Zitat", result["problems"][0])
        result, _ = fake_run([change], amendments="„Einziger“ durch „Anderer“")
        self.assertTrue(any("nicht wörtlich" in p for p in result["problems"]))
        result, _ = fake_run([instruction("insert", "§ 2", "Absatz 2", newvalue="(2) Neu.")])
        self.assertIn("nicht fortlaufend", result["problems"][0])

    def test_cut_off_answer_aborts(self):
        with self.assertRaisesRegex(RuntimeError, "Ausgabelimit"):
            fake_run([instruction("drop", "§ 2")], finish="length")

    def test_model_config_rejects_bad_input(self):
        for bad in ("", "groq", "groq/", "mistral/x"):
            with self.assertRaises(ValueError):
                providers.model_config(bad)
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}), self.assertRaises(ValueError):
            providers.model_config("groq/x")


class ProviderTest(unittest.TestCase):
    """Die echten Pakete von Anthropic und OpenAI gegen einen Server auf diesem Rechner"""

    def setUp(self):
        self.requests, self.reply, self.stop = [], json.dumps({"instructions": [instruction("change", selector="Absatz 1 Satz 1", oldvalue="Alt", newvalue="Neu")]}), None
        test = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, body, kind="application/json"):
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                key = self.headers.get("x-api-key") or self.headers["authorization"].removeprefix("Bearer ")
                status = {"gut": 200, "beschränkt": 403, "kaputt": 500}.get(key, 401)
                self.send(status, json.dumps({"data": [], "object": "list", "has_more": False, "first_id": None, "last_id": None} if status == 200 else {"error": {"message": key}}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                test.requests.append((self.path, body))
                if test.stop == "leer":
                    return self.send(400, json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "Your credit balance is too low"}}).encode())
                self.send(200, *(test.claude(body) if "messages" in self.path else test.gpt(body)))

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"
        env = patch.dict(os.environ, {"ANTHROPIC_API_KEY": "gut", "ANTHROPIC_BASE_URL": self.url, "OPENAI_API_KEY": "gut", "OPENAI_BASE_URL": f"{self.url}/v1"})
        env.start()
        self.addCleanup(env.stop)

    def claude(self, body):
        events = [
            {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                                                  "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 30, "output_tokens": 1}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": "s"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": self.reply}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": self.stop or "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 12}},
            {"type": "message_stop"}]
        return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode(), "text/event-stream"

    def gpt(self, body):
        part = {"type": "refusal", "refusal": "nein"} if self.stop == "refusal" else {"type": "output_text", "text": self.reply, "annotations": []}
        cut = self.stop == "max_tokens"
        return (json.dumps({
            "id": "r", "object": "response", "created_at": 0, "model": body["model"], "error": None, "status": "incomplete" if cut else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if cut else None, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "output": [{"type": "reasoning", "id": "d", "summary": []}, {"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": [part]}],
            "usage": {"input_tokens": 30, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 12, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 42},
        }).encode(),)

    MODELS = {"anthropic/claude-opus-5-6": "/v1/messages", "openai/gpt-6.2-sol": "/v1/responses"}

    def attempt(self, model):
        return benchmark.attempt("Modell liest", model, {"law": LAW, "changes": "In § 1 Absatz 1 Satz 1 wird „Alt“ durch „Neu“ ersetzt.", "expected": ""})

    def test_both_read_an_amendment(self):
        for model, path in self.MODELS.items():
            run = self.attempt(model)
            self.assertEqual((run["error"], run["problems"], run["tokens"]), ("", [], 42), model)
            self.assertEqual(run["sections"][0]["content"], ORIGINAL["1"].replace("Alt ist", "Neu ist"))
            sent, body = self.requests[-1]
            self.assertEqual((sent, body["model"]), (path, model.partition("/")[2]))
            # Beide APIs lehnen temperature bei neuen Modellen ab.
            self.assertNotIn("temperature", body)
        self.assertIs(body["store"], False)

    def test_incomplete_and_refused_answers_stop_the_run(self):
        for model in self.MODELS:
            for self.stop, message in (("max_tokens", "unvollständig"), ("refusal", "verweigert")):
                run = self.attempt(model)
                self.assertIn(message, run["error"])
                self.assertFalse(run["outage"])

    def test_empty_account_is_not_the_models_fault(self):
        self.stop = "leer"
        self.assertTrue(self.attempt("anthropic/claude-opus-5-6")["outage"])

    def test_connect(self):
        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder) / ".env"
            env.write_text("GROQ_API_KEY=bleibt\n")
            here = {name: p._replace(api=p.api and f"{self.url}/v1") for name, p in providers.PROVIDERS.items()}
            with patch.object(providers, "ENV", env), patch.object(providers, "PROVIDERS", here):
                for provider in here:
                    for bad in ("", "falsch", "kaputt", "mit leer", "umläut"):
                        with self.assertRaises(ValueError):
                            providers.connect(provider, bad)
                self.assertEqual(env.read_text(), "GROQ_API_KEY=bleibt\n")
                providers.connect("anthropic", " gut\n")
                self.assertEqual((os.environ["ANTHROPIC_API_KEY"], env.read_text()), ("gut", "GROQ_API_KEY=bleibt\nANTHROPIC_API_KEY='gut'\n"))

    def test_missing_package_is_explained(self):
        with patch.dict("sys.modules", {"anthropic": None}):
            self.assertIn("pip install", self.attempt("anthropic/claude-opus-5-6")["error"])


class SecondOpinionTest(unittest.TestCase):
    AMENDMENT = "§ 1 wird wie folgt geändert:\n1. In Absatz 1 Satz 1 wird das Wort „Alt“ durch das Wort „Neu“ ersetzt.\n2. Absatz 1 Satz 2 wird aufgehoben."
    CHANGE = instruction("change", selector="Absatz 1 Satz 1", oldvalue="Alt", newvalue="Neu")
    DROP = instruction("drop", selector="Absatz 1 Satz 2")

    def problems(self, *instructions, amendments=AMENDMENT):
        return fake_run(list(instructions), amendments=amendments)[0]["problems"]

    def test_agreement_is_silent(self):
        self.assertEqual(self.problems(self.CHANGE, self.DROP), [])

    def test_missed_command_without_a_quote(self):
        problem, = self.problems(self.CHANGE)
        self.assertRegex(problem, "^Bitte prüfen, § 1: .*anderen Wortlaut.*Am 16. Dezember.*Nach den Regeln")

    def test_untouched_section(self):
        text = self.AMENDMENT + "\n§ 2 wird aufgehoben."
        problem, = self.problems(self.CHANGE, self.DROP, amendments=text.replace("§ 1 wird", "1. § 1 wird").replace("\n1. In", "\na) In").replace("\n2. Abs", "\nb) Abs").replace("\n§ 2", "\n2. § 2"))
        self.assertRegex(problem, "^Bitte prüfen, § 2: Hier wurde nichts geändert")

    def test_invented_command(self):
        problem, = self.problems(self.CHANGE, self.DROP, instruction("drop", "§ 2"))
        self.assertRegex(problem, "^Bitte prüfen, § 2: Hier wurde etwas geändert")

    def test_no_command_read_at_all(self):
        result, _ = fake_run([], amendments="§ 1 Absatz 1 Satz 2 wird aufgehoben.")
        self.assertEqual([s.content for s in result["sections"]], [*ORIGINAL.values()])
        self.assertRegex(result["problems"][0], "^Bitte prüfen, § 1: Hier wurde nichts geändert")

    def test_silent_where_the_rules_are_unsure(self):
        text = "§ 1 wird wie folgt geändert:\n1. Absatz 1 Satz 2 wird aufgehoben.\n2. Absatz 2 wird sinngemäß angepasst."
        self.assertEqual(self.problems(instruction("drop", "§ 1", "Absatz 2 Satz 1"), amendments=text), [])
        sections = graph.parse_original_law({"original": LAW})["sections"]
        self.assertEqual(rules.second_opinion(LAW, text, sections), ([], ["§ 1"]))

    def test_failure_keeps_the_result(self):
        with patch.object(rules, "merge", side_effect=KeyError("x")):
            result, _ = fake_run([self.CHANGE], amendments=self.AMENDMENT)
        self.assertIn("Neu ist", result["sections"][0].content)
        self.assertIn("ausgefallen", result["problems"][0])


class LawTextTest(unittest.TestCase):
    def test_paragraph_key(self):
        for text, key in (("§ 2", "2"), ("§\u202f2", "2"), ("§ 2 Absatz 1", "2"), ("§ 1a", "1a"), ("§§ 47", "47")):
            self.assertEqual(lawtext.paragraph_key(text), key)

    def test_references_at_line_start_are_no_headings(self):
        text = "G\n\n§ 1\tEins\n§ 2 Absatz 1 gilt.\n\n§ 2\tZwei\nText.\n"
        self.assertEqual(lawtext.split_law(text), [("§ 1", "Eins", "§ 2 Absatz 1 gilt.", ""), ("§ 2", "Zwei", "Text.", "")])

    def test_split_law_from_website(self):
        text = """Gesetz\nInhaltsübersicht\nAbschnitt 1\nAnfang\n§ 1 Eins\n§ 2 Zwei\n\nAbschnitt 1\nAnfang
Nichtamtliches Inhaltsverzeichnis\n§ 1 Eins\nText.\nAbschnitt 2 gilt nicht.\nAbschnitt 2\nEnde\n§ 2\nZwei\n(1) Text.\n"""
        self.assertEqual(lawtext.split_law(text), [
            ("§ 1", "Eins", "Text.\nAbschnitt 2 gilt nicht.", "Abschnitt 1\nAnfang"), ("§ 2", "Zwei", "(1) Text.", "Abschnitt 2\nEnde"),
        ])
        # Gespeichert und wieder eingelesen ist es dasselbe Gesetz.
        sections = draft.sections_of(text)
        saved = lawtext.join_law("Gesetz", sections)
        self.assertTrue(saved.startswith("Gesetz\n\nAbschnitt 1\nAnfang\n\n§ 1 Eins\nText."))
        self.assertEqual(draft.sections_of(saved), sections)
        for case in demo.CASES:
            sections = draft.sections_of(demo.load(case)["original"])
            self.assertEqual(draft.sections_of(lawtext.join_law("G", sections)), sections, case)

    def test_split_articles(self):
        text = "Artikel 1\nÄnderung des A\nArtikel 2\nÄnderung des B\nArtikel 1\nÄnderung des A\n§ 1 wird aufgehoben.\nArtikel 2\nÄnderung des B\n§ 2 wird aufgehoben."
        self.assertEqual([name for name, _ in lawtext.split_articles(text)], ["Artikel 1 · Änderung des A", "Artikel 2 · Änderung des B"])
    def test_diff(self):
        old = "(1) Der Antrag ist schriftlich bei der Behörde zu stellen.\n(2) Er ist kostenlos."
        new = "(1) Der Antrag ist in Textform bei der Behörde zu stellen. Neu.\n(2) Er ist kostenlos.\n(3) Ende."
        before, after = lawtext.diff(old, new)
        self.assertEqual(["".join(text for _, text in side) for side in (before, after)], [old, new])
        self.assertEqual([text for changed, text in before if changed], ["schriftlich "])
        self.assertEqual([text for changed, text in after if changed], ["in Textform ", "Neu.", "\n(3) Ende."])
        self.assertEqual(lawtext.diff(old, old)[1], [(False, old)])
        self.assertEqual(lawtext.diff("", new), ([], [(True, new)]))

    def test_missing_sentences(self):
        law = "In den Sätzen 1 und 2 wird jeweils die Angabe „Satz 2“ durch die Angabe „Satz 7“ ersetzt."
        self.assertEqual(len(lawtext.missing_sentences(law, [("Absatz 4 Satz 1", "Satz 2")])), 1)
        for complete in ([("Absatz 4 Sätze 1 und 2", "Satz 2")], [("Satz 1", "Satz 2"), ("Satz 2", "Satz 2")]):
            self.assertEqual(lawtext.missing_sentences(law, complete), [])

    def test_sentences(self):
        text = ORIGINAL["1"]
        _, start, end = lawtext.subsections(text)[0]
        self.assertEqual([text[slice(*s)] for s in lawtext.sentences(text, start, end)], [
            "Alt ist gut.", "Am 16. Dezember gilt Abs. 2 Satz 1.", "Rot und rot:\n1. Apfel,\n2. Birne.", "Der Rest bleibt.",
        ])

    def test_sentences_abbreviations(self):
        for expected in (
            ["Dies gilt nach § 3 i. V. m. § 4 des Gesetzes.", "Satz zwei."],
            ["Es sind 5 Mio. Euro i. S. d. Gesetzes, z. B. Zinsen.", "Satz zwei."],
            ["Vgl. § 3 a. F. des Gesetzes, u. a. Absatz 2.", "Satz zwei."],
            # Hier endet der Satz, obwohl davor etwas Kurzes steht.
            ["Es gilt für Dienste ähnlicher Art.", "Satz zwei."],
            ["Es gilt Nummer 1 Buchstabe d.", "Satz zwei."],
        ):
            text = " ".join(expected)
            self.assertEqual([text[slice(*s)] for s in lawtext.sentences(text, 0, len(text))], expected)

    def test_sentences_ordinals_and_items(self):
        for expected in (
            ["Wer das 67. Lebensjahr vollendet, gilt als alt.", "Satz zwei."],
            ["Es gilt die Regel des 2. Abschnitts.", "Satz zwei."],
            ["Es gilt Satz 2.", "Dies ist neu."],
            # Sätze in einem Aufzählungsglied zählen nicht zum Absatz.
            ["Es gilt:\n1. Eins. Dies ist neu. Und das.\n2. Zwei:\na) A.\nb) B.\nDas gehört zu 2.\n3. Drei.", "Satz zwei:\n1. Wieder eins.", "Satz drei."],
        ):
            text = "\n".join(expected)
            self.assertEqual([text[slice(*s)] for s in lawtext.sentences(text, 0, len(text))], expected)


class DraftTest(unittest.TestCase):
    """draft() prüft sich selbst: failed nennt die Paragraphen, bei denen die Befehle nicht die neue Fassung ergeben."""

    def commands(self, *edits, law=LAW):
        new = law
        for old, text in edits:
            self.assertIn(old, new)
            new = new.replace(old, text, 1)
        result = draft.draft(law, new, "Testgesetz")
        self.assertEqual((result.failed, result.hints), ([], []))
        return result.text.split("wird wie folgt geändert:\n", 1)[-1]

    def test_wording(self):
        for old, new, command in (
            ("Alt ist", "Neu ist", "In § 1 Absatz 1 Satz 1 wird das Wort „Alt“ durch das Wort „Neu“ ersetzt."),
            ("Alt ist", "Alt immer noch ist", "In § 1 Absatz 1 Satz 1 werden nach dem Wort „Alt“ die Wörter „immer noch“ eingefügt."),
            ("Rot und rot", "Rot", "In § 1 Absatz 1 Satz 3 werden die Wörter „und rot“ gestrichen."),
            ("Abs. 2 Satz 1", "Abs. 2 Satz 4", "In § 1 Absatz 1 Satz 2 wird die Angabe „Satz 1“ durch die Angabe „Satz 4“ ersetzt."),
            ("Birne.", "Kiwi.", "In § 1 Absatz 1 Satz 3 Nummer 2 wird das Wort „Birne“ durch das Wort „Kiwi“ ersetzt."),
            ("Alt ist gut. ", "", "§ 1 Absatz 1 Satz 1 wird aufgehoben."),
            ("ist gut.", "ist gut. Neu.", "Nach § 1 Absatz 1 Satz 1 wird folgender Satz eingefügt:\n„Neu.“"),
            ("Zweiter Absatz.", "Zweiter Absatz. Neu.", "Dem § 1 Absatz 2 wird folgender Satz angefügt:\n„Neu.“"),
            ("Zweiter Absatz.", "Hier steht etwas anderes.", "§ 1 Absatz 2 wird wie folgt gefasst:\n„(2) Hier steht etwas anderes.“"),
            ("§ 2\tZwei", "§ 2\tDrei", "Die Überschrift des § 2 wird wie folgt gefasst:\n„Drei“"),
            ("§ 2\tZwei\n\tEinziger Satz.\n", "", "§ 2 wird aufgehoben."),
            ("§ 2\tZwei", "§ 1a\tNeu\nText.\n\n§ 2\tZwei", "Nach § 1 wird folgender § 1a eingefügt:\n„§ 1a\nNeu\nText.“"),
            ("Einziger", "„Echter“", "In § 2 wird das Wort „Einziger“ durch das Wort „‚Echter‘“ ersetzt."),
        ):
            self.assertEqual(self.commands((old, new)), command)

    def test_renumbering(self):
        self.assertEqual(self.commands(("\t(2) Zweiter", "\t(2) Neu.\n\t(3) Zweiter")),
                         "1. Nach Absatz 1 wird folgender Absatz 2 eingefügt:\n„(2) Neu.“\n2. Der bisherige Absatz 2 wird Absatz 3.")
        self.assertEqual(self.commands(("1. Apfel,\n\t2. Birne.", "1. Apfel,\n\t2. Kiwi,\n\t3. Birne.")),
                         "1. Nach Satz 3 Nummer 1 wird folgende Nummer 2 eingefügt:\n„2. Kiwi,“\n2. In Satz 3 wird die bisherige Nummer 2 Nummer 3.")
        self.assertIn("Der Wortlaut wird Absatz 1.",
                      self.commands(("\tEinziger Satz.", "\t(1) Einziger Satz.\n\t(2) Neu.")))

    def test_repeated_words(self):
        law = "G\n\n§ 1 A\nNach Satz 2 gilt dies und nach Satz 2 gilt das.\n"
        self.assertEqual(self.commands(("Satz 2", "Satz 7"), ("Satz 2", "Satz 7"), law=law),
                         "In § 1 wird jeweils die Angabe „Satz 2“ durch die Angabe „Satz 7“ ersetzt.")
        self.assertEqual(self.commands(("dies und nach Satz 2", "dies und nach Satz 7"), law=law),
                         "In § 1 werden die Wörter „nach Satz 2“ durch die Wörter „nach Satz 7“ ersetzt.")

    def test_nothing_changed_and_hints(self):
        self.assertEqual(draft.draft(LAW, LAW.replace("\t", " ")).text, "")
        self.assertEqual(len(draft.draft(LAW, LAW.replace("Testgesetz", "Anderer Name")).hints), 1)
        with self.assertRaises(ValueError):
            draft.draft("kein Paragraph", LAW)

    def test_demo_cases_there_and_back(self):
        for case in demo.CASES:
            old = demo.load(case)["original"]
            new = {lawtext.paragraph_key(i): f"{i}\t{t}\n{c}" for i, t, c, _ in lawtext.split_law(old)}
            new |= {lawtext.paragraph_key(i): f"{i}\t{text.rstrip()}" for i, text in demo.expected(case).items()}
            result = draft.draft(old, "\n\n".join(new[key] for key in sorted(new, key=lawtext.order)), draft.law_name(old))
            self.assertTrue(result.text, case)
            self.assertEqual(result.failed, [], case)


class TreeTest(unittest.TestCase):
    def nodes(self, *edits):
        """Alle Knoten mit eigener Änderung als (Name, Art, neuer Name) und die Gesamtzahl für § 1"""
        new = LAW
        for old, text in edits:
            self.assertIn(old, new)
            new = new.replace(old, text, 1)
        root = tree.compare(*(tree.parse(draft.sections_of(law)[0]) for law in (LAW, new)))

        def walk(node):
            return [(node.name, node.status, node.renamed)] * bool(node.status or node.renamed) + [x for kid in node.kids for x in walk(kid)]
        return walk(root), root.count

    def test_structure(self):
        root = tree.parse(draft.sections_of(LAW)[0])
        self.assertEqual([kid.name for kid in root.kids], ["Absatz 1", "Absatz 2"])
        self.assertEqual([kid.name for kid in root.kids[0].kids], ["Satz 1", "Satz 2", "Satz 3", "Satz 4"])
        self.assertEqual([kid.name for kid in root.kids[0].kids[2].kids], ["Nummer 1", "Nummer 2"])

    def test_changes_are_marked_at_the_deepest_node(self):
        self.assertEqual(self.nodes(), ([], 0))
        self.assertEqual(self.nodes(("Birne", "Kiwi")), ([("Nummer 2", "changed", "")], 1))
        self.assertEqual(self.nodes(("Alt ist gut. ", "")), ([("Satz 1", "gone", ""), ("Satz 2", "", "Satz 1"), ("Satz 3", "", "Satz 2"), ("Satz 4", "", "Satz 3")], 1))
        self.assertEqual(self.nodes(("Alt ist gut.", "Alt ist gut. Neu ist es.")), ([("Satz 2", "new", ""), ("Satz 2", "", "Satz 3"), ("Satz 3", "", "Satz 4"), ("Satz 4", "", "Satz 5")], 1))
        self.assertEqual(self.nodes(("\t(2) Zweiter", "\t(2) Ganz neu.\n\t(3) Zweiter")), ([("Absatz 2", "new", ""), ("Absatz 2", "", "Absatz 3")], 2))

    def test_render(self):
        law = LAW.replace("§ 2", "Abschnitt 2\nEnde\n§ 2")
        old, new = draft.sections_of(law), draft.sections_of(law.replace("Birne", "<Kiwi>").replace("Zwei\n", "Drei\n"))
        page = tree.render(old, new, unresolved={"2": 1})
        for part in ("<ins>&lt;Kiwi&gt;.</ins>", "Abschnitt 2 · Ende", "Überschrift geändert", "1 nicht eingearbeitet", "1 Änderung"):
            self.assertIn(part, page)
        self.assertNotIn("<details open", tree.render(old, new, tree.NONE))
        self.assertIn("<del>Birne.</del>", tree.render(old, old[1:]))
        self.assertNotIn('class="tag', tree.render(old, old))
        for case in demo.CASES:
            sections = draft.sections_of(demo.load(case)["original"])
            text = re.sub(r"<[^>]+>", " ", tree.render(sections, sections, tree.ALL))
            for section in sections:
                for word in re.sub(r"^(\d+[a-z]*\.|\(\d+[a-z]*\)) ", "", section.content.rsplit("\n", 1)[-1]).split()[-3:]:
                    self.assertIn(html.escape(word), text, case)


class AmendmentTreeTest(unittest.TestCase):
    def rows(self, text):
        """Je Glied: Bezeichnung und Badges"""
        page = tree.render_amendment(text)
        return [(name, re.findall(r'<span class="tag[^>]*>([^<]*)', rest)) for name, rest in
                re.findall(r'<span class="name">([^<]*)</span>(.*?)(?=<div|</div>|</summary>)', page)]

    def test_structure_and_badges(self):
        self.assertEqual(self.rows("Artikel 5\nÄnderung des X-Gesetzes\nDas X-Gesetz vom\n22. Dezember 2020 wird wie folgt geändert:\n"
                                   "1. § 1 wird wie folgt geändert:\na) In Absatz 1 wird Satz 2 aufgehoben.\n"
                                   "b) Folgender Absatz wird angefügt:\n„(3) Es gilt:\n1. dies,\n2. das.“\n"
                                   "c) Die bisherigen Absätze 3 und 4 werden die Absätze 4 und 5.\n"
                                   "d) Nummer 2 wird Nummer 3 und das Wort „x“ wird gestrichen.\n2. § 2 wird aufgehoben."),
                         [("Nummer 1", ["4 Befehle"]), ("Buchstabe a", ["aufgehoben"]), ("Buchstabe b", ["eingefügt"]),
                          ("Buchstabe c", ["umnummeriert"]), ("Buchstabe d", ["gestrichen", "umnummeriert"]), ("Nummer 2", ["aufgehoben"])])

    def test_quotes_are_marked_by_their_role(self):
        for text, kinds in (
            ("Das Wort „A“ wird durch das Wort „B“ ersetzt.", ["del", "ins"]),
            ("Nach dem Wort „A“ werden die Wörter „B“ und „C“ eingefügt.", [None, "ins", "ins"]),
            ("Die Wörter „A“ werden gestrichen und nach der Angabe „B“ wird das Wort „C“ eingefügt.", ["del", None, "ins"]),
            ("Das Gesetz, geändert durch Artikel 6 des Gesetzes, wird geändert: Das Wort „A“ wird gestrichen.", ["del"]),
        ):
            self.assertEqual([kind for kind, part in tree.split_quotes(text)[0] if "„" in part], kinds, text)
        self.assertEqual(tree.split_quotes("Satz 1 wird gefasst:\n„§ 4\nÜber\nEin\nSatz.\n1. x“")[1], [("ins", "„§ 4\nÜber\nEin Satz.\n1. x“")])

    def test_no_word_is_lost(self):
        squeeze = lambda text: re.sub(r"\s|·", "", text)
        for case in demo.CASES:
            changes = re.sub(r"^(?:Bundesgesetzblatt|Seite \d).*$", "", demo.load(case)["amendments"], flags=re.M)
            page = re.sub(r'<span class="tag.*?</span>|<[^>]+>', "", tree.render_amendment(changes))
            plain = re.sub(rf"^\s*{lawtext.ENUM}\s", "", changes, flags=re.M)
            for word in plain.split():
                self.assertIn(html.escape(word), page, case)
            for quote in re.findall(tree.QUOTE, changes):
                self.assertIn(squeeze(html.escape(quote)), squeeze(page), case)
        self.assertIn("<ins>„&lt;b&gt;“</ins>", tree.render_amendment("Das Wort „a“ wird durch „<b>“ ersetzt."))


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


class DatasetTest(unittest.TestCase):
    DATA = {"law": LAW, "changes": "§ 2 wird aufgehoben.", "expected": "§ 1\tEins\nÄnderung."}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = patch.object(datasets, "FOLDER", Path(folder.name) / "datensaetze")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_export_and_import(self):
        both = {"Mein Gesetz": self.DATA, "Übung": {"law": LAW}}
        self.assertEqual(datasets.unpack(datasets.pack(both)), (both, []))

    def test_save_never_overwrites(self):
        self.assertEqual(datasets.save("A", self.DATA), "A")
        self.assertEqual(datasets.save("A", self.DATA), "A")
        self.assertEqual(datasets.save("A", {"law": LAW}), "A (2)")
        self.assertEqual(datasets.names(), ["A", "A (2)"])
        self.assertEqual(datasets.load("A"), self.DATA)
        datasets.delete("A")
        datasets.delete("..")
        self.assertEqual(datasets.names(), ["A (2)"])

    def test_foreign_archives(self):
        found, skipped = datasets.unpack(zipped({
            "law.txt": LAW.encode("cp1252"), "__MACOSX/x/law.txt": "x", "außen/innen/LAW.txt": "\ufeff" + LAW.replace("\n", "\r\n"),
            "ohne/changes.txt": "x", "leer/law.txt": "nichts", "bild.png": "x",
        }), "Mein Paket.zip")
        self.assertEqual(found, {"Mein Paket": {"law": LAW}, "innen": {"law": LAW}})
        self.assertEqual(len(skipped), 2)
        for bad in (b"kein zip", zipped({"bild.png": "x"})):
            with self.assertRaises(ValueError):
                datasets.unpack(bad)
        with patch.object(datasets, "MAX_BYTES", 10), self.assertRaisesRegex(ValueError, "zu groß"):
            datasets.unpack(zipped({"a/law.txt": LAW}))

    def test_names_stay_inside_the_folder(self):
        for name in ("../../weg", "/etc/x", "..", "", "a\\b", "x" * 300):
            self.assertRegex(datasets.clean(name), r"^[^./\\][^/\\]{0,79}$")
        found, _ = datasets.unpack(zipped({"../../weg/law.txt": LAW}))
        self.assertEqual(list(found), ["weg"])


class ViewTest(unittest.TestCase):
    def test_modes(self):
        old = draft.sections_of(LAW)
        new = draft.sections_of(LAW.replace("Alt ist", "<b>Neu</b> ist"))
        page, hidden = view.render(old, new, only_changed=True)
        self.assertEqual(hidden, 1)
        self.assertIn("<del>Alt</del> ist gut.", page)
        self.assertIn("<ins>&lt;b&gt;Neu&lt;/b&gt;</ins> ist gut.", page)
        self.assertNotIn("Einziger Satz", page)
        self.assertIn("<del>Alt</del> <ins>&lt;b&gt;Neu&lt;/b&gt;</ins> ist gut.", view.render(old, new, view.INLINE)[0])
        self.assertNotRegex(view.render(old, new, view.CLEAN)[0], "<del>|<ins>|badge")
        self.assertEqual(view.markup(view.merged("Es ist alt.", "Es ist neu.")), "Es ist <del>alt.</del> <ins>neu.</ins>")

    def test_lines_are_indented_by_level(self):
        page = view.lines([(None, "(1) A:\n1. b\na) c\naa) d\nEnde")])
        self.assertEqual([part[:3] for part in page.split('class="line ')[1:]], ["in0", "in1", "in2", "in3", "in1"])
        self.assertIn('class="line in0"><div class="no">1. </div>', view.lines([(None, "1. b")]))

    def test_moved_subsection_stays_beside_its_counterpart(self):
        self.assertEqual(view.pairs("(1) Eins ist da.\n(2) Zwei ist da.", "(1) Eins ist da.\n(2) Neu.\n(3) Zwei ist da."),
                         [("(1) Eins ist da.", "(1) Eins ist da."), ("", "(2) Neu."), ("(2) Zwei ist da.", "(3) Zwei ist da.")])


class AppTestCase(unittest.TestCase):
    def test_own_law_survives_switching_views(self):
        at = AppTest.from_file("app.py", default_timeout=20).run()
        at.sidebar.selectbox[0].select("Eigener Text").run()
        at.text_area[0].input(LAW).run()
        at.sidebar.radio[0].set_value("Änderungsgesetz erstellen").run()
        self.assertEqual([area.value for area in at.text_area], [LAW, LAW])
        at.text_area[1].input(LAW.replace("Alt ist", "Neu ist")).run()
        self.assertIn("„Alt“ durch das Wort „Neu“ ersetzt", at.code[0].value)
        self.assertEqual((len(at.success), len(at.error), len(at.exception)), (1, 0, 0))
        at.sidebar.radio[0].set_value("Änderungsgesetz einarbeiten").run()
        self.assertEqual(at.text_area[0].value, LAW)


MANTEL = """Artikel 1
Änderung des Testgesetzes
Das Testgesetz wird wie folgt geändert:
1. In § 1 Absatz 1 Satz 1 wird das Wort „Alt“ durch das Wort „Neu“ ersetzt.
2. In § 1 Absatz 2 wird das Wort „Fünfter“ durch das Wort „Sechster“ ersetzt.
3. § 2 wird sinngemäß verschönert.
Artikel 2
Änderung des Nachweisgesetzes
Das Nachweisgesetz wird wie folgt geändert:
1. § 7 wird aufgehoben.
Artikel 3
Weitere Änderung des Testgesetzes
In § 2 wird das Wort „Einziger“ durch das Wort „Letzter“ ersetzt.
Artikel 4
Inkrafttreten
(1) Dieses Gesetz tritt am 1. Januar 2025 in Kraft.
(2) Artikel 3 tritt am 1. Juli 2026 in Kraft.
"""


class SectionTest(unittest.TestCase):
    """Das Änderungsgesetz geht Abschnitt für Abschnitt ans Modell."""

    def test_nothing_gets_lost_when_dividing(self):
        found = amendment.parts(MANTEL)
        self.assertEqual([part.name for part in found][:4], ["Artikel 1 Nummer 1", "Artikel 1 Nummer 2", "Artikel 1 Nummer 3", "Artikel 2 Nummer 1"])
        for part in found[:3]:
            self.assertIn("Testgesetz", "".join(part.context))
        self.assertEqual(rules.merge({"original": LAW, "amendments": amendment.join(found)})["sections"], rules.merge({"original": LAW, "amendments": MANTEL})["sections"])

    def test_every_section_is_one_call_and_a_broken_run_continues(self):
        amendments = "\n".join(MANTEL.splitlines()[:5])
        first, second = instruction("change", selector="Absatz 1 Satz 1", oldvalue="Alt", newvalue="Neu"), instruction("change", selector="Absatz 2", oldvalue="Zweiter", newvalue="Sechster")
        prompts, answers = [], [first, RuntimeError("Netz weg"), second]

        def generate(self, messages, *args, **kwargs):
            prompts.append(messages[-1].content)
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return ChatResult(generations=[ChatGeneration(message=AIMessage(json.dumps({"instructions": [answer]})), generation_info={"finish_reason": "stop"})])

        with patch.dict(os.environ, {"GROQ_API_KEY": "test"}), patch.object(ChatGroq, "_generate", generate):
            config, last = providers.model_config("groq/x"), None
            with self.assertRaises(RuntimeError):
                for event in graph.app.stream({"original": LAW, "amendments": amendments}, config=config):
                    last = next(iter(event.values()))
            self.assertEqual((len(last["done"]), len(last["parts"])), (1, 1))
            result = graph.app.invoke(last, config=config)
        self.assertEqual(len(prompts), 3)
        self.assertNotIn("Fünfter", prompts[0])
        self.assertNotIn("„Alt“", prompts[2])
        self.assertEqual(result["sections"][0].content, ORIGINAL["1"].replace("Alt ist", "Neu ist").replace("Zweiter", "Sechster"))

    def test_minute_limit_is_awaited_but_not_the_daily_one(self):
        class Limit(Exception):
            status_code = 429

        for text, sleeps in (("Please try again in 2.5s", 1), ("Please try again in 20m3s", 0), ("insufficient_quota", 0)):
            with patch.dict(os.environ, {"GROQ_API_KEY": "test"}), patch.object(ChatGroq, "invoke", side_effect=[Limit(text), "gut"]), patch("time.sleep") as sleep:
                if sleeps:
                    self.assertEqual(providers.ask("x", providers.model_config("groq/x")), "gut")
                else:
                    self.assertRaises(Limit, providers.ask, "x", providers.model_config("groq/x"))
                self.assertEqual(sleep.call_count, sleeps)

    def test_law_of_the_amendment(self):
        self.assertEqual([amendment.fits(LAW, text) for _, text in lawtext.split_articles(MANTEL)], [True, False, True])
        self.assertIn("Nachweisgesetz", amendment.foreign(LAW, lawtext.split_articles(MANTEL)[1][1]))
        self.assertEqual(amendment.foreign(LAW, lawtext.split_articles(MANTEL)[0][1]), "")

    def test_version_of_a_day(self):
        force = amendment.in_force(MANTEL)
        self.assertEqual([day.isoformat() for day in sorted(force.dates)], ["2025-01-01", "2026-07-01"])
        text, later = amendment.as_of(MANTEL, force, min(force.dates))
        self.assertNotIn("Letzter", text)
        self.assertIn("„Neu“", text)
        self.assertEqual([part.name for _, part in later], ["Artikel 3"])


GG = """Grundgesetz für die Bundesrepublik Deutschland

I.
Die Grundrechte

Art 1
(1) Die Würde des Menschen ist unantastbar. Artikel 2 gilt.
(2) Zwei.

Art 2
(1) Jeder hat Rechte.

II.
Der Bund

Art 20
Der Bund ist ein Bundesstaat.

Anlage 1 (zu Artikel 20)
Text der Anlage
"""


class ArticleTest(unittest.TestCase):
    """Gesetze, die Artikel statt Paragraphen zählen"""
    CHANGES = """Das Grundgesetz für die Bundesrepublik Deutschland wird wie folgt geändert:
1. In Artikel 1 Absatz 1 Satz 1 wird das Wort „unantastbar“ durch das Wort „heilig“ ersetzt.
2. Dem Artikel 2 wird folgender Absatz 2 angefügt:
„(2) Neu nach Artikel 5.“
3. Nach Artikel 2 wird folgender Artikel 2a eingefügt:
„Artikel 2a
(1) Beh.“
4. Artikel 20 wird aufgehoben."""
    RESULT = {"Art 1": "(1) Die Würde des Menschen ist heilig. Artikel 2 gilt.\n(2) Zwei.", "Art 2": "(1) Jeder hat Rechte.\n(2) Neu nach Artikel 5.",
              "Art 2a": "(1) Beh.", "Art 20": "(weggefallen)", "Anlage 1": "Text der Anlage"}

    def test_rules_and_draft_round_trip(self):
        done = rules.merge({"original": GG, "amendments": self.CHANGES})
        self.assertEqual(({s.identifier: s.content for s in done["sections"]}, done["problems"]), (self.RESULT, []))
        self.assertEqual(done["sections"][-3].identifier, "Art 2a")
        again = draft.draft(GG, lawtext.join_law("Grundgesetz für die Bundesrepublik Deutschland", done["sections"]), draft.law_name(GG))
        self.assertIn("Artikel 2a", again.text)
        self.assertEqual(again.failed, [])
        self.assertEqual({s.identifier: s.content for s in rules.merge({"original": GG, "amendments": again.text})["sections"]}, self.RESULT)

    def test_model_commands(self):
        steps = [graph.Step(graph.Instruction(**instruction("change", "Artikel 1", "Absatz 1 Satz 1", oldvalue="unantastbar", newvalue="heilig"))),
                 graph.Step(graph.Instruction(**instruction("insert", "Artikel 2a", newvalue="Artikel 2a\n(1) Beh."))),
                 graph.Step(graph.Instruction(**instruction("drop", "Artikel 20")))]
        done = graph.replay(GG, self.CHANGES, steps)
        self.assertEqual(({s.identifier: s.content for s in done["sections"]}, done["problems"]), ({**self.RESULT, "Art 2": "(1) Jeder hat Rechte."}, []))

    def test_paragraph_inside_an_article_is_never_guessed(self):
        done = rules.merge({"original": GG, "amendments": "In Artikel 1 § 5 Absatz 1 wird das Wort „Menschen“ gestrichen."})
        self.assertEqual((done["sections"][0].content, len(done["problems"])), (graph.parse_original_law({"original": GG})["sections"][0].content, 1))

    def test_annex_survives_changes_of_the_last_paragraph(self):
        law = "§ 1 Eins\nText.\n\n§ 2 Dauer\nZwei Jahre.\n\nAnlage (zu § 2)\nTabelle\n"
        for change in ("§ 2 wird aufgehoben.", "§ 2 wird wie folgt gefasst:\n„§ 2\nDauer\nDrei Jahre.“"):
            sections = rules.merge({"original": law, "amendments": change})["sections"]
            self.assertEqual((sections[-1].content, len(sections)), ("Tabelle", 3))
        self.assertEqual(sections[1].title, "Dauer")


class ReplayTest(unittest.TestCase):
    """Nachbearbeiten: ablehnen, berichtigen, ergänzen"""

    def test_reject_correct_and_add(self):
        steps = rules.merge({"original": LAW, "amendments": MANTEL.split("Artikel 2\n")[0]})["done"]
        self.assertEqual([step.open for step in steps], [False, True, True])
        hand = lambda *args, **values: graph.Step(graph.Instruction(**instruction(*args, **values)), origin="Hand")
        steps = [steps[0]._replace(accepted=False), hand("change", selector="Absatz 2", oldvalue="Zweiter", newvalue="Frei erfunden"), steps[2]._replace(accepted=False),
                 hand("insert", "§ 1a", title="Neu", newvalue="Mein Text.")]
        done = graph.replay(LAW, MANTEL, steps, second=True)
        self.assertEqual([(s.identifier, s.title) for s in done["sections"]], [("§ 1", "Eins"), ("§ 1a", "Neu"), ("§ 2", "Zwei")])
        self.assertEqual(done["sections"][0].content, ORIGINAL["1"].replace("Zweiter", "Frei erfunden"))
        # Was ein Mensch entschieden hat, stellt die Gegenprobe nicht wieder infrage.
        self.assertFalse([p for p in done["problems"] if "§ 1" in p], done["problems"])

    def test_impossible_input_by_hand_stays_open(self):
        for values in ({"selector": "Absatz 9", "newvalue": "x"}, {"selector": "((", "oldvalue": "(", "newvalue": "["}, {"paragraph": "", "newvalue": "x"}, {"paragraph": "§ 99", "newvalue": "x"}):
            done = graph.replay(LAW, "", [graph.Step(graph.Instruction(**instruction("change", **values)), origin="Hand")])
            self.assertTrue(done["done"][0].open, values)
            self.assertEqual([s.content for s in done["sections"]], list(ORIGINAL.values()))


class SynopsisTest(unittest.TestCase):
    def test_word_and_pdf_hold_both_versions(self):
        import docx
        old, new = draft.sections_of(LAW), rules.merge({"original": LAW, "amendments": MANTEL})["sections"]
        document = docx.Document(io.BytesIO(synopsis.word("Testgesetz", old, new, ["Achtung"])))
        rows = [[cell.text for cell in row.cells] for row in document.tables[0].rows]
        self.assertEqual(rows[0], [synopsis.OLD, synopsis.NEW])
        self.assertTrue(any("Alt ist gut" in left and "Neu ist gut" in right for left, right in rows))
        struck = {run.text: (run.font.strike, run.font.underline) for row in document.tables[0].rows for cell in row.cells for p in cell.paragraphs for run in p.runs}
        self.assertEqual((struck["Alt"], struck["Neu"]), ((True, False), (False, True)))
        self.assertIn("Achtung", [p.text for p in document.paragraphs])
        self.assertTrue(synopsis.pdf("Testgesetz", old, new).startswith(b"%PDF"))

    def test_only_changed_and_long_paragraphs(self):
        one = draft.sections_of(LAW)
        self.assertEqual(list(synopsis.table(one, one)), [])
        self.assertEqual(sum(row[0] == "head" for row in synopsis.table(one, one, only_changed=False)), 2)
        long = [s.model_copy(update={"content": "Ein sehr langer Satz ohne Ende. " * 250}) for s in one[:1]]
        self.assertTrue(synopsis.pdf("Lang", one, long).startswith(b"%PDF"))


class MergeViewTest(unittest.TestCase):
    """Der ganze Weg in der Oberfläche, mit festen Regeln und deshalb ohne Schlüssel"""

    def start(self, amendments):
        at = AppTest.from_file("app.py", default_timeout=20).run()
        at.sidebar.selectbox[0].select("Eigener Text").run()
        next(r for r in at.sidebar.radio if r.label.startswith("Wer liest")).set_value("Feste Regeln").run()
        at.text_area[0].input(LAW)
        return at.text_area[1].input(amendments).run()

    def click(self, at, label):
        next(b for b in at.button if b.label == label).click().run()
        self.assertEqual(len(at.exception), 0)
        return [s.content for s in at.session_state["result"]["sections"]] if "result" in at.session_state else None

    def test_merge_correct_reject_and_continue(self):
        at = self.start(MANTEL)
        self.assertEqual([title.split(" ·")[0] for title, _ in at.multiselect[0].value], ["Artikel 1", "Artikel 3"])
        one, two = ORIGINAL["1"].replace("Alt ist", "Neu ist"), "Letzter Satz."
        self.assertEqual(self.click(at, "Änderungen einarbeiten"), [one, two])
        self.assertIn("2 von 4 Änderungen eingearbeitet, 2 offen", at.warning[0].value)
        next(a for a in at.text_area if a.label == "Bisherige Wörter").input("Zweiter")
        fixed = one.replace("Zweiter", "Sechster")
        self.assertEqual(self.click(at, "Befehl einarbeiten"), [fixed, two])
        self.click(at, "Nicht übernehmen")
        self.assertIn("3 von 4 Änderungen eingearbeitet, 1 nicht übernommen", at.success[0].value)
        self.assertEqual(self.click(at, "Alle Eingriffe zurücknehmen"), [one, two])
        self.assertIsNone(self.click(at, "Nächste Änderung einarbeiten"))
        self.assertIn("Neu ist gut", at.text_area[0].value)
        self.assertEqual(at.text_area[1].value, "")
        self.assertEqual(self.click(at, "Zurück zur 1. Änderung"), [one, two])
        self.assertEqual([area.value for area in at.text_area[:2]], [LAW, MANTEL])

    def test_broken_model_run_continues_in_the_app(self):
        first, second = instruction("change", selector="Absatz 1 Satz 1", oldvalue="Alt", newvalue="Neu"), instruction("change", selector="Absatz 2", oldvalue="Zweiter", newvalue="Sechster")
        answers = [first, RuntimeError("Netz weg"), second]

        def generate(self, messages, *args, **kwargs):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return ChatResult(generations=[ChatGeneration(message=AIMessage(json.dumps({"instructions": [answer]})), generation_info={"finish_reason": "stop"})])

        with patch.dict(os.environ, {"GROQ_API_KEY": "test"}), patch.object(ChatGroq, "_generate", generate):
            at = self.start("\n".join(MANTEL.splitlines()[:5]))
            next(r for r in at.sidebar.radio if r.label.startswith("Wer liest")).set_value("Sprachmodell").run()
            next(t for t in at.sidebar.text_input if t.label.startswith("Anderes Modell")).input("groq/x").run()
            self.assertIsNone(self.click(at, "Änderungen einarbeiten"))
            self.assertIn("Netz weg", at.error[0].value)
            self.assertEqual(self.click(at, "Dort fortsetzen")[0], ORIGINAL["1"].replace("Alt ist", "Neu ist").replace("Zweiter", "Sechster"))
        self.assertEqual((answers, len(at.error)), ([], 0))

    def test_key_date(self):
        at = self.start(MANTEL)
        box = next(s for s in at.main.selectbox if s.label == "Fassung, die gilt ab")
        box.set_value(datetime.date(2025, 1, 1)).run()
        self.assertIn("Artikel 3 (ab 1. Juli 2026)", at.info[0].value)
        self.assertEqual(self.click(at, "Änderungen einarbeiten")[1], ORIGINAL["2"])

    def test_foreign_law_is_reported(self):
        at = self.start(lawtext.split_articles(MANTEL)[1][1])
        self.assertIn("Nachweisgesetz", " ".join(w.value for w in at.warning))


class DemoTest(unittest.TestCase):
    def test_cases_are_complete(self):
        for case in demo.CASES:
            state, target = demo.load(case), demo.expected(case)
            self.assertTrue(state["amendments"].strip(), case)
            self.assertTrue(target, case)



class RulesTest(unittest.TestCase):
    LAW = ("Gesetz\n§ 1 Eins\n(1) Alt ist gut. Neu ist besser.\n(2) Es gilt:\n1. rot,\n2. blau und\n3. grün.\n(3) Ende gut.\n"
           "§ 2 Zwei\nEin Satz. Noch ein Satz. Dritter Satz.")

    def merge(self, amendments):
        state = {"text": self.LAW, "original": self.LAW, "amendments": amendments, "instructions": [], "sections": [], "problems": []}
        result = rules.merge(state)
        return "\n".join(s.content for s in result["sections"]), result["problems"]

    def test_usual_wording(self):
        for amendments, old, new in (
            ("In § 1 Absatz 1 Satz 1 wird das Wort „Alt“ durch das Wort „Jung“ ersetzt.", "Alt ist", "Jung ist"),
            ("In § 1 Absatz 1 Satz 1 wird „Alt“ durch „Jung“ und in Satz 2 wird „Neu“ durch „Frisch“ ersetzt.", "Alt ist gut. Neu", "Jung ist gut. Frisch"),
            ("§ 1 Absatz 1 Satz 2 wird aufgehoben.", " Neu ist besser.", ""),
            ("In § 2 werden die Sätze 1 und 2 gestrichen.", "Ein Satz. Noch ein Satz. ", ""),
            ("In § 1 Absatz 2 Nummer 2 wird das Wort „und“ gestrichen.", "blau und", "blau"),
            ("In § 1 Absatz 2 Nummer 3 wird der Punkt am Ende durch ein Komma ersetzt.", "grün.", "grün,"),
            ("In § 1 Absatz 1 Satz 1 wird vor dem Wort „gut“ das Wort „sehr“ eingefügt.", "Alt ist gut", "Alt ist sehr gut"),
            ("§ 1 wird wie folgt geändert:\n1. In Absatz 2 Nummer 1 werden nach dem Wort „rot“ die Wörter „oder rosa“ eingefügt.", "rot,", "rot oder rosa,"),
            ("Dem § 1 Absatz 1 wird folgender Satz angefügt:\n„Das war es.“", "besser.", "besser. Das war es."),
            ("In § 1 wird nach Absatz 1 folgender Absatz 1a eingefügt:\n„(1a) Zwischen.“", "besser.\n", "besser.\n(1a) Zwischen.\n"),
            ("§ 1 Absatz 3 wird durch die folgenden Absätze 3 und 4 ersetzt:\n„(3) Drei.\n(4) Vier.“", "(3) Ende gut.", "(3) Drei.\n(4) Vier."),
        ):
            with self.subTest(amendments):
                self.assertIn(old, "\n".join(s.content for s in draft.sections_of(self.LAW)))
                text, problems = self.merge(amendments)
                self.assertEqual(problems, [])
                self.assertEqual(text, "\n".join(s.content for s in draft.sections_of(self.LAW)).replace(old, new, 1))

    def test_unknown_wording_is_reported_and_changes_nothing(self):
        for amendments in ("In § 1 ist das Wort „Alt“ tunlichst zu vermeiden.", "§ 1 Absatz 1 wird sinngemäß angepasst.",
                           "In § 1 Absatz 1 wird „Alt“ durch „Jung“ ersetzt und „gut“ bleibt."):
            text, problems = self.merge(amendments)
            self.assertEqual(text, "\n".join(s.content for s in draft.sections_of(self.LAW)))
            self.assertTrue(problems[0].startswith("Nicht eingearbeitet"))


class BenchmarkTest(unittest.TestCase):
    DATA = {"law": "G\n§ 1 A\nRot ist alt. Blau bleibt.\n§ 2 B\nWeiß.\n§ 3 C\nGrün.", "changes": "In § 1 Satz 1 wird das Wort „alt“ durch das Wort „neu“ ersetzt.",
            "expected": "G\n§ 1 A\nRot ist neu. Blau bleibt.\n§ 2 B\nWeiß.\n§ 3 C\nGrün."}

    def score(self, text):
        return benchmark.score(self.DATA, draft.sections_of(text))[:4]

    def test_score(self):
        self.assertEqual(self.score(self.DATA["expected"]), (1, 1, 0, []))
        self.assertEqual(self.score(self.DATA["law"]), (1, 0, 0, ["§ 1"]))
        self.assertEqual(self.score(self.DATA["expected"].replace("Weiß", "Schwarz")), (1, 1, 1, ["§ 2"]))
        self.assertEqual(self.score(self.DATA["expected"].split("§ 3")[0]), (1, 1, 1, ["§ 3"]))
        self.assertEqual(benchmark.score(self.DATA, []).right, 0)

    def test_compare_saves_and_keeps_errors_apart(self):
        def broken(state, config):
            raise RuntimeError("kaputt")
        methods = {"Regeln": benchmark.METHODS["Regeln"], "Kaputt": benchmark.Method("", broken, False),
                   "Nichts": benchmark.Method("", lambda state, config: {"sections": draft.sections_of(state["original"]), "problems": []}, False)}
        with tempfile.TemporaryDirectory() as folder, patch.object(benchmark, "FOLDER", Path(folder)), patch.object(benchmark, "METHODS", methods):
            *_, report = benchmark.compare(methods, ["groq/x"], {"Fall": self.DATA}, repeats=3)
            self.assertEqual(benchmark.load(benchmark.saved()[0]), report)
            rows = {row["Methode"]: row for row in benchmark.summary(report)}
            self.assertEqual(len(report["runs"]), 3)
        self.assertEqual((rows["Regeln"]["Richtig"], rows["Regeln"]["Fehlerfrei"]), (100, "1 von 1"))
        self.assertEqual((rows["Nichts"]["Richtig"], rows["Nichts"]["Unbemerkt falsch"]), (0, 1))
        # Ein gescheitertes Modell darf nicht besser dastehen als eines, das es versucht hat.
        self.assertEqual((rows["Kaputt"]["Richtig"], rows["Kaputt"]["Fehlerfrei"], rows["Kaputt"]["Abgebrochen"], rows["Kaputt"]["Unbemerkt falsch"]), (0, "0 von 1", 1, 0))

    def test_outages_do_not_count(self):
        def limited(state, config):
            raise ConnectionError("weg")
        methods = {"Weg": benchmark.Method("", limited, False)}
        with tempfile.TemporaryDirectory() as folder, patch.object(benchmark, "FOLDER", Path(folder)), patch.object(benchmark, "METHODS", methods):
            *_, report = benchmark.compare(methods, [], {"Fall": self.DATA})
            row, = benchmark.summary(report)
        self.assertEqual((row["Richtig"], row["Fehlerfrei"], row["Abgebrochen"]), (None, "0 von 0", 1))

    def test_subsection_in_the_paragraph_field_is_used(self):
        section = graph.LawSection(law="", identifier="§ 1", content="(1) Alt.\n(2) Bleibt.")
        inst = graph.Instruction(law="", paragraph="§ 1 Absatz 1", operation="change", newvalue="(1) Neu.")
        result = graph.process({"sections": [section], "instructions": [inst], "problems": [], "amendments": "„(1) Neu.“"}, graph.change)
        self.assertEqual((result["sections"][0].content, result["problems"]), ("(1) Neu.\n(2) Bleibt.", []))

    def test_whole_section_is_not_replaced_by_one_subsection(self):
        inst = graph.Instruction(law="", paragraph="§ 1", operation="change", newvalue="(1) Neu.")
        with self.assertRaises(lawtext.Unresolved):
            graph.change("(1) Alt.\n(2) Bleibt.", inst)

    def test_rules_on_the_demo_laws(self):
        for case in demo.KNOWN:
            data = datasets.read(demo.DEMO / case)
            result = rules.merge(demo.load(case))
            # In nachweisg fehlen dem alten Text die Nummern, das müssen die Regeln melden.
            self.assertEqual(benchmark.score(data, result["sections"]).perfect, not result["problems"], case)
            self.assertEqual(bool(result["problems"]), case == "nachweisg", case)

    def test_repealed_places_may_keep_a_placeholder(self):
        words = lambda title, content: benchmark.words(graph.LawSection(law="", identifier="§ 1", title=title, content=content), False)
        self.assertEqual(words("Titel", "1. a,\n2. (weggefallen)\n3. b."), words("Titel", "1. a,\n3. b."))
        self.assertEqual(words("Titel", "(weggefallen)"), words("(weggefallen)", ""))
        self.assertNotEqual(words("Titel", "1. a,\n2. alt"), words("Titel", "1. a,"))

    def merged(self, law, *commands, problems=0):
        """Regeln auf ein kleines Gesetz angewendet: {Paragraph: (Überschrift, Text)}"""
        text = "Artikel 1\nÄnderung des Testgesetzes\nDas Testgesetz vom 1. Januar 2000 (BGBl. I S. 1) wird wie folgt geändert:\n" + "\n".join(commands)
        result = rules.merge({"original": "Testgesetz\n\n" + law, "amendments": text})
        self.assertEqual(len(result["problems"]), problems, result["problems"])
        return {s.identifier: (s.title, s.content) for s in result["sections"]}

    def test_new_official_wording(self):
        """Seit 2025: „wird zu“, „wird durch den folgenden ... ersetzt“, „in der Angabe vor“"""
        law = "§ 1\tEins\n(1) A 5 gilt 5:\n1. x;\n2. y. Und z.\n3. w.\n(2) B.\n(3) C.\n\n§ 2\tZwei\nWeg.\n\n§ 3\tDrei\nBleibt."
        self.assertEqual(self.merged(law, "1. § 1 wird wie folgt geändert:",
            "a) In Absatz 1 in der Angabe vor Nummer 1 wird die Angabe „gilt“ durch die Angabe „galt“ ersetzt.",
            "b) Nach Absatz 1 Nummer 2 Satz 1 wird der folgende Satz eingefügt:\n„Neu.“",
            "c) Die Absätze 2 und 3 werden durch den folgenden Absatz 2 ersetzt:\n„(2) Das „neue“ D.“",
            "2. § 2 wird gestrichen.", "3. § 3 wird zu § 2.", "4. In der Überschrift zu § 1 wird die Angabe „Eins“ durch die Angabe „Erstens“ ersetzt."),
            {"§ 1": ("Erstens", "(1) A 5 galt 5:\n1. x;\n2. y. Neu. Und z.\n3. w.\n(2) Das „neue“ D."), "§ 2": ("Drei", "Bleibt.")})

    def test_several_sections_in_one_command(self):
        law = "§ 1\tEins\n(1) A alt.\n(2) B alt.\n\n§ 2\tZwei\n(1) C. D alt.\n(2) E alt.\n\n§ 3\tDrei\nF alt."
        self.assertEqual(self.merged(law, "In § 1 Absatz 2, § 2 Absatz 1 Satz 2 und § 3 wird jeweils die Angabe „alt“ gestrichen."),
            {"§ 1": ("Eins", "(1) A alt.\n(2) B."), "§ 2": ("Zwei", "(1) C. D.\n(2) E alt."), "§ 3": ("Drei", "F.")})

    def test_last_item_goes_on_after_its_letters(self):
        law = "§ 1\tEins\nStelle ist\n1. wer\na) x oder\nb) y\nals Amt tut,\n2. wer\na) x oder\nb) y\nals Person tut.\nSatz 1 gilt."
        self.assertEqual(self.merged(law, "§ 1 Satz 1 Nummer 1 und 2 wird durch die folgenden Nummern 1 und 2 ersetzt:\n„1. ein Amt,\n2. eine Person.“"),
            {"§ 1": ("Eins", "Stelle ist\n1. ein Amt,\n2. eine Person.\nSatz 1 gilt.")})
        # Ohne solches Vorbild gehört der Text hinter den Buchstaben zum Satz.
        law = "§ 1\tEins\nEs gilt, wenn\n1. A,\n2. B oder\na) x\nb) y\nvorliegt."
        self.assertEqual(self.merged(law, "§ 1 Nummer 2 wird durch die folgende Nummer 2 ersetzt:\n„2. C“"), {"§ 1": ("Eins", "Es gilt, wenn\n1. A,\n2. C\nvorliegt.")})

    def test_inserted_units_before_renumbering(self):
        law = "§ 1\tEins\n(1) A.\n(2) B:\n1. x,\n1a. y,\n1b. z.\n(3) C.\n\n§ 2\tZwei\nAlt."
        self.assertEqual(self.merged(law, "1. § 1 wird wie folgt geändert:", "a) Absatz 2 wird wie folgt geändert:",
            "aa) Nach Nummer 1 wird die folgende Nummer 1a eingefügt:\n„1a. neu,“.", "bb) Die bisherigen Nummern 1a und 1b werden zu den Nummern 1b und 1c.",
            "b) Nach Absatz 1 werden die folgenden Absätze 2 und 3 eingefügt:\n„(2) N.\n(3) M.“", "c) Die bisherigen Absätze 2 und 3 werden die Absätze 4 und 5.",
            "2. Nach § 1 wird der folgende § 2 eingefügt:\n„§ 2\nMitte\nNeu.“", "3. Der bisherige § 2 wird § 3."),
            {"§ 1": ("Eins", "(1) A.\n(2) N.\n(3) M.\n(4) B:\n1. x,\n1a. neu,\n1b. y,\n1c. z.\n(5) C."), "§ 2": ("Mitte", "Neu."), "§ 3": ("Zwei", "Alt.")})
        # Ohne Umnummerierung gibt es Nummer und Paragraph doppelt, das darf nicht still durchgehen.
        self.merged(law, "1. Nach § 1 Absatz 2 Nummer 1 wird die folgende Nummer 1a eingefügt:\n„1a. neu,“.", problems=1)
        self.merged(law, "1. Nach § 1 wird der folgende § 2 eingefügt:\n„§ 2\nMitte\nNeu.“", problems=1)

    def test_rules_report_their_gaps(self):
        for case in demo.CASES:
            result = rules.merge(demo.load(case))
            self.assertTrue(result["problems"] or benchmark.score(datasets.read(demo.DEMO / case), result["sections"]).perfect, case)

    def test_expected_versions_differ_only_where_the_amendment_says(self):
        for case in demo.CASES:
            data = datasets.read(demo.DEMO / case)
            old, new = ({s.identifier: (s.title, s.content) for s in draft.sections_of(data[field])} for field in ("law", "expected"))
            changed = [key for key in {*old, *new} if old.get(key) != new.get(key)]
            self.assertTrue(changed, case)
            for key in changed:
                self.assertRegex(data["changes"], rf"\b{key[2:]}\b", case)


if __name__ == "__main__":
    unittest.main()
