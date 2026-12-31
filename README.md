# LawMerger
Contribution to Munich Hacking Legal Hackathon

Final solution is a Streamlit-App (my first one), which shows the user the current values for the LangGraph-State.
You can also compare the original version with the modified version.

Please install the packages from requirements.txt before running the application.


You can start the application with `streamlit run app.py`.
Connect a provider in the sidebar under "Anbieter verbinden". The app checks the key and stores it in `.env`.
Or put it there yourself: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY` and/or `DEEPINFRA_API_TOKEN`.

## What it does

Choose the task in the sidebar, then a demo law or "Eigener Text" to paste your own:

- **Änderungsgesetz einarbeiten**: law + amendment → new version, read by a language model or by fixed rules (no API key needed, only the usual
  wordings, and no second reading as a check). Laws may count sections (§) or articles (Grundgesetz, EGBGB).
- **Änderungsgesetz erstellen**: edit the law, get the amending commands ("In § 2 Satz 1 wird das Wort … ersetzt"). This needs no
  language model and no API key. Every draft is checked by applying it to the old version again, which has to give exactly the new version.
- **Methoden vergleichen**: measure how correctly methods and language models apply an amendment (see below).

If you paste an act that amends several laws, the articles that name your law are preselected, and you can pick several. A warning appears if the
act amends a different law. If parts come into force at different dates (amendment.py), you choose the date and only what is in force by then is applied.

The result can be worked on without calling a model again:

- Commands that could not be applied are listed first, with the current text of the section and a form to correct them.
- Every command can be rejected, changed or added by hand. The new version is always rebuilt from the old law.
- "Synopse herunterladen" exports both versions side by side as Word or PDF (synopsis.py).
- "Nächste Änderung einarbeiten" takes the new version as the old law for the next amendment.

After a model has applied an amendment, the rules in rules.py read it a second time without a model. Sections where they get a different text
are reported as a hint and can be compared. The text itself is never changed by this check, and sections the rules cannot read are named.

The first two tasks show the old law as a tree (section, paragraph, sentence, number, letter) with badges on every changed node. They also show
both versions side by side, as marked-up text, or the new version alone. The amendment has its own tree (article, number, letter, new wording)
with a badge for the kind of each command.

## Datasets

"Als Datensatz sichern" keeps law, amendment and new version in the list or exports them as a ZIP. "Datensätze verwalten" in the sidebar
imports such a ZIP, exports all your own datasets at once and deletes single ones. A ZIP holds one folder per dataset with `law.txt`
and optionally `changes.txt` and `expected.txt`, the same layout as `demo/`. Your own datasets are stored in `datensaetze/`, which git ignores.

## Comparing methods and models

"Methoden vergleichen" runs every combination of method, model and law and compares the result with the known new version (`expected.txt`).

| Method | Who reads the amendment | Who changes the text |
| --- | --- | --- |
| Regeln (rules.py) | code | code |
| Modell liest (graph.py) | model, the rules only add hints | code, asks the model only if a place is ambiguous |
| Modell schreibt | model, only sees the sections named in the current part | model |

- **Richtig**: share of the required text changes that were made exactly as in the official version. Doing nothing scores 0 %.
- **Fehlerfrei**: laws that match the official version word for word.
- **Unbemerkt falsch**: runs with errors but without any warning.
- A run in which the model itself fails (e.g. it hits its output limit) counts as wrong. Outages of the provider do not count.

Results are kept in `vergleiche/` (git ignores it). Your own datasets take part if they contain all three texts. To add a method, add an
entry to `METHODS` in benchmark.py. From the shell: `python benchmark.py [provider/model-id ...] [case ...]` (this calls the API).

## Switching the language model

Pick a model in the sidebar, or type any other one as `provider/model-id` (e.g. `groq/openai/gpt-oss-20b`).
Providers are `anthropic`, `openai`, `groq` and `deepinfra`. To add a model to the list permanently, add a line to `MODELS` in providers.py.

## Demo cases

Each folder in `demo/` is one case: `law.txt` (old version), `changes.txt` (amendment) and `expected.txt` (official result).
Add a folder with these three files and it shows up in the app.

There are three groups. `KNOWN` in demo.py lists the nine laws the rules and the prompt were developed on:

| Case | What it covers |
| --- | --- |
| nachweisg | large case, more than 20 changes in four sections |
| nachweisg-kurz | a single replacement |
| hag | two replacements in one sentence |
| arbzg | whole subsection rewritten |
| akkstelleg | replacement, then a new sentence in between |
| muschg | sentence appended, words inserted |
| schvg | words replaced, inserted and deleted, two sections |
| wpo | words deleted, sentence repealed |
| jarbschg | new section (§ 1a), two sections rewritten, heading changed |

The amendments are from the Viertes Bürokratieentlastungsgesetz (BGBl. 2024 I Nr. 323), the expected results from
gesetze-im-internet.de, the old versions from github.com/bundestag/gesetze. Most laws are excerpts, and so is the amendment in `wpo`.

In `nachweisg`, four words of the official text follow the spelling of the old version, because the two sources differ there.

The other laws were drawn at random (fixed seed) from the acts of 2025 and 2026 in the Bundesgesetzblatt, one law per amending act:

- `FIRST_DRAW` in demo.py, 28 laws from draws 1 to 100. Rules and code were improved on them afterwards.
- 27 laws from draws 101 to 200. The code was frozen before they were drawn, so the comparison in BAUSTELLEN.md shows how the methods do on
  unseen texts. The errors found there are fixed by now, so the next independent comparison needs a new draw.

Old and new version are the consecutive states in github.com/QuantLaw/gesetze-im-internet, the amendment is the text from recht.bund.de.
A draw was kept only if

- the old version is the state named in the first sentence of the amendment,
- only sections change, no annexes, tables or tables of contents, and the amendment has at most 9000 characters,
- all commands are already in force in the new version (two laws of the first draw dropped out here).

In the second draw, `grestg`, `marktowmeldv` and `uklag` were left out because another act had changed the same sections.

Long laws are cut to the changed sections and their neighbours. Corrected by hand or by rule: `uzwg` ("Schusswaffen" as in the
Bundesgesetzblatt), `sgg` (an empty "(5) (weggefallen)" kept), `hkrimdaprv` (heading of § 6 as in the Bundesgesetzblatt), a footnote of the PDF
removed from the amendment in `awaffv` and `eu_ewrhwv`, and in `sgb_14`, `rheinschpersev`, `zo-_rzte` and `seg` a section that another act changed.

`python -m unittest` runs the tests without API calls.

## Workflow


The workflow looks like this:
![LangGraph-Workflow](graph.png)

load_original splits the law into its sections. This and every edit of the law text is done by plain code (lawtext.py).
The amendment goes to the model part by part: amendment.py splits it at articles and numbers, long numbers also at letters. In load_instructions
the model turns one part into a list of single instructions. Each is routed to the node for its operation (change, drop, insert), then the next
part is read. If a run breaks off, the app continues with the part where it stopped. finish runs the checks on the complete text.

A node finds the place by subsection, sentence and wording. Only if that is not unique, the model is asked to quote the passage,
and the quote has to occur exactly once in the law. So the model never writes law text itself:
everything outside the changed passage stays as it was. What cannot be placed is left alone and listed as a warning.

The way back (draft.py) compares both versions by subsection, sentence, number and word, and writes one command per difference.
If a command does not lead exactly to the new version, or too much of a passage changed, the whole passage is rewritten instead.
