# Offene Baustellen

Stand: 30.12.2026. Gemessen mit `benchmark.py`: neun Gesetze, je zwei Läufe auf Groq (Regeln: ein Lauf, sie schwanken nicht).

| Methode | Modell | Fehlerfrei | Textstellen richtig | Unbemerkt falsch |
| --- | --- | --- | --- | --- |
| Modell liest, Code ändert | Qwen 3.8 27B | 18 von 18 | 100 % | 0 |
| Regeln | keins | 8 von 9 | 96,9 % | 0 |
| Modell liest, Code ändert | GPT-OSS 20B | 16 von 18 (1 abgebrochen) | 71,9 % | 0 |
| Modell liest, Code ändert | GPT-OSS 120B | 15 von 18 | 83,6 % | 0 |
| Modell schreibt | Qwen 3.8 27B | 14 von 18 | 92,2 % | 4 |
| Modell schreibt | GPT-OSS 20B | 14 von 18 (2 abgebrochen) | 58,6 % | 2 |
| Modell schreibt | GPT-OSS 120B | 12 von 18 | 89,8 % | 6 |

Zwei Läufe sind wenig: Bei GPT-OSS schwankt das Ergebnis von Messung zu Messung um ein bis zwei Gesetze.
Prompt und Code von „Modell liest“ sind an diesen neun Gesetzen und vor allem mit Qwen entstanden. Der Vorsprung dieser Kombination ist
deshalb wahrscheinlich zu hoch gemessen.

## Verfälscht das Ergebnis

1. **Das Modell kann beim Lesen des Änderungsgesetzes etwas übersehen oder falsch zuordnen.** Geprüft wird: jedes Zitat ist verwendet, neuer
   Text steht wörtlich im Änderungsgesetz, bei „jeweils“ sind alle Sätze genannt, Absätze sind fortlaufend nummeriert. Nicht erkannt
   wird zum Beispiel ein ausgelassenes „Satz 3 wird aufgehoben“, weil es kein Zitat enthält.
2. **Ergebnisse schwanken bei GPT-OSS** trotz Temperatur 0. Qwen war stabil.
3. **Nummern in mehreren Aufzählungen.** „Nummer 1“ findet jetzt der Code, außer ein Absatz hat zwei Aufzählungen und der Satz ist nicht
   genannt. Dann sucht weiterhin das Modell.
4. **`demo/nachweisg/law.txt` hat keine Aufzählungsnummern.** „Die bisherige Nummer 2 wird Nummer 3“ wird dort deshalb immer als nicht
   eingearbeitet gemeldet. Beim Vergleich zählen Nummern in diesen Paragraphen nicht mit, sonst überall.
5. **Eigene Texte:** Die App prüft nicht, ob das Änderungsgesetz überhaupt zum eingefügten Gesetz gehört. Gesetze mit Artikeln statt
   Paragraphen (Grundgesetz, EGBGB) gehen nicht. Silbentrennung aus kopierten PDFs („Vertrags-⏎bedingungen“) wird nicht aufgelöst.

## Änderungsgesetz erstellen

6. Artikelnummer, Datum, Fundstelle und letzte Änderung stehen als Platzhalter in eckigen Klammern im Text.
7. Eine neue Aufzählung in einem Satz oder Änderungen über mehrere Zeilen führen zur Neufassung des ganzen Satzes oder Absatzes.
8. Umbenannte Paragraphen („§ 5 wird § 6“) erscheinen als Neufassung oder Aufhebung und Einfügung. Änderungen an Gliederungsüberschriften,
   Gesetzesname und Inhaltsübersicht sind nicht enthalten, die App weist darauf hin.
9. Die Formulierungen folgen dem Vierten Bürokratieentlastungsgesetz, nicht geprüft gegen das Handbuch der Rechtsförmlichkeit.

## Bedienung

10. Die gespeicherte neue Fassung enthält Name, Gliederung und Paragraphen, aber weder Vorspann noch Inhaltsübersicht.

11. Datensätze liegen unverschlüsselt in `datensaetze/`, ohne Benutzerkonten. Wer die App im Netzwerk erreicht, sieht und löscht sie.
12. Das Feld zum Hochladen ist auf Englisch beschriftet, das gibt Streamlit so vor.

## Methoden vergleichen

13. **Neun Gesetze aus einem einzigen Änderungsgesetz** sind eine schmale Grundlage. Für belastbare Aussagen fehlen andere Mantelgesetze, längere
    Gesetze und Sonderfälle.
14. **Die Regeln sind an genau diesen Beispielen und an den selbst erzeugten Änderungsgesetzen entstanden.** Bei fremden Texten schneiden sie
    vermutlich schlechter ab. Unbekannte Formulierungen melden sie. „Die bisherigen Absätze 1a bis 5“ verstehen sie noch nicht.
15. Das Ausgabelimit liegt für alle Groq-Modelle bei 16384 Tokens, dem Höchstwert von Qwen. GPT-OSS könnte mehr.

## Modelle

16. **Der DeepInfra-Token in der `.env` wird abgelehnt** (`invalid_api_key`). Die drei DeepInfra-Modelle sind deshalb mit dem
    neuen Stand ungetestet.
17. `max_tokens` ist für DeepInfra fest auf 100000 gesetzt. Modelle mit kleinerem Kontextfenster dürften das ablehnen.

## Aufräumen

18. `.ipynb_checkpoints/`, `__pycache__/`, `data.pkl` und `inst.pkl` liegen im Repo. Die beiden Pickle-Dateien nutzt kein Code mehr.
19. Das Notebook enthält noch den alten Stand der Logik, `graph.py` ist maßgeblich.

## Behoben

- `requirements.txt` war nicht installierbar (zwei Versionen von ipython).
- Einfügungen brachen immer ab, weil `newvalue` nicht an das Prompt übergeben wurde.
- Beschreibungstexte der Datenfelder landeten als Gesetzesinhalt im Ergebnis, wenn ein Modell ein Feld wegließ.
- `§ 2` mit schmalem Leerzeichen oder als „§ 2 Absatz 1“ wurde nicht erkannt, die Änderung entfiel.
- Alter und neuer Text wurden vertauscht, weil das Prompt kein Format vorgab.
- Der Start brauchte Internet (Diagramm) und beide API-Keys.
- Das Modell schrieb den Gesetzestext ab und erfand dabei Paragraphen. Jetzt ändert nur noch Code den Text.
- Nicht zuordenbare Änderungen verschwanden still. Jetzt stehen sie als Hinweis in der App.
- Abgeschnittene Antworten wurden weiterverarbeitet. Jetzt bricht der Lauf mit Meldung ab.
- Neue Paragraphen, neue Überschriften und die genaue Einfügestelle gingen verloren.
- Nach etwa 32 Änderungen brach der Lauf ab. Die Grenze liegt jetzt bei etwa 330.
- Unterschiede zwischen bisheriger und neuer Fassung waren nicht markiert, eigene Texte nicht möglich.
- „Nach der Angabe ‚Absatz 1‘ wird … eingefügt“ landete an der falschen Stelle, wenn die Stelle selbst in Absatz 1 lag.
- Ein eingefügtes „§ 5“ wurde für die Überschrift eines neuen Paragraphen gehalten.
- Eine Inhaltsübersicht am Anfang eines Gesetzes und Überschriften wie „Abschnitt 2“ brachten die Zerlegung durcheinander.
