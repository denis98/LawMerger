# Offene Baustellen

Stand: 30.12.2026. Gemessen mit `benchmark.py` auf Groq, je zwei Läufe (Regeln: ein Lauf, sie schwanken nicht).

**Zweite Auslosung 2025/26:** 27 Gesetze aus 27 weiteren Änderungsgesetzen. Der Code war eingefroren, bevor sie gezogen wurden. Diese Tabelle
zeigt, was die Methoden bei fremden Texten leisten.

| Methode | Modell | Fehlerfrei | Textstellen richtig | Unbemerkt falsch |
| --- | --- | --- | --- | --- |
| Modell liest, Code ändert | Qwen 3.8 27B | 50 von 54 | 99,5 % | 2 |
| Regeln | keins | 24 von 27 | 98,0 % | 2 |
| Modell schreibt | Qwen 3.8 27B | 46 von 54 | 96,6 % | 8 |
| Modell liest, Code ändert | GPT-OSS 120B | 41 von 54 | 92,9 % | 4 |
| Modell schreibt | GPT-OSS 120B | 35 von 54 | 96,8 % | 19 |
| Modell liest, Code ändert | GPT-OSS 20B | 33 von 54 (5 abgebrochen) | 77,5 % | 2 |
| Modell schreibt | GPT-OSS 20B | 30 von 54 (8 abgebrochen) | 73,5 % | 16 |

Die Spalte „Unbemerkt falsch“ stammt in allen Tabellen aus der Zeit vor der Gegenprobe (Punkt 1).

Danach wurden die gefundenen Codefehler behoben (Punkt 16). Mit dem jetzigen Code schaffen die Regeln 26 von 27, „Modell liest“ mit Qwen in
einem Lauf über alle 64 Gesetze 62, ohne unbemerkte Fehler. Diese Werte sind zu gut, weil der Code die Gesetze jetzt kennt.

Am 31.12.2026 wurde „Modell liest“ mit Qwen nach dem Umbau auf abschnittsweises Lesen neu gemessen, ein Lauf je Gesetz: 60 von 64. Falsch waren die beiden
unlösbaren (Punkt 17) sowie `azv` und `muschg`, alle vier mit Hinweis. Für die letzten beiden wurde der Code danach angepasst, seitdem waren sie
in je drei Läufen richtig. Die übrigen Zeilen der Tabellen stammen noch aus der Zeit, als das Änderungsgesetz am Stück ans Modell ging.

**Erste Auslosung 2025/26:** 28 Gesetze, gemessen vor den Nachbesserungen. Seitdem Übungsmaterial.

| Methode | Modell | Fehlerfrei | Textstellen richtig | Unbemerkt falsch |
| --- | --- | --- | --- | --- |
| Modell schreibt | Qwen 3.8 27B | 52 von 56 | 96,8 % | 4 |
| Modell liest, Code ändert | Qwen 3.8 27B | 44 von 56 | 93,5 % | 2 |
| Regeln | keins | 20 von 28 | 74,7 % | 0 |
| Modell schreibt | GPT-OSS 20B | 39 von 56 (9 abgebrochen) | 69,4 % | 8 |
| Modell schreibt | GPT-OSS 120B | 36 von 56 (1 abgebrochen) | 91,7 % | 19 |
| Modell liest, Code ändert | GPT-OSS 120B | 35 von 56 | 84,9 % | 8 |
| Modell liest, Code ändert | GPT-OSS 20B | 33 von 56 | 85,2 % | 4 |

**Bürokratieentlastungsgesetz 2024:** die neun Gesetze, an denen Regeln, Prompt und Code entstanden sind. Diese Werte sind zu gut.

| Methode | Modell | Fehlerfrei | Textstellen richtig | Unbemerkt falsch |
| --- | --- | --- | --- | --- |
| Modell liest, Code ändert | Qwen 3.8 27B | 18 von 18 | 100 % | 0 |
| Regeln | keins | 8 von 9 | 96,9 % | 0 |
| Modell liest, Code ändert | GPT-OSS 20B | 16 von 18 (1 abgebrochen) | 71,9 % | 0 |
| Modell liest, Code ändert | GPT-OSS 120B | 15 von 18 | 83,6 % | 0 |
| Modell schreibt | Qwen 3.8 27B | 14 von 18 | 92,2 % | 4 |
| Modell schreibt | GPT-OSS 20B | 14 von 18 (2 abgebrochen) | 58,6 % | 2 |
| Modell schreibt | GPT-OSS 120B | 12 von 18 | 89,8 % | 6 |

## Verfälscht das Ergebnis

1. **Das Modell kann beim Lesen des Änderungsgesetzes etwas übersehen oder falsch zuordnen.** Geprüft wird: jedes Zitat ist verwendet, neuer
   Text steht wörtlich im Änderungsgesetz, bei „jeweils“ sind alle Sätze genannt, Absätze sind fortlaufend nummeriert. Dazu lesen die Regeln
   das Änderungsgesetz als Gegenprobe ein zweites Mal, Abweichungen erscheinen als Hinweis. Unentdeckt bleibt ein Fehler in Paragraphen, in
   denen die Regeln selbst etwas nicht verstehen (die App nennt sie), oder wenn beide denselben Fehler machen.
   Wirkung bei fremden Texten (Regeln auf dem damaligen Stand, alle drei Modelle): In der zweiten Auslosung meldet die Gegenprobe alle 8 bisher
   unbemerkt falschen Läufe und schlägt bei 6 von 124 richtigen falsch an, in der ersten sind es 8 von 14 und 4 von 112.
2. **Ergebnisse schwanken bei GPT-OSS** trotz Temperatur 0. Qwen war stabil.
3. **Nummern in mehreren Aufzählungen.** „Nummer 1“ findet jetzt der Code, außer ein Absatz hat zwei Aufzählungen und der Satz ist nicht
   genannt. Dann sucht weiterhin das Modell.
4. **`demo/nachweisg/law.txt` hat keine Aufzählungsnummern.** „Die bisherige Nummer 2 wird Nummer 3“ wird dort deshalb immer als nicht
   eingearbeitet gemeldet. Beim Vergleich zählen Nummern in diesen Paragraphen nicht mit, sonst überall.
5. **Eigene Texte:** Silbentrennung aus kopierten PDFs („Vertrags-⏎bedingungen“) wird nicht aufgelöst. Ob das Änderungsgesetz zum Gesetz gehört,
   prüft die App am Namen in der ersten Zeile. Steht dort nur eine Abkürzung oder kein Name, bleibt die Warnung aus.
6. **Gesetze mit Artikeln:** „Artikel 229 § 5“ (EGBGB) lässt sich nicht ansteuern und erscheint als offener Befehl. Geprüft ist das Einarbeiten nur an
   selbst geschriebenen Beispielen, nicht an einer amtlichen Änderung des Grundgesetzes.
7. **Anlagen** bleiben erhalten, aber Regeln und Entwurf ändern sie nicht. Der Entwurf weist darauf hin.
8. **Inkrafttreten:** Gelesen werden feste Daten und Fristen ab Verkündung. Andere Sätze („sobald der Rat …“) zeigt die App an, statt zu raten.

## Änderungsgesetz erstellen

9. Artikelnummer, Datum, Fundstelle und letzte Änderung stehen als Platzhalter in eckigen Klammern im Text.
10. Eine neue Aufzählung in einem Satz oder Änderungen über mehrere Zeilen führen zur Neufassung des ganzen Satzes oder Absatzes.
11. Umbenannte Paragraphen („§ 5 wird § 6“) erscheinen als Neufassung oder Aufhebung und Einfügung. Änderungen an Gliederungsüberschriften,
   Gesetzesname und Inhaltsübersicht sind nicht enthalten, die App weist darauf hin.
12. Die Formulierungen folgen dem Vierten Bürokratieentlastungsgesetz, nicht geprüft gegen das Handbuch der Rechtsförmlichkeit.

## Bedienung

13. Die gespeicherte neue Fassung enthält Name, Gliederung, Paragraphen und Anlagen, aber weder Vorspann noch Inhaltsübersicht. Das gilt auch,
    wenn sie zum Ausgangstext der nächsten Änderung wird.

14. Datensätze liegen unverschlüsselt in `datensaetze/`, ohne Benutzerkonten. Wer die App im Netzwerk erreicht, sieht und löscht sie.
    Er kann auch die Schlüssel der Anbieter ersetzen (nicht lesen) und auf deine Kosten Läufe starten.
15. Das Feld zum Hochladen ist auf Englisch beschriftet, das gibt Streamlit so vor.

## Methoden vergleichen

16. **Auch die zweite Auslosung ist jetzt Übungsmaterial.** An ihr fielen drei Fehler auf, die behoben sind: Der mittlere Paragraph in „§ 8 …,
    § 9 … und § 10 …“ ging verloren, „Nummer 1 und 2“ wurde nicht verstanden, und das letzte Aufzählungsglied endete zu früh, wenn nach seinen
    Buchstaben noch Text folgt. Für die nächste unabhängige Messung neu auslosen: 68 der 268 Änderungsgesetze sind noch ungenutzt.
    Nicht abgedeckt sind Anlagen, Tabellen, Inhaltsübersichten und Änderungen über 9000 Zeichen.
17. **Zwei Gesetze kann keine Methode nach Vorlage lösen.** `ukraineaufenth_v`: Das Änderungsgesetz widerspricht sich, Absatz 3 wird „ersetzt“, der
    bisherige Absatz 3 aber zu Absatz 4. `fmsakostv`: Im Änderungsgesetz fehlt der Schlusspunkt, die amtliche Fassung hat ihn ergänzt.
18. Das Ausgabelimit liegt für alle Groq-Modelle bei 16384 Tokens, dem Höchstwert von Qwen. GPT-OSS könnte mehr.

## Modelle

19. **Der DeepInfra-Token in der `.env` wird abgelehnt** (`invalid_api_key`). Die drei DeepInfra-Modelle sind deshalb mit dem
    neuen Stand ungetestet. Ein neuer lässt sich in der App unter „Anbieter verbinden“ eintragen.
20. `max_tokens` ist für DeepInfra fest auf 100000 gesetzt. Modelle mit kleinerem Kontextfenster dürften das ablehnen.
21. **Anthropic und OpenAI sind noch nicht mit einem echten Schlüssel gelaufen**, nur gegen einen nachgebauten Server in den Tests.
    Messwerte für Claude und GPT fehlen deshalb in den Tabellen oben.
22. Verweigert Claude oder GPT eine Antwort, bricht der Lauf ab. Ein Ausweichmodell ist absichtlich nicht eingestellt, sonst würde der Vergleich
    unbemerkt ein anderes Modell messen.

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
- Nach etwa 32 Änderungen brach der Lauf ab. Die Grenze liegt jetzt bei etwa 3300.
- Die seit 2025 übliche Amtssprache („wird durch den folgenden Absatz 3 ersetzt“, „werden zu den Nummern 17g und 17h“, „in der Angabe vor
  Nummer 1“, „§ 4 wird zu § 3“) verstanden die Regeln nur teilweise, der Code dahinter auch.
- Zwei neue Absätze in zwei Befehlen landeten an der falschen Stelle, neu gefasste Sätze mit Aufzählung vor der Absatznummer.
- Unterschiede zwischen bisheriger und neuer Fassung waren nicht markiert, eigene Texte nicht möglich.
- „Nach der Angabe ‚Absatz 1‘ wird … eingefügt“ landete an der falschen Stelle, wenn die Stelle selbst in Absatz 1 lag.
- Ein eingefügtes „§ 5“ wurde für die Überschrift eines neuen Paragraphen gehalten.
- Eine Inhaltsübersicht am Anfang eines Gesetzes und Überschriften wie „Abschnitt 2“ brachten die Zerlegung durcheinander.
- Ein fremdes Gesetz wurde ohne Warnung angenommen.
- Eine Anlage am Ende verschwand, wenn der letzte Paragraph aufgehoben oder neu gefasst wurde.
- „§ 2 Dauer“ in einer Zeile wurde samt Nummer zur Überschrift.
- Brach ein Lauf ab, war alles bis dahin Gelesene verloren.
