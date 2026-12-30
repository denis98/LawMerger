"""Demo-Fälle aus demo/. Bewertet werden sie in benchmark.py."""
from pathlib import Path

from lawtext import split_law

DEMO = Path(__file__).parent / "demo"
CASES = sorted(d.name for d in DEMO.iterdir() if d.is_dir())
# An diesen Gesetzen sind Regeln, Prompt und Code entstanden, ihre Werte sind zu gut.
KNOWN = ["akkstelleg", "arbzg", "hag", "jarbschg", "muschg", "nachweisg", "nachweisg-kurz", "schvg", "wpo"]
# Erst zum Messen ausgelost, danach zum Nachbessern benutzt.
FIRST_DRAW = [
    "abgg", "azv", "bedbpstruktg", "bndg", "btmvv", "bverfschg", "datragebv", "dlinfov", "evzstiftg", "friseur-mstrv", "gapdzg", "gefstoffv",
    "kwkausv", "notfv", "patanwvv", "patkostzv", "pauswv", "postbanklentgv", "preisstatg", "rheinschpersev", "sachenrberg", "sgb_1", "sgb_14",
    "sgg", "ukraineaufenth_v", "urhg", "uzwg", "verdstatg",
]
# Neue Gesetze landen in der ersten Gruppe: Nur dort zeigt sich, was die Methoden bei fremden Texten leisten.
GROUPS = {
    "Zweite Auslosung 2025/26": [case for case in CASES if case not in KNOWN + FIRST_DRAW],
    "Erste Auslosung 2025/26": FIRST_DRAW,
    "Bürokratieentlastungsgesetz 2024": KNOWN,
}


def load(case):
    law = (DEMO / case / "law.txt").read_text(encoding="utf-8")
    return {
        "text": law,
        "amendments": (DEMO / case / "changes.txt").read_text(encoding="utf-8"),
        "original": law,
        "instructions": [],
        "sections": [],
        "problems": [],
    }


def expected(case):
    """Paragraph -> Überschrift und Inhalt"""
    text = (DEMO / case / "expected.txt").read_text(encoding="utf-8")
    return {identifier: f"{title}\n{content}" for identifier, title, content, _ in split_law(text)}
