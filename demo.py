"""Demo-Fälle aus demo/. Bewertet werden sie in benchmark.py."""
from pathlib import Path

from lawtext import split_law

DEMO = Path(__file__).parent / "demo"
CASES = sorted(d.name for d in DEMO.iterdir() if d.is_dir())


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
