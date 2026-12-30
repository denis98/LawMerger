"""Eigene Datensätze: Gesetz, Änderungsgesetz und neue Fassung, als Ordner in datensaetze/ oder als ZIP. Aufbau wie in demo/."""
import io
import re
import shutil
import unicodedata
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from lawtext import split_law

FOLDER = Path(__file__).parent / "datensaetze"
FILES = {"law": "law.txt", "changes": "changes.txt", "expected": "expected.txt"}
MAX_BYTES = 50_000_000  # entpackt, Schutz vor ZIP-Bomben


def clean(name):
    """Name, der als Ordner taugt und nicht aus datensaetze/ herausführt."""
    return re.sub(r"[^\w .()-]+", "_", unicodedata.normalize("NFC", name)).strip(" .")[:80].strip(" .") or "Datensatz"


def names():
    return sorted((d.name for d in FOLDER.glob("*") if (d / FILES["law"]).is_file()), key=str.lower)


def read(folder):
    """{'law': ..., 'changes': ..., 'expected': ...}, fehlende Dateien als leerer Text"""
    return {key: (folder / file).read_text(encoding="utf-8") if (folder / file).is_file() else "" for key, file in FILES.items()}


def load(name):
    return read(FOLDER / clean(name))


def save(name, data):
    """Legt den Datensatz an und liefert seinen Namen. Vorhandene werden nie überschrieben, ein gleicher wird nicht verdoppelt."""
    data, base, number = {key: data.get(key, "") for key in FILES}, clean(name), 1
    name = base
    while (FOLDER / name).exists():
        if load(name) == data:
            return name
        number += 1
        name = f"{base} ({number})"
    (FOLDER / name).mkdir(parents=True)
    for key, file in FILES.items():
        if data[key]:
            (FOLDER / name / file).write_text(data[key], encoding="utf-8")
    return name


def delete(name):
    if name in names():
        shutil.rmtree(FOLDER / name)


def pack(datasets):
    """{Name: Datensatz} -> ZIP mit einem Ordner je Datensatz"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in datasets.items():
            for key, file in FILES.items():
                if data.get(key):
                    archive.writestr(f"{clean(name)}/{file}", data[key])
    return buffer.getvalue()


def decode(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # ältere Windows-Editoren


def unpack(content, filename="Datensatz.zip"):
    """ZIP -> ({Name: Datensatz}, [Hinweise zu Übersprungenem]). Dateien direkt im ZIP bilden einen Datensatz mit dessen Namen."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise ValueError("Die Datei ist kein lesbares ZIP-Archiv.") from None
    found, size = {}, 0
    keys = {file: key for key, file in FILES.items()}
    for info in archive.infolist():
        path = info.filename
        if not info.flag_bits & 0x800:
            # Der Finder schreibt UTF-8, ohne es zu kennzeichnen.
            try:
                path = path.encode("cp437").decode("utf-8")
            except UnicodeError:
                pass
        path = PurePosixPath(path.replace("\\", "/"))
        key = keys.get(path.name.lower())
        if info.is_dir() or not key or "__MACOSX" in path.parts:
            continue
        if info.flag_bits & 1:
            raise ValueError("Das ZIP-Archiv ist mit einem Passwort geschützt.")
        try:
            with archive.open(info) as file:
                raw = file.read(MAX_BYTES - size + 1)
        except (zipfile.BadZipFile, NotImplementedError, EOFError, OSError, zlib.error):
            raise ValueError("Das ZIP-Archiv ist beschädigt.") from None
        size += len(raw)
        if size > MAX_BYTES:
            raise ValueError(f"Das ZIP-Archiv ist zu groß (mehr als {MAX_BYTES // 1_000_000} MB entpackt).")
        found.setdefault(str(path.parent), {})[key] = decode(raw).replace("\r\n", "\n")
    datasets, skipped = {}, []
    for folder, data in found.items():
        name = base = clean(PurePosixPath(folder).name if folder != "." else Path(filename).stem)
        number = 1
        while name in datasets:
            number += 1
            name = f"{base} ({number})"
        if not split_law(data.get("law", "")):
            skipped.append(f"{name}: übersprungen, {FILES['law']} " + ("enthält keinen Paragraphen." if "law" in data else "fehlt."))
            continue
        datasets[name] = data
    if not found:
        raise ValueError(f"Im ZIP-Archiv ist kein Datensatz. Erwartet wird je Datensatz ein Ordner mit {', '.join(FILES.values())}.")
    return datasets, skipped
