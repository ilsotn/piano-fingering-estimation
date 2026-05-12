import csv
from dataclasses import dataclass
from pathlib import Path

DATA_ROOT = Path("PianoFingeringDataset_v1.2")
FINGERING_DIR = DATA_ROOT / "FingeringFiles"

_COMPOSER_TEST_SUBSETS = {"Bach", "Mozart", "Chopin"}

@dataclass
class Note:
    pitch: int
    
    onset: float
    offset: float
    finger: int
    channel: int

_NOTE_OFFSETS: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

def _parse_pitch(p: str) -> int:
    note = p[0]
    if len(p) > 2 and p[1] in "#b":
        acc = 1 if p[1] == "#" else -1
        octave = int(p[2:])
    else:
        acc = 0
        octave = int(p[1:])
    return (octave + 1) * 12 + _NOTE_OFFSETS[note] + acc

def parse_pig_file(path: Path) -> list[Note]:
    notes: list[Note] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        parts = line.split()
        _, ton, toff, p, _, _, c, f = parts
        finger = int(f.split("_")[0])
        notes.append(Note(
            pitch=_parse_pitch(p),
            onset=float(ton),
            offset=float(toff),
            finger=finger,
            channel=int(c),
        ))
    return notes


def load_piece_list() -> list[dict]:
    with (DATA_ROOT / "List.csv").open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    return [
        {
            "id": row["Id"],
            "composer": row["Composer"],
            "num_fingerings": int(row["#Fingering"]),
        }
        for row in rows
    ]


def get_splits() -> tuple[list[str], dict[str, list[str]]]:
    pieces = load_piece_list()
    train_ids: list[str] = []
    test_ids_by_composer: dict[str, list[str]] = {"Bach": [], "Mozart": [], "Chopin": []}

    for piece in pieces:
        pid = piece["id"]
        composer = piece["composer"]
        if int(pid) > 30:
            train_ids.append(pid)
        elif composer in test_ids_by_composer:
            test_ids_by_composer[composer].append(pid)

    train_ids.sort()
    for ids in test_ids_by_composer.values():
        ids.sort()
    return train_ids, test_ids_by_composer


def load_piece_annotators(piece_id: str) -> list[list[Note]]:
    matches = sorted(
        FINGERING_DIR.glob(f"{piece_id}-*_fingering.txt"),
        key=lambda p: int(p.stem.split("-")[1].split("_")[0]),
    )
    return [parse_pig_file(p) for p in matches]
