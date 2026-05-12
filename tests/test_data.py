import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data import get_splits, load_piece_annotators, parse_pig_file

SAMPLE = Path(__file__).parent.parent / "PianoFingeringDataset_v1.2" / "FingeringFiles" / "001-1_fingering.txt"

def test_nonempty():
    notes = parse_pig_file(SAMPLE)
    assert len(notes) > 0

def test_fingers_valid():
    notes = parse_pig_file(SAMPLE)
    valid = {-5, -4, -3, -2, -1, 1, 2, 3, 4, 5}
    assert all(n.finger in valid for n in notes)

def test_channels_valid():
    notes = parse_pig_file(SAMPLE)
    assert all(n.channel in {0, 1} for n in notes)

def test_pitches_in_range():
    notes = parse_pig_file(SAMPLE)
    assert all(21 <= n.pitch <= 108 for n in notes)

def test_onsets_nondecreasing():
    notes = parse_pig_file(SAMPLE)
    onsets = [n.onset for n in notes]
    assert all(a <= b for a, b in zip(onsets, onsets[1:]))


def test_get_splits_train_count():
    train_ids, _ = get_splits()
    assert len(train_ids) == 120


def test_get_splits_test_counts():
    _, test_ids_by_composer = get_splits()
    assert len(test_ids_by_composer["Bach"]) == 10
    assert len(test_ids_by_composer["Mozart"]) == 10
    assert len(test_ids_by_composer["Chopin"]) == 10


def test_get_splits_no_overlap():
    train_ids, test_ids_by_composer = get_splits()
    all_test = {pid for ids in test_ids_by_composer.values() for pid in ids}
    assert not all_test.intersection(train_ids)


def test_load_piece_annotators_count():
    annotators = load_piece_annotators("001")
    assert len(annotators) == 4


def test_load_piece_annotators_same_length():
    annotators = load_piece_annotators("001")
    lengths = [len(seq) for seq in annotators]
    assert len(set(lengths)) == 1
