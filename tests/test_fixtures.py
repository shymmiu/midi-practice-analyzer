"""Ensure committed synthetic MIDI fixtures stay byte-identical to make_fixtures.py."""

from __future__ import annotations

from pathlib import Path

from midi_practice_analyzer.align import load_reference_score
from midi_practice_analyzer.parser import parse_midi

from conftest import load_make_fixtures


def test_committed_fixtures_match_generator(tmp_path: Path) -> None:
    repo_fixtures = Path(__file__).resolve().parent.parent / "fixtures"
    mod = load_make_fixtures()
    generated = mod.generate_all(tmp_path)
    for gen_path in generated:
        committed = repo_fixtures / gen_path.name
        assert committed.exists(), f"Missing committed fixture: {committed}"
        assert committed.read_bytes() == gen_path.read_bytes(), (
            f"Fixture {gen_path.name} is out of sync with scripts/make_fixtures.py"
        )


def test_extended_fixtures_generate_cleanly(tmp_path: Path) -> None:
    mod = load_make_fixtures()
    paths = mod.generate_extended(tmp_path)
    assert len(paths) == 3
    waltz = parse_midi(paths[0])
    assert (waltz.time_signatures[0].numerator, waltz.time_signatures[0].denominator) == (3, 4)
    compound = parse_midi(paths[1])
    assert (compound.time_signatures[0].numerator, compound.time_signatures[0].denominator) == (6, 8)
    mxml = load_reference_score(paths[2])
    assert mxml.has_track_hands is True
    assert len(mxml.notes) == 4
