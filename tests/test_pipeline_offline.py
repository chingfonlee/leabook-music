"""Offline end-to-end verification of Route C local pipeline (no Colab required).

Tests:
  1. chord_mapper.py: standard + Harte chord symbols -> LilyPond chordmode
  2. build_jianpu.py: mock events.json + lyrics_chars.json -> barcheck-safe .jly
  3. render_pdf.py: .jly -> .ly -> .pdf + .png via jianpu-ly + LilyPond
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jianpu.build_jianpu import build_jly_text, load_lyrics_chars, load_song_events
from jianpu.chord_mapper import chord_to_lilypond, format_chord_with_beats
from jianpu.guitar_difficulty import choose_best_capo, transform_chord_symbol
from jianpu.render_pdf import render_jly


def test_guitar_difficulty() -> None:
    # A major progression with heavy sharps/barre chords -> Capo 2 (Play G) should win
    spans = [
        ("Dmaj7", 4.0), ("E", 4.0), ("C#m7", 4.0), ("F#m7", 4.0),
        ("Bm7", 4.0), ("E/G#", 2.0), ("A", 4.0),
    ]
    plan = choose_best_capo(spans, "A", difficulty="easy")
    assert plan.capo == 2 and plan.play_key == "G", f"Unexpected Capo plan: {plan}"
    assert plan.open_ratio >= 0.80, f"Expected high open ratio, got {plan.open_ratio}"

    # Verify transposition + simplification
    assert transform_chord_symbol("Dmaj7", -2, difficulty="standard") == "Cmaj7"
    assert transform_chord_symbol("Dmaj7", -2, difficulty="easy") == "C"
    assert transform_chord_symbol("E/G#", -2, difficulty="standard") == "D/F#"
    assert transform_chord_symbol("E/G#", -2, difficulty="easy") == "D"
    assert transform_chord_symbol("F#m7", -2, difficulty="easy") == "Em"
    assert transform_chord_symbol("C#7", -2, difficulty="easy") == "B7"
    print(f"PASS test_guitar_difficulty (Capo {plan.capo}, Play {plan.play_key}, open={plan.open_ratio:.0%})")


def test_chord_mapper() -> None:
    cases = {
        "C": "c",
        "G:maj": "g",
        "Am7": "a:m7",
        "E:min7": "e:m7",
        "D/F#": "d/fis",
        "D:maj/3": "d/fis",
        "Bb": "bes",
        "F#m": "fis:m",
        "G7": "g:7",
        "Cadd9": "c:5.9",
        "Bm7b5": "b:m7.5-",
        "N": "r",
        None: "r",
    }
    for src, expected in cases.items():
        got = chord_to_lilypond(src)
        assert got == expected, f"chord_to_lilypond({src!r}) = {got!r}, expected {expected!r}"

    assert format_chord_with_beats("Am7", 2.0) == ["a2:m7"]
    assert format_chord_with_beats("D/F#", 4.0) == ["d1/fis"]
    assert format_chord_with_beats("N", 2.0) == ["r2"]
    print("PASS test_chord_mapper")


def test_build_and_render_e2e() -> None:
    out_dir = ROOT / "outputs" / "offline_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4-bar mock song at 120 BPM (0.5s per beat, 0.25s per 8th note), Key of G major (G3=55, G4=67)
    # Bar 1 (0.0-2.0s): rest(0.5), D4(62,0.5), E4(64,0.5), F#4(66,0.5)
    # Bar 2 (2.0-4.0s): G4(67,0.5), A4(69,0.5), B4(71,0.5), D5(74,0.5)
    # Bar 3 (4.0-6.0s): C5(72,0.5), B4(71,0.5), A4(69,0.5), G4(67,0.5)
    # Bar 4 (6.0-8.0s): G4(67,2.0)
    mock_events = {
        "title": "離線管線測試曲",
        "key": "G major",
        "time_signature": "4/4",
        "tempo": 120,
        "chords": [
            {"start": 0.0, "end": 2.0, "symbol": "G"},
            {"start": 2.0, "end": 3.0, "symbol": "D:maj/3"},
            {"start": 3.0, "end": 4.0, "symbol": "Em7"},
            {"start": 4.0, "end": 5.0, "symbol": "C"},
            {"start": 5.0, "end": 6.0, "symbol": "D7"},
            {"start": 6.0, "end": 8.0, "symbol": "G"},
        ],
        "melody_vocal": [
            {"start": 0.5, "end": 1.0, "midi": 62},
            {"start": 1.0, "end": 1.5, "midi": 64},
            {"start": 1.5, "end": 2.0, "midi": 66},
            {"start": 2.0, "end": 2.5, "midi": 67},
            {"start": 2.5, "end": 3.0, "midi": 69},
            {"start": 3.0, "end": 3.5, "midi": 71},
            {"start": 3.5, "end": 4.0, "midi": 74},
            {"start": 4.0, "end": 4.5, "midi": 72},
            {"start": 4.5, "end": 5.0, "midi": 71},
            {"start": 5.0, "end": 5.5, "midi": 69},
            {"start": 5.5, "end": 6.0, "midi": 67},
            {"start": 6.0, "end": 8.0, "midi": 67},
        ],
    }
    mock_lyrics = {
        "chars": [
            {"char": "微", "start": 0.52, "end": 0.95},
            {"char": "風", "start": 1.01, "end": 1.45},
            {"char": "輕", "start": 1.50, "end": 1.95},
            {"char": "吹", "start": 2.02, "end": 2.45},
            {"char": "過", "start": 2.51, "end": 2.95},
            {"char": "山", "start": 3.00, "end": 3.45},
            {"char": "谷", "start": 3.52, "end": 3.95},
            {"char": "唱", "start": 4.01, "end": 4.45},
            {"char": "出", "start": 4.50, "end": 4.95},
            {"char": "自", "start": 5.02, "end": 5.45},
            {"char": "由", "start": 5.50, "end": 5.95},
            {"char": "歌", "start": 6.02, "end": 7.80},
        ]
    }

    events_path = out_dir / "events.json"
    lyrics_path = out_dir / "lyrics_chars.json"
    jly_path = out_dir / "offline_test.jly"

    events_path.write_text(json.dumps(mock_events, ensure_ascii=False, indent=2), encoding="utf-8")
    lyrics_path.write_text(json.dumps(mock_lyrics, ensure_ascii=False, indent=2), encoding="utf-8")

    song = load_song_events(events_path)
    lyrics = load_lyrics_chars(lyrics_path)
    jly_text = build_jly_text(song, lyrics, subtitle="events.json + lyrics_chars.json 自動轉換測試")
    jly_path.write_text(jly_text, encoding="utf-8")

    outputs = render_jly(jly_path, output_dir=out_dir, also_png=True)
    assert outputs["pdf"].is_file() and outputs["pdf"].stat().st_size > 1000
    assert outputs["png"].is_file() and outputs["png"].stat().st_size > 1000
    print(f"PASS test_build_and_render_e2e -> {outputs['pdf']}")


def test_edge_cases_waltz_bom_crossbar() -> None:
    """Verify 3/4 waltz meter, minor key, cross-bar ties, empty lyrics, and Windows UTF-8 BOM + CRLF."""
    out_dir = ROOT / "outputs" / "offline_edge_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3/4 waltz at 120 BPM (0.5s/beat, 1.5s/bar), E minor (-> 1=G), note crossing barline at 1.5s, no lyrics
    waltz_events = {
        "title": "華爾滋與跨小節連線測試",
        "key": "E:minor",
        "time_signature": "3/4",
        "tempo": 120,
        "chords": [
            {"start": 0.0, "end": 1.5, "symbol": "Em"},
            {"start": 1.5, "end": 3.0, "symbol": "B7"},
        ],
        "melody_vocal": [
            {"start": 0.0, "end": 1.0, "midi": 64},
            {"start": 1.0, "end": 2.0, "midi": 67},  # crosses 1.5s barline!
            {"start": 2.0, "end": 3.0, "midi": 66},
        ],
    }
    ev_path = out_dir / "waltz_events.json"
    ev_path.write_text(json.dumps(waltz_events, ensure_ascii=False, indent=2), encoding="utf-8")

    song = load_song_events(ev_path)
    jly_text = build_jly_text(song, lyrics=[], capo="auto", difficulty="easy")
    jly_path = out_dir / "waltz_bom.jly"
    # Intentionally write with UTF-8 BOM + Windows CRLF to verify render_pdf.py resilience
    jly_path.write_bytes(b"\xef\xbb\xbf" + jly_text.replace("\n", "\r\n").encode("utf-8"))

    outputs = render_jly(jly_path, output_dir=out_dir, also_png=False)
    assert outputs["pdf"].is_file() and outputs["pdf"].stat().st_size > 1000
    print(f"PASS test_edge_cases_waltz_bom_crossbar -> {outputs['pdf']}")


if __name__ == "__main__":
    test_chord_mapper()
    test_guitar_difficulty()
    test_build_and_render_e2e()
    test_edge_cases_waltz_bom_crossbar()
    print("ALL_OFFLINE_TESTS_PASSED")
