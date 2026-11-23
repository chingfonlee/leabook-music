"""Translate standard / Harte chord symbols into LilyPond \\chordmode tokens."""

from __future__ import annotations

import re

NOTE_TO_LP = {
    "C": "c",
    "C#": "cis",
    "Db": "des",
    "D": "d",
    "D#": "dis",
    "Eb": "es",
    "E": "e",
    "F": "f",
    "F#": "fis",
    "Gb": "ges",
    "G": "g",
    "G#": "gis",
    "Ab": "as",
    "A": "a",
    "A#": "ais",
    "Bb": "bes",
    "B": "b",
}

NOTE_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}

PC_TO_LP_SHARP = ["c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b"]

# Harte bass-degree offsets (semitones above root)
DEGREE_TO_SEMITONES = {
    "1": 0, "b2": 1, "2": 2, "b3": 3, "3": 4, "4": 5,
    "#4": 6, "b5": 6, "5": 7, "#5": 8, "b6": 8, "6": 9,
    "b7": 10, "7": 11,
}

QUALITY_MAP = {
    "": "",
    "maj": "",
    "M": "",
    "min": ":m",
    "m": ":m",
    "-": ":m",
    "7": ":7",
    "dom7": ":7",
    "maj7": ":maj7",
    "M7": ":maj7",
    "min7": ":m7",
    "m7": ":m7",
    "-7": ":m7",
    "minmaj7": ":m7+",
    "mmaj7": ":m7+",
    "dim": ":dim",
    "dim7": ":dim7",
    "o": ":dim",
    "o7": ":dim7",
    "hdim7": ":m7.5-",
    "m7b5": ":m7.5-",
    "min7b5": ":m7.5-",
    "aug": ":aug",
    "+": ":aug",
    "sus2": ":sus2",
    "sus4": ":sus4",
    "sus": ":sus4",
    "6": ":6",
    "maj6": ":6",
    "min6": ":m6",
    "m6": ":m6",
    "9": ":9",
    "maj9": ":maj9",
    "min9": ":m9",
    "m9": ":m9",
    "add9": ":5.9",
    "5": ":5",
}

_CHORD_RE = re.compile(
    r"^\s*([A-Ga-g][#b]?)(?::?([A-Za-z0-9#+\-]*))?(?:/([A-Ga-g][#b]?|[#b]?[1-7]))?\s*$"
)


def _norm_note(note: str) -> str:
    return note[0].upper() + note[1:]


def chord_to_lilypond(symbol: str | None) -> str:
    """Convert a chord symbol (e.g., 'Am7', 'D:maj/3', 'D/F#', 'N') to LilyPond chordmode base token.

    Returns 'r' for no-chord / unrecognized symbols.
    """
    if not symbol:
        return "r"
    sym = symbol.strip()
    if sym.upper() in {"N", "NC", "N.C.", "NONE", "X", "-"}:
        return "r"

    m = _CHORD_RE.match(sym)
    if not m:
        return "r"

    root_raw, qual_raw, bass_raw = m.group(1), m.group(2) or "", m.group(3)
    root_norm = _norm_note(root_raw)
    root_lp = NOTE_TO_LP.get(root_norm)
    if not root_lp:
        return "r"

    qual_lp = QUALITY_MAP.get(qual_raw, QUALITY_MAP.get(qual_raw.lower(), ""))

    bass_lp = ""
    if bass_raw:
        if bass_raw[0].isalpha():
            b_norm = _norm_note(bass_raw)
            b_lp = NOTE_TO_LP.get(b_norm)
            if b_lp:
                bass_lp = f"/{b_lp}"
        elif bass_raw in DEGREE_TO_SEMITONES:
            root_pc = NOTE_TO_PC[root_norm]
            bass_pc = (root_pc + DEGREE_TO_SEMITONES[bass_raw]) % 12
            bass_lp = f"/{PC_TO_LP_SHARP[bass_pc]}"

    return f"{root_lp}{qual_lp}{bass_lp}"


def format_chord_with_beats(symbol: str | None, beats: float) -> list[str]:
    """Emit one or more LilyPond chordmode tokens summing to `beats` (quarter-note units)."""
    base = chord_to_lilypond(symbol)
    # Split chordbase into root, optional :quality, optional /bass because duration goes right after root
    # Example: "a:m7/g" + "2" -> "a2:m7/g"
    if base == "r":
        prefix, suffix = "r", ""
    else:
        split_idx = len(base)
        for ch in (":", "/"):
            pos = base.find(ch)
            if pos != -1 and pos < split_idx:
                split_idx = pos
        prefix, suffix = base[:split_idx], base[split_idx:]

    # Decompose `beats` (in 1/4-beat = sixteenth units) into standard LilyPond durations
    remaining_16ths = max(0, int(round(beats * 4)))
    dur_table = [
        (16, "1"),
        (12, "2."),
        (8, "2"),
        (6, "4."),
        (4, "4"),
        (3, "8."),
        (2, "8"),
        (1, "16"),
    ]
    tokens: list[str] = []
    while remaining_16ths > 0:
        for unit, lp_dur in dur_table:
            if remaining_16ths >= unit:
                tokens.append(f"{prefix}{lp_dur}{suffix}")
                remaining_16ths -= unit
                break
    return tokens
