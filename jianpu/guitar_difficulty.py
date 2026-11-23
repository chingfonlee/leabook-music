"""Guitar Capo optimizer and chord difficulty simplifier.

Scores candidate Capo positions (0..max_capo) by open-chord playability weighted by chord duration,
and supports three chord voicing difficulty levels: 'easy', 'standard', and 'original'.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from jianpu.chord_mapper import DEGREE_TO_SEMITONES, NOTE_TO_PC, QUALITY_MAP

PC_TO_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_TO_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_PLAY_KEYS = {"F", "Bb", "Eb", "Ab", "Db", "Gb"}
GUITAR_FRIENDLY_KEYS = {"C", "G", "D", "A", "E"}

_CHORD_RE = re.compile(
    r"^\s*([A-Ga-g][#b]?)(?::?([A-Za-z0-9#+\-]*))?(?:/([A-Ga-g][#b]?|[#b]?[1-7]))?\s*$"
)

# Open-chord playability scores (root_name, lp_quality)
TIER1_OPEN = {
    ("C", ""), ("G", ""), ("D", ""), ("A", ""), ("E", ""),
    ("A", ":m"), ("E", ":m"), ("D", ":m"),
    ("C", ":7"), ("G", ":7"), ("D", ":7"), ("A", ":7"), ("E", ":7"),
    ("A", ":m7"), ("E", ":m7"), ("D", ":m7"),
    ("C", ":maj7"), ("G", ":maj7"), ("D", ":maj7"), ("A", ":maj7"),
    ("D", ":sus4"), ("A", ":sus4"), ("E", ":sus4"), ("D", ":sus2"), ("A", ":sus2"),
}
TIER2_EASY_BARRE = {
    ("F", ""), ("F", ":maj7"), ("B", ":7"), ("B", ":m7"),
    ("G", ":6"), ("C", ":5.9"), ("G", ":sus4"),
}
TIER3_MED_BARRE = {
    ("B", ":m"), ("B", ""), ("F#", ":m"), ("F#", ":m7"),
    ("C#", ":m"), ("C#", ":m7"), ("Bb", ""),
}


@dataclass
class CapoPlan:
    capo: int
    orig_key: str
    play_key: str
    difficulty: str
    open_ratio: float
    score: float


def _parse_chord(symbol: str | None) -> tuple[int, str, int | None] | None:
    """Parse chord symbol into (root_pc, lp_quality, bass_pc | None), or None for no-chord."""
    if not symbol:
        return None
    sym = symbol.strip()
    if sym.upper() in {"N", "NC", "N.C.", "NONE", "X", "-"}:
        return None
    m = _CHORD_RE.match(sym)
    if not m:
        return None

    root_raw, qual_raw, bass_raw = m.group(1), m.group(2) or "", m.group(3)
    root_norm = root_raw[0].upper() + root_raw[1:]
    if root_norm not in NOTE_TO_PC:
        return None
    root_pc = NOTE_TO_PC[root_norm]
    lp_qual = QUALITY_MAP.get(qual_raw, QUALITY_MAP.get(qual_raw.lower(), ""))

    bass_pc: int | None = None
    if bass_raw:
        if bass_raw[0].isalpha():
            b_norm = bass_raw[0].upper() + bass_raw[1:]
            bass_pc = NOTE_TO_PC.get(b_norm)
        elif bass_raw in DEGREE_TO_SEMITONES:
            bass_pc = (root_pc + DEGREE_TO_SEMITONES[bass_raw]) % 12

    return root_pc, lp_qual, bass_pc


def _simplify_quality(lp_qual: str, difficulty: str) -> str:
    if difficulty == "original":
        return lp_qual

    if difficulty == "standard":
        mapping = {
            ":maj9": ":maj7",
            ":m9": ":m7",
            ":9": ":7",
            ":6": "",
            ":m6": ":m",
            ":5.9": "",
            ":m7.5-": ":m7",
            ":m7+": ":m7",
            ":dim7": ":dim",
        }
        return mapping.get(lp_qual, lp_qual)

    # difficulty == "easy": basic triads + open dominant 7th
    if lp_qual in (":m", ":m7", ":m9", ":m6", ":m7.5-", ":m7+", ":dim", ":dim7"):
        return ":m"
    if lp_qual in (":7", ":9"):
        return ":7"
    return ""


def _lp_qual_to_symbol_suffix(lp_qual: str) -> str:
    """Convert internal LilyPond quality tag (e.g. ':m7') back to standard chord suffix ('m7')."""
    if not lp_qual:
        return ""
    if lp_qual == ":5.9":
        return "add9"
    if lp_qual == ":m7.5-":
        return "m7b5"
    return lp_qual.lstrip(":")


def transform_chord_symbol(
    symbol: str | None,
    transpose_semitones: int = 0,
    difficulty: str = "original",
    use_flats: bool = False,
) -> str:
    """Transpose by `transpose_semitones` (e.g. -capo) and simplify according to `difficulty`."""
    parsed = _parse_chord(symbol)
    if parsed is None:
        return "N"

    root_pc, lp_qual, bass_pc = parsed
    new_root_pc = (root_pc + transpose_semitones) % 12
    new_qual = _simplify_quality(lp_qual, difficulty)
    names = PC_TO_FLAT if use_flats else PC_TO_SHARP
    root_name = names[new_root_pc]
    suffix = _lp_qual_to_symbol_suffix(new_qual)

    if bass_pc is not None and difficulty != "easy":
        new_bass_pc = (bass_pc + transpose_semitones) % 12
        if new_bass_pc != new_root_pc:
            return f"{root_name}{suffix}/{names[new_bass_pc]}"

    return f"{root_name}{suffix}"


def score_chord_playability(root_name: str, lp_qual: str, has_slash: bool) -> float:
    key = (root_name, lp_qual)
    if key in TIER1_OPEN:
        base = 3.0
    elif key in TIER2_EASY_BARRE:
        base = 1.0
    elif key in TIER3_MED_BARRE:
        base = -1.5
    else:
        base = -3.0
    if has_slash:
        base -= 0.4
    return base


def choose_best_capo(
    chord_spans: list[tuple[str, float]],
    orig_key_str: str,
    difficulty: str = "standard",
    max_capo: int = 7,
) -> CapoPlan:
    """Find the Capo fret (0..max_capo) that maximizes open-chord playability.

    Args:
        chord_spans: List of (chord_symbol, duration_seconds).
        orig_key_str: Original major key string (e.g. 'A', 'G', 'Bb').
        difficulty: 'easy', 'standard', or 'original'.
        max_capo: Highest fret to consider (default 7).
    """
    orig_root = orig_key_str.strip().split()[0].split(":")[0]
    orig_root = orig_root[0].upper() + orig_root[1:]
    orig_pc = NOTE_TO_PC.get(orig_root, 0)

    best_plan: CapoPlan | None = None

    for capo in range(0, max_capo + 1):
        play_pc = (orig_pc - capo) % 12
        # Prefer standard guitar sharp keys (G, D, A, E) and flat key F
        play_key = PC_TO_FLAT[play_pc] if PC_TO_FLAT[play_pc] in FLAT_PLAY_KEYS else PC_TO_SHARP[play_pc]
        use_flats = play_key in FLAT_PLAY_KEYS
        names = PC_TO_FLAT if use_flats else PC_TO_SHARP

        total_weight = 0.0
        weighted_score = 0.0
        open_weight = 0.0

        for sym, dur in chord_spans:
            parsed = _parse_chord(sym)
            if parsed is None or dur <= 0:
                continue
            r_pc, lp_q, b_pc = parsed
            nr_pc = (r_pc - capo) % 12
            nq = _simplify_quality(lp_q, difficulty)
            r_name = names[nr_pc]
            has_slash = (b_pc is not None) and (difficulty != "easy") and (((b_pc - capo) % 12) != nr_pc)

            sc = score_chord_playability(r_name, nq, has_slash)
            weighted_score += sc * dur
            total_weight += dur
            if (r_name, nq) in TIER1_OPEN or (r_name, nq) in TIER2_EASY_BARRE:
                open_weight += dur

        avg_score = (weighted_score / total_weight) if total_weight > 0 else 0.0
        open_ratio = (open_weight / total_weight) if total_weight > 0 else 0.0

        # Gentle preference for familiar guitar play keys (C, G, D, A, E) and lower capo frets
        if play_key in GUITAR_FRIENDLY_KEYS:
            avg_score += 0.35
        avg_score -= 0.08 * capo

        plan = CapoPlan(
            capo=capo,
            orig_key=orig_root,
            play_key=play_key,
            difficulty=difficulty,
            open_ratio=round(open_ratio, 3),
            score=round(avg_score, 3),
        )
        if best_plan is None or plan.score > best_plan.score:
            best_plan = plan

    assert best_plan is not None
    return best_plan
