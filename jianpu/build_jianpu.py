"""Convert SheetSage2 events.json + WhisperX lyrics_chars.json into a jianpu-ly (.jly) file.

Designed to enforce exact barcheck timing so jianpu-ly + LilyPond always compile cleanly.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jianpu.chord_mapper import format_chord_with_beats
from jianpu.guitar_difficulty import (
    FLAT_PLAY_KEYS,
    PC_TO_FLAT,
    PC_TO_SHARP,
    choose_best_capo,
    transform_chord_symbol,
)
from jianpu.lyrics_verifier import (
    TimedChar,
    align_official_lyrics_to_note_spans,
    read_official_lyrics_raw,
    verify_jly_lyrics_against_official,
)
from jianpu.render_pdf import render_jly
from jianpu.timing_verifier import BeatGridMapper, load_beat_this_json, verify_timing_alignment
from jianpu.vocal2midi_adapter import (
    AlignedVocalNote,
    load_vocal2midi_csv,
    reconcile_official_traditional_lyrics,
)

KEY_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}

# Scale degree mapping for major keys (semitone offset 0..11 -> jianpu degree)
SEMITONE_TO_DEGREE_SHARP = {
    0: "1", 1: "#1", 2: "2", 3: "#2", 4: "3", 5: "4",
    6: "#4", 7: "5", 8: "#5", 9: "6", 10: "#6", 11: "7",
}
SEMITONE_TO_DEGREE_FLAT = {
    0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4",
    6: "b5", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7",
}
FLAT_KEYS = {"F", "Bb", "Eb", "Ab", "Db", "Gb"}


@dataclass
class NoteEvent:
    start: float
    end: float
    midi: int


@dataclass
class ChordEvent:
    start: float
    end: float
    symbol: str


@dataclass
class LyricChar:
    char: str
    start: float
    end: float


@dataclass
class QuantizedNote:
    """A single quantized vocal note on the beat-warped grid (cross-bar ties merged)."""

    start_slot: int
    end_slot: int
    midi: int
    lyric: str
    is_melisma: bool
    note_idx: int


@dataclass
class QuantizedScore:
    """Shared quantized score representation used by both `.jly`/PDF engraving and `.ustx` export."""

    title: str
    orig_key: str
    jly_key: str
    tonic_pc: int
    use_flats: bool
    time_signature: str
    num: int
    den: int
    beats_per_bar: float
    tempo: float
    grid_subdivision: int
    bar_8ths: int
    bar_subdivs: int
    total_bars: int
    grid_len: int
    mapper: BeatGridMapper
    downbeat_source: str
    notes: list[NoteEvent]
    note_is_melisma: list[bool]
    grid_note_idx: list[int | None]
    grid_onset: list[bool]
    rendered_note_indices: list[int]
    assigned_by_note_idx: dict[int, str]
    quantized_notes: list[QuantizedNote]
    reconciled_vocal: list[AlignedVocalNote] | None
    vocal2midi_stats: dict[str, Any] | None


def parse_key_signature(key_str: str) -> tuple[str, int, bool]:
    """Parse key string like 'G', 'A:major', 'G major', 'E minor', 'Em' into (jly_key, tonic_pc, use_flats).

    For minor keys, maps to relative major tonic for movable-Do 1=Major notation (standard in C-pop jianpu).
    """
    raw = (key_str or "C").strip().replace(":", " ")
    parts = raw.split()
    root = parts[0]
    is_minor = False
    if len(parts) > 1 and parts[1].lower().startswith("min"):
        is_minor = True
    elif root.endswith("m") and len(root) >= 2 and not root.endswith("maj"):
        is_minor = True
        root = root[:-1]

    root = root[0].upper() + root[1:]
    pc = KEY_TO_PC.get(root, 0)
    if is_minor:
        # Relative major is +3 semitones
        rel_pc = (pc + 3) % 12
        rel_names = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        jly_key = rel_names[rel_pc]
        return jly_key, rel_pc, jly_key in FLAT_KEYS

    return root, pc, root in FLAT_KEYS


def choose_base_midi(notes: list[NoteEvent], tonic_pc: int) -> int:
    """Pick the tonic octave closest to the vocal melody's median pitch so most notes sit in 1..7."""
    if not notes:
        return 60 + tonic_pc - (12 if tonic_pc >= 7 else 0)
    pitches = sorted(n.midi for n in notes)
    med = pitches[len(pitches) // 2]
    # Test candidate tonic octaves (e.g. C2..B6) and pick the one where `med` is closest to degree ~3-4 (base + 5)
    candidates = [12 * oct_i + tonic_pc for oct_i in range(2, 8)]
    return min(candidates, key=lambda b: abs((med - 5) - b))


def midi_to_jianpu_pitch(midi: int, tonic_pc: int, use_flats: bool = False, base_midi: int | None = None) -> str:
    """Convert a MIDI note number to movable-Do jianpu pitch token (degree + octave dots)."""
    if base_midi is None:
        base_midi = 60 + tonic_pc - (12 if tonic_pc >= 7 else 0)

    diff = midi - base_midi
    oct_shift = diff // 12
    semitone = diff % 12
    deg = (SEMITONE_TO_DEGREE_FLAT if use_flats else SEMITONE_TO_DEGREE_SHARP)[semitone]

    if oct_shift > 0:
        dots = "'" * oct_shift
    elif oct_shift < 0:
        dots = "," * (-oct_shift)
    else:
        dots = ""
    return f"{deg}{dots}"


def load_song_events(events_path: Path) -> dict[str, Any]:
    """Load and normalize events.json (supports structured dict or SheetSage2 event-list schema)."""
    raw = json.loads(events_path.read_text(encoding="utf-8"))

    # Case 1: Already structured dict with explicit notes/chords
    if isinstance(raw, dict) and ("notes" in raw or "melody_vocal" in raw):
        notes_raw = raw.get("melody_vocal") or raw.get("notes") or []
        notes = [
            NoteEvent(float(n["start"]), float(n["end"]), int(n["midi"]))
            for n in notes_raw
            if float(n["end"]) > float(n["start"])
        ]
        chords = [
            ChordEvent(float(c["start"]), float(c["end"]), str(c.get("symbol") or c.get("chord") or "N"))
            for c in raw.get("chords", [])
            if float(c["end"]) > float(c["start"])
        ]
        return {
            "title": raw.get("title", events_path.stem),
            "key": raw.get("key", "C"),
            "time_signature": raw.get("time_signature", "4/4"),
            "tempo": float(raw.get("tempo", 90.0)),
            "notes": sorted(notes, key=lambda x: x.start),
            "chords": sorted(chords, key=lambda x: x.start),
        }

    # Case 2: SheetSage2 native schema_version == "v1"
    if isinstance(raw, dict) and raw.get("schema_version") == "v1" and isinstance(raw.get("events"), list):
        key = "C"
        time_sig = "4/4"
        tempo = 90.0
        notes: list[NoteEvent] = []
        raw_chords: list[tuple[float, str]] = []
        downbeats: list[float] = []
        max_time = 0.0

        for ev in raw["events"]:
            t = float(ev.get("time", 0.0))
            if t > max_time:
                max_time = t
            vals = ev.get("values") or {}
            if "key" in vals and vals["key"]:
                key = str(vals["key"])
            rhythm = vals.get("rhythm") or {}
            if "meter" in rhythm and isinstance(rhythm["meter"], list) and len(rhythm["meter"]) == 2:
                time_sig = f"{int(rhythm['meter'][0])}/{int(rhythm['meter'][1])}"
            if rhythm.get("eighth_position") == 0:
                downbeats.append(t)
            if "chord" in vals and vals["chord"]:
                raw_chords.append((t, str(vals["chord"])))
            for m_item in vals.get("melody") or []:
                # track == 0 is vocal melody; track == 1 is instrumental melody
                if int(m_item.get("track", 0)) != 0:
                    continue
                pitch = int(m_item["pitch"])
                end_t = float(m_item.get("end_time", t + 0.25))
                if end_t > max_time:
                    max_time = end_t
                if end_t > t:
                    notes.append(NoteEvent(t, end_t, pitch))

        # Estimate tempo from sibling score.abc Q:1/4=... or median downbeat spacing
        abc_sibling = events_path.parent / "score.abc"
        if abc_sibling.is_file():
            for ln in abc_sibling.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("Q:"):
                    parts = ln.split("=")
                    if len(parts) == 2:
                        try:
                            tempo = float(parts[1].strip())
                            break
                        except ValueError:
                            pass
        elif len(downbeats) >= 3:
            num, den = (int(x) for x in time_sig.split("/"))
            beats_per_bar = num * (4.0 / den)
            diffs = sorted(downbeats[i + 1] - downbeats[i] for i in range(len(downbeats) - 1) if downbeats[i + 1] > downbeats[i])
            if diffs:
                med_bar = diffs[len(diffs) // 2]
                if med_bar > 0.2:
                    tempo = round(60.0 * beats_per_bar / med_bar, 1)

        # Convert chord onset list into [start, end] spans
        chords: list[ChordEvent] = []
        for i, (ct, csym) in enumerate(raw_chords):
            next_t = raw_chords[i + 1][0] if i + 1 < len(raw_chords) else max_time + 1.0
            if next_t > ct:
                chords.append(ChordEvent(ct, next_t, csym))

        return {
            "title": events_path.parent.name,
            "key": key,
            "time_signature": time_sig,
            "tempo": tempo,
            "downbeats": downbeats,
            "notes": sorted(notes, key=lambda x: x.start),
            "chords": sorted(chords, key=lambda x: x.start),
        }

    # Case 3: Generic flat event list [{"type": "key"|"chord"|"note"|"melody_vocal"|..., ...}]
    events = raw if isinstance(raw, list) else raw.get("events", [])
    key = "C"
    time_sig = "4/4"
    tempo = 90.0
    notes: list[NoteEvent] = []
    chords: list[ChordEvent] = []

    for ev in events:
        etype = str(ev.get("type", "")).lower()
        if etype == "key" and ev.get("value"):
            key = str(ev["value"])
        elif etype in ("time_signature", "meter") and ev.get("value"):
            time_sig = str(ev["value"])
        elif etype == "tempo" and ev.get("value"):
            tempo = float(ev["value"])
        elif etype in ("note", "melody", "melody_vocal"):
            start = float(ev.get("start", ev.get("onset", 0.0)))
            end = float(ev.get("end", ev.get("offset", start + 0.5)))
            midi = int(ev.get("midi", ev.get("pitch", 60)))
            if end > start:
                notes.append(NoteEvent(start, end, midi))
        elif etype in ("chord", "chord_full"):
            start = float(ev.get("start", ev.get("onset", 0.0)))
            end = float(ev.get("end", ev.get("offset", start + 1.0)))
            sym = str(ev.get("symbol", ev.get("value", "N")))
            if end > start:
                chords.append(ChordEvent(start, end, sym))

    return {
        "title": events_path.stem,
        "key": key,
        "time_signature": time_sig,
        "tempo": tempo,
        "notes": sorted(notes, key=lambda x: x.start),
        "chords": sorted(chords, key=lambda x: x.start),
    }


def load_lyrics_chars(lyrics_path: Path | None) -> list[LyricChar]:
    if not lyrics_path or not lyrics_path.is_file():
        return []
    raw = json.loads(lyrics_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("chars", [])
    out: list[LyricChar] = []
    for item in items:
        ch = str(item.get("char", "")).strip()
        if not ch:
            continue
        out.append(LyricChar(ch, float(item["start"]), float(item.get("end", item["start"]))))
    return sorted(out, key=lambda x: x.start)


def _emit_duration_tokens(pitch_tok: str, units_8th: int) -> list[str]:
    """Convert a pitch token (or '0' rest) lasting `units_8th` eighth-notes into jianpu-ly tokens."""
    is_rest = pitch_tok == "0"
    tokens: list[str] = []
    rem = units_8th
    first = True

    # Greedy decomposition in eighth-note units (1=8th, 2=quarter, 3=dotted quarter, 4=half, 6=dotted half, 8=whole)
    while rem > 0:
        if rem >= 8:
            if is_rest:
                tokens.extend(["0", "0", "0", "0"])
            elif first:
                tokens.extend([pitch_tok, "-", "-", "-"])
            else:
                tokens.extend(["-", "-", "-", "-"])
            rem -= 8
        elif rem >= 6:
            if is_rest:
                tokens.extend(["0", "0", "0"])
            elif first:
                tokens.extend([pitch_tok, "-", "-"])
            else:
                tokens.extend(["-", "-", "-"])
            rem -= 6
        elif rem >= 4:
            if is_rest:
                tokens.extend(["0", "0"])
            elif first:
                tokens.extend([pitch_tok, "-"])
            else:
                tokens.extend(["-", "-"])
            rem -= 4
        elif rem == 3:
            if is_rest:
                tokens.extend(["0", "q0"])
            elif first:
                tokens.append(f"{pitch_tok}.")
            else:
                tokens.extend(["-", f"~ q{pitch_tok}"])
            rem -= 3
        elif rem == 2:
            if is_rest:
                tokens.append("0")
            elif first:
                tokens.append(pitch_tok)
            else:
                tokens.append("-")
            rem -= 2
        else:  # rem == 1
            if is_rest:
                tokens.append("q0")
            elif first:
                tokens.append(f"q{pitch_tok}")
            else:
                tokens.append(f"~ q{pitch_tok}")
            rem -= 1
        first = False

    return tokens


def _emit_span_tokens_16th(
    pitch_tok: str,
    start_in_bar: int,
    end_in_bar: int,
    *,
    beat_size: int = 4,
) -> list[str]:
    """Emit jianpu-ly tokens for a single note or rest spanning [start_in_bar, end_in_bar)
    in 16th-note slots, splitting strictly at quarter-note beat boundaries (4 slots/beat).

    Supports:
      - 16th (`s1`/`s0`), 8th (`q1`/`q0`), dotted 8th (`q1.` / `q0 s0`),
      - quarter (`1`/`0`), dotted quarter (`1.`), half (`1 -`), dotted half (`1 - -`), whole (`1 - - -`),
      - cross-beat ties (`~`) so every bar sums to exact `bar_16ths` with 0 barcheck warnings.
    """
    is_rest = pitch_tok == "0"
    tokens: list[str] = []
    pos = start_in_bar
    first = True
    prev_was_full_beat = False

    while pos < end_in_bar:
        rem = end_in_bar - pos
        on_beat = (pos % beat_size) == 0

        if on_beat and rem >= beat_size:
            if rem == 16 and pos == 0:
                if is_rest:
                    tokens.extend(["0", "0", "0", "0"])
                elif first:
                    tokens.extend([pitch_tok, "-", "-", "-"])
                elif prev_was_full_beat:
                    tokens.extend(["-", "-", "-", "-"])
                else:
                    tokens.extend(["~", pitch_tok, "-", "-", "-"])
                pos += 16
                prev_was_full_beat = True
            elif rem >= 12 and (rem == 12 or rem % beat_size == 0):
                if is_rest:
                    tokens.extend(["0", "0", "0"])
                elif first:
                    tokens.extend([pitch_tok, "-", "-"])
                elif prev_was_full_beat:
                    tokens.extend(["-", "-", "-"])
                else:
                    tokens.extend(["~", pitch_tok, "-", "-"])
                pos += 12
                prev_was_full_beat = True
            elif rem >= 8:
                if is_rest:
                    tokens.extend(["0", "0"])
                elif first:
                    tokens.extend([pitch_tok, "-"])
                elif prev_was_full_beat:
                    tokens.extend(["-", "-"])
                else:
                    tokens.extend(["~", pitch_tok, "-"])
                pos += 8
                prev_was_full_beat = True
            elif rem == 6 and not is_rest and first:
                # Dotted quarter (1.5 beats = 6 sixteenths) starting cleanly on a beat
                tokens.append(f"{pitch_tok}.")
                pos += 6
                prev_was_full_beat = False
            else:
                if is_rest:
                    tokens.append("0")
                elif first:
                    tokens.append(pitch_tok)
                elif prev_was_full_beat:
                    tokens.append("-")
                else:
                    tokens.extend(["~", pitch_tok])
                pos += beat_size
                prev_was_full_beat = True
        else:
            next_beat = ((pos // beat_size) + 1) * beat_size
            chunk_end = min(end_in_bar, next_beat)
            chunk = chunk_end - pos  # 1, 2, or 3 sixteenths

            if is_rest:
                if chunk == 3:
                    if pos % beat_size == 0:
                        tokens.extend(["q0", "s0"])
                    else:
                        tokens.extend(["s0", "q0"])
                elif chunk == 2:
                    tokens.append("q0")
                else:
                    tokens.append("s0")
            else:
                if not first:
                    tokens.append("~")
                if chunk == 3:
                    tokens.append(f"q{pitch_tok}.")
                elif chunk == 2:
                    tokens.append(f"q{pitch_tok}")
                else:
                    tokens.append(f"s{pitch_tok}")
            pos = chunk_end
            prev_was_full_beat = False

        first = False

    return tokens


def _emit_bar_tokens_16th(
    bar_slots: list[tuple[str | None, bool]],
    *,
    beat_size: int = 4,
) -> list[str]:
    """Convert a single bar of 16th-note slots `[(pitch_or_None, is_onset), ...]` into jianpu-ly tokens.

    Each element is `(pitch_tok, is_onset)` where `pitch_tok is None` (or `'0'`) denotes a rest.
    Decomposes every note and rest strictly at quarter-note beat boundaries.
    """
    bar_len = len(bar_slots)
    tokens: list[str] = []
    pos = 0
    while pos < bar_len:
        pitch_tok, _ = bar_slots[pos]
        norm_pitch = "0" if (pitch_tok is None or pitch_tok == "0") else pitch_tok
        run_end = pos + 1
        while run_end < bar_len:
            next_pitch, next_onset = bar_slots[run_end]
            next_norm = "0" if (next_pitch is None or next_pitch == "0") else next_pitch
            if next_norm != norm_pitch or next_onset:
                break
            run_end += 1
        tokens.extend(_emit_span_tokens_16th(norm_pitch, pos, run_end, beat_size=beat_size))
        pos = run_end
    return tokens


def _apply_legato_merge_16th(
    grid_note_idx: list[int | None],
    grid_onset: list[bool],
    notes: list[NoteEvent],
    note_is_melisma: list[bool],
    *,
    max_phrase_gap_sec: float = 0.35,
) -> None:
    """Close single-slot (1/16th-note) micro-rests between consecutive notes in the same phrase.

    Prevents distracting `s0` micro-rests inside continuous vocal phrases and ensures melisma
    notes remain contiguous with their parent note so slurs `( ... )` attach cleanly.
    """
    grid_len = len(grid_note_idx)
    for t in range(1, grid_len - 1):
        if grid_note_idx[t] is not None:
            continue
        prev_idx = grid_note_idx[t - 1]
        next_idx = grid_note_idx[t + 1]
        if prev_idx is None or next_idx is None:
            continue
        gap_sec = notes[next_idx].start - notes[prev_idx].end
        next_is_mel = (next_idx < len(note_is_melisma)) and note_is_melisma[next_idx]
        if next_is_mel or gap_sec <= max_phrase_gap_sec:
            grid_note_idx[t] = prev_idx
            grid_onset[t] = False


def align_lyrics_to_notes(
    notes: list[NoteEvent],
    lyrics: list[LyricChar],
    tolerance_sec: float = 0.30,
) -> list[str]:
    """Monotonically align each Chinese lyric character to the closest vocal note onset."""
    if not notes or not lyrics:
        return []

    assigned: list[str] = [""] * len(notes)
    note_idx = 0

    for lyr in lyrics:
        best_i = None
        best_dist = tolerance_sec + 1.0
        for i in range(note_idx, len(notes)):
            dist = abs(notes[i].start - lyr.start)
            if dist <= tolerance_sec and dist < best_dist:
                best_dist = dist
                best_i = i
            elif notes[i].start - lyr.start > tolerance_sec:
                break
        if best_i is not None:
            assigned[best_i] = lyr.char
            note_idx = best_i + 1

    return assigned


def _extract_quantized_notes(
    grid_note_idx: list[int | None],
    grid_onset: list[bool],
    notes: list[NoteEvent],
    note_is_melisma: list[bool],
    assigned_by_note_idx: dict[int, str],
) -> list[QuantizedNote]:
    """Extract contiguous quantized vocal notes (merging cross-bar ties into single notes)."""
    q_notes: list[QuantizedNote] = []
    grid_len = len(grid_note_idx)
    t = 0
    has_prev_note = False
    while t < grid_len:
        n_idx = grid_note_idx[t]
        if n_idx is None:
            has_prev_note = False
            t += 1
            continue
        if not grid_onset[t]:
            # Defensive: continuation without onset should not happen globally, advance safely
            t += 1
            continue
        run_end = t + 1
        while run_end < grid_len and grid_note_idx[run_end] == n_idx and not grid_onset[run_end]:
            run_end += 1

        is_mel = bool(n_idx < len(note_is_melisma) and note_is_melisma[n_idx] and has_prev_note)
        lyric = "" if is_mel else assigned_by_note_idx.get(n_idx, "")
        q_notes.append(
            QuantizedNote(
                start_slot=t,
                end_slot=run_end,
                midi=notes[n_idx].midi,
                lyric=lyric,
                is_melisma=is_mel,
                note_idx=n_idx,
            )
        )
        has_prev_note = True
        t = run_end
    return q_notes


def build_quantized_score(
    song: dict[str, Any],
    lyrics: list[LyricChar] | None = None,
    *,
    title: str | None = None,
    official_lyrics_text: str | None = None,
    grid_subdivision: int = 8,
    vocal_notes_aligned: list[AlignedVocalNote] | None = None,
    beat_this_downbeats: list[float] | None = None,
) -> QuantizedScore:
    """Build the shared quantized vocal melody & beat-grid score used by `.jly`/PDF and `.ustx`."""
    if grid_subdivision not in (8, 16):
        raise ValueError(f"Unsupported grid_subdivision: {grid_subdivision!r} (expected 8 or 16)")

    lyrics_list = lyrics or []
    song_title = title or song.get("title", "Untitled")
    orig_key = song.get("key", "C")
    jly_key, tonic_pc, use_flats = parse_key_signature(orig_key)
    time_sig = song.get("time_signature", "4/4")
    tempo_float = float(song.get("tempo", 90.0))
    tempo_int = int(round(tempo_float))

    num, den = (int(x) for x in time_sig.split("/"))
    beats_per_bar = num * (4.0 / den)
    bar_8ths = int(round(beats_per_bar * 2))
    bar_subdivs = int(round(beats_per_bar * (grid_subdivision / 4.0)))
    sec_per_beat = 60.0 / max(tempo_int, 30)
    sec_per_8th = sec_per_beat / 2.0

    chords: list[ChordEvent] = song["chords"]

    # Resolve vocal notes (Direction-B Vocal2Midi aligned notes vs legacy SheetSage2 notes)
    reconciled_vocal: list[AlignedVocalNote] | None = None
    vocal2midi_stats: dict[str, Any] | None = None
    if vocal_notes_aligned is not None:
        if official_lyrics_text is not None:
            reconciled_vocal, vocal2midi_stats = reconcile_official_traditional_lyrics(
                vocal_notes_aligned,
                official_lyrics_text,
            )
        else:
            reconciled_vocal = list(vocal_notes_aligned)
            vocal2midi_stats = {
                "official_char_count": 0,
                "vocal_note_count": len(reconciled_vocal),
                "lyrical_note_count": sum(1 for n in reconciled_vocal if not n.is_melisma and n.lyric),
                "melisma_note_count": sum(1 for n in reconciled_vocal if n.is_melisma),
                "matched_chars": sum(1 for n in reconciled_vocal if not n.is_melisma and n.lyric),
                "missing_official_chars": [],
                "ignored_slices_from_log": 0,
                "max_chars_per_note": max((len(n.lyric) for n in reconciled_vocal), default=0),
            }
        notes: list[NoteEvent] = [NoteEvent(n.start, n.end, n.midi) for n in reconciled_vocal]
        note_is_melisma: list[bool] = [bool(n.is_melisma) for n in reconciled_vocal]
    else:
        notes = song["notes"]
        note_is_melisma = [False] * len(notes)

    total_sec = max(
        [n.end for n in notes] + [c.end for c in chords] + [beats_per_bar * sec_per_beat]
    )
    if beat_this_downbeats:
        downbeats: list[float] = [float(x) for x in beat_this_downbeats]
        downbeat_source = "beat_this"
    else:
        downbeats = [float(x) for x in (song.get("downbeats") or [])]
        downbeat_source = "events" if downbeats else "tempo_fallback"

    mapper = BeatGridMapper(
        downbeats=downbeats,
        bar_8ths=bar_8ths,
        fallback_sec_per_8th=sec_per_8th,
        max_sec=total_sec,
        bar_subdivs=bar_subdivs,
    )
    total_8ths = max(bar_8ths, int(round(mapper.time_to_8th_float(total_sec))))
    total_bars = max(1, (total_8ths + bar_8ths - 1) // bar_8ths)
    grid_len = total_bars * bar_subdivs

    # Quantize monophonic vocal melody onto beat-warped grid without silently dropping note onsets
    grid_note_idx: list[int | None] = [None] * grid_len
    grid_onset: list[bool] = [False] * grid_len

    for idx, n in enumerate(notes):
        s_slot = mapper.time_to_slot(n.start, grid_len)
        e_slot = mapper.time_to_end_slot(s_slot, n.end, grid_len)
        # If an onset lands on another note's exact onset slot, nudge forward to the nearest free slot
        if grid_onset[s_slot]:
            max_nudge = 8 if reconciled_vocal is not None else 1
            for delta in range(1, max_nudge + 1):
                if s_slot + delta < grid_len and not grid_onset[s_slot + delta]:
                    s_slot += delta
                    e_slot = max(e_slot, s_slot + 1)
                    break
        if not grid_onset[s_slot]:
            grid_note_idx[s_slot] = idx
            grid_onset[s_slot] = True
            for t in range(s_slot + 1, e_slot):
                if grid_note_idx[t] is None:
                    grid_note_idx[t] = idx
                    grid_onset[t] = False

    # Close single-slot (1/16th) micro-rests inside continuous vocal phrases in 16th-note mode
    if grid_subdivision == 16 and notes:
        _apply_legato_merge_16th(grid_note_idx, grid_onset, notes, note_is_melisma)

    # Collect exact rendered note onsets in chronological order for 1-to-1 lyric alignment
    rendered_note_indices: list[int] = [
        grid_note_idx[t] for t in range(grid_len) if grid_onset[t] and grid_note_idx[t] is not None
    ]
    assigned_by_note_idx: dict[int, str] = {}
    if reconciled_vocal is not None:
        for ni in rendered_note_indices:
            if not reconciled_vocal[ni].is_melisma:
                assigned_by_note_idx[ni] = reconciled_vocal[ni].lyric
    elif official_lyrics_text is not None and rendered_note_indices:
        rendered_spans = [(notes[ni].start, notes[ni].end) for ni in rendered_note_indices]
        timed_asr = [TimedChar(char=c.char, start=c.start, end=c.end) for c in lyrics_list]
        aligned_chars = align_official_lyrics_to_note_spans(
            rendered_spans, timed_asr, official_lyrics_text
        )
        for ni, ch in zip(rendered_note_indices, aligned_chars):
            assigned_by_note_idx[ni] = ch
    elif lyrics_list:
        raw_assigned = align_lyrics_to_notes(notes, lyrics_list)
        for ni, ch in enumerate(raw_assigned):
            assigned_by_note_idx[ni] = ch

    quantized_notes = _extract_quantized_notes(
        grid_note_idx,
        grid_onset,
        notes,
        note_is_melisma,
        assigned_by_note_idx,
    )

    return QuantizedScore(
        title=song_title,
        orig_key=orig_key,
        jly_key=jly_key,
        tonic_pc=tonic_pc,
        use_flats=use_flats,
        time_signature=time_sig,
        num=num,
        den=den,
        beats_per_bar=beats_per_bar,
        tempo=tempo_float,
        grid_subdivision=grid_subdivision,
        bar_8ths=bar_8ths,
        bar_subdivs=bar_subdivs,
        total_bars=total_bars,
        grid_len=grid_len,
        mapper=mapper,
        downbeat_source=downbeat_source,
        notes=notes,
        note_is_melisma=note_is_melisma,
        grid_note_idx=grid_note_idx,
        grid_onset=grid_onset,
        rendered_note_indices=rendered_note_indices,
        assigned_by_note_idx=assigned_by_note_idx,
        quantized_notes=quantized_notes,
        reconciled_vocal=reconciled_vocal,
        vocal2midi_stats=vocal2midi_stats,
    )


def build_jly_text(
    song: dict[str, Any],
    lyrics: list[LyricChar],
    title: str | None = None,
    subtitle: str | None = None,
    capo: str = "none",
    difficulty: str = "original",
    official_lyrics_text: str | None = None,
    grid_subdivision: int = 8,
    vocal_notes_aligned: list[AlignedVocalNote] | None = None,
    beat_this_downbeats: list[float] | None = None,
) -> str:
    """Build a barcheck-safe jianpu-ly (.jly) document from normalized song events and lyrics.

    Supports both legacy 8th-note mode (`grid_subdivision=8`) and Direction-B 16th-note mode
    (`grid_subdivision=16`, `vocal_notes_aligned`, `beat_this_downbeats`) with beat-boundary
    rhythm decomposition and `jianpu-ly` slur `( ... )` melisma notation.
    """
    qscore = build_quantized_score(
        song,
        lyrics,
        title=title,
        official_lyrics_text=official_lyrics_text,
        grid_subdivision=grid_subdivision,
        vocal_notes_aligned=vocal_notes_aligned,
        beat_this_downbeats=beat_this_downbeats,
    )

    song_title = qscore.title
    jly_key = qscore.jly_key
    tonic_pc = qscore.tonic_pc
    use_flats = qscore.use_flats
    time_sig = qscore.time_signature
    tempo = int(round(qscore.tempo))
    bar_8ths = qscore.bar_8ths
    bar_subdivs = qscore.bar_subdivs
    total_bars = qscore.total_bars
    grid_len = qscore.grid_len
    chord_grid_len = total_bars * bar_8ths
    mapper = qscore.mapper
    downbeat_source = qscore.downbeat_source
    notes = qscore.notes
    note_is_melisma = qscore.note_is_melisma
    grid_note_idx = qscore.grid_note_idx
    grid_onset = qscore.grid_onset
    rendered_note_indices = qscore.rendered_note_indices
    assigned_by_note_idx = qscore.assigned_by_note_idx
    reconciled_vocal = qscore.reconciled_vocal
    vocal2midi_stats = qscore.vocal2midi_stats

    chords: list[ChordEvent] = song["chords"]

    # Optional guitar Capo transposition & chord difficulty simplification (melody jianpu stays movable-Do!)
    capo_frets = 0
    play_key = jly_key
    capo_banner = ""
    capo_norm = str(capo or "none").strip().lower()
    diff_norm = str(difficulty or "original").strip().lower()

    if capo_norm == "auto":
        spans = [(c.symbol, c.end - c.start) for c in chords]
        plan = choose_best_capo(spans, jly_key, difficulty=diff_norm)
        capo_frets = plan.capo
        play_key = plan.play_key
        diff_label = {"easy": "新手簡易版", "standard": "標準彈唱版", "original": "原曲和弦"}[diff_norm]
        capo_banner = f"Key: {jly_key} | Play: {play_key} | Capo: {capo_frets}（{diff_label}，開放和弦 {int(plan.open_ratio * 100)}%）"
    elif capo_norm not in ("none", ""):
        capo_frets = int(capo_norm) % 12
        play_pc = (tonic_pc - capo_frets) % 12
        play_key = PC_TO_FLAT[play_pc] if PC_TO_FLAT[play_pc] in FLAT_PLAY_KEYS else PC_TO_SHARP[play_pc]
        diff_label = {"easy": "新手簡易版", "standard": "標準彈唱版", "original": "原曲和弦"}[diff_norm]
        capo_banner = f"Key: {jly_key} | Play: {play_key} | Capo: {capo_frets}（{diff_label}）"
    elif diff_norm != "original":
        diff_label = {"easy": "新手簡易版", "standard": "標準彈唱版"}[diff_norm]
        capo_banner = f"Key: {jly_key}（{diff_label}）"

    if capo_frets != 0 or diff_norm != "original":
        play_use_flats = play_key in FLAT_PLAY_KEYS
        chords = [
            ChordEvent(
                c.start,
                c.end,
                transform_chord_symbol(
                    c.symbol,
                    transpose_semitones=-capo_frets,
                    difficulty=diff_norm,
                    use_flats=play_use_flats,
                ),
            )
            for c in chords
        ]

    effective_subtitle = subtitle or capo_banner or None
    base_midi = choose_base_midi(notes, tonic_pc)

    # Render melody bar-by-bar (guaranteed exact bar_subdivs per bar) and collect aligned Hanzi lyrics
    bar_token_lists: list[list[str]] = []
    emitted_lyrics: list[str] = []
    has_lyrics = bool(assigned_by_note_idx)

    if grid_subdivision == 8 and reconciled_vocal is None:
        # Preserve exact legacy 8th-note emission path for 100% backward compatibility
        for b in range(total_bars):
            b_start = b * bar_8ths
            b_end = b_start + bar_8ths
            tokens: list[str] = []
            t = b_start
            while t < b_end:
                n_idx = grid_note_idx[t]
                run_end = t + 1
                while run_end < b_end and grid_note_idx[run_end] == n_idx and not grid_onset[run_end]:
                    run_end += 1
                dur_8ths = run_end - t
                if n_idx is None:
                    tokens.extend(_emit_duration_tokens("0", dur_8ths))
                else:
                    pitch = midi_to_jianpu_pitch(notes[n_idx].midi, tonic_pc, use_flats=use_flats, base_midi=base_midi)
                    is_continuation_across_bar = not grid_onset[t]
                    if is_continuation_across_bar:
                        toks = _emit_duration_tokens(pitch, dur_8ths)
                        if toks and toks[0] != "-":
                            tokens.append("~")
                        tokens.extend(toks)
                    else:
                        tokens.extend(_emit_duration_tokens(pitch, dur_8ths))
                        if has_lyrics:
                            ch = assigned_by_note_idx.get(n_idx, "")
                            emitted_lyrics.append(ch if ch else "—")
                t = run_end
            bar_token_lists.append(tokens)
    else:
        # Direction-B / 16th-note (or Vocal2Midi melisma-aware) bar-by-bar emission with slurs `( ... )`
        in_slur = False
        last_note_bar_idx: int | None = None

        for b in range(total_bars):
            b_start = b * bar_subdivs
            b_end = b_start + bar_subdivs
            tokens = []
            bar_token_lists.append(tokens)
            t = b_start

            while t < b_end:
                n_idx = grid_note_idx[t]
                run_end = t + 1
                while run_end < b_end and grid_note_idx[run_end] == n_idx and not grid_onset[run_end]:
                    run_end += 1
                start_in_bar = t - b_start
                end_in_bar = run_end - b_start

                if n_idx is None:
                    if in_slur and last_note_bar_idx is not None:
                        bar_token_lists[last_note_bar_idx].append(")")
                        in_slur = False
                    if grid_subdivision == 16:
                        tokens.extend(_emit_span_tokens_16th("0", start_in_bar, end_in_bar))
                    else:
                        tokens.extend(_emit_duration_tokens("0", end_in_bar - start_in_bar))
                    last_note_bar_idx = None
                else:
                    pitch = midi_to_jianpu_pitch(notes[n_idx].midi, tonic_pc, use_flats=use_flats, base_midi=base_midi)
                    is_continuation_across_bar = not grid_onset[t]
                    if grid_subdivision == 16:
                        span_toks = _emit_span_tokens_16th(pitch, start_in_bar, end_in_bar)
                    else:
                        span_toks = _emit_duration_tokens(pitch, end_in_bar - start_in_bar)

                    if is_continuation_across_bar:
                        # Attach tie to the end of the previous bar so LilyPond has 0 unattached-tie warnings
                        if b > 0 and bar_token_lists[b - 1]:
                            bar_token_lists[b - 1].append("~")
                        tokens.extend(span_toks)
                        last_note_bar_idx = b
                    else:
                        is_mel = (n_idx < len(note_is_melisma)) and note_is_melisma[n_idx]
                        if is_mel and last_note_bar_idx is not None:
                            if not in_slur:
                                bar_token_lists[last_note_bar_idx].append("(")
                                in_slur = True
                            tokens.extend(span_toks)
                            last_note_bar_idx = b
                            # Do NOT emit a lyric token in H:; LilyPond \lyricsto skips slurred melisma notes!
                        else:
                            if in_slur and last_note_bar_idx is not None:
                                bar_token_lists[last_note_bar_idx].append(")")
                                in_slur = False
                            tokens.extend(span_toks)
                            last_note_bar_idx = b
                            if has_lyrics:
                                ch = assigned_by_note_idx.get(n_idx, "")
                                emitted_lyrics.append(ch if ch else "—")
                t = run_end

        if in_slur and last_note_bar_idx is not None:
            bar_token_lists[last_note_bar_idx].append(")")

    bar_strings = [" ".join(toks) for toks in bar_token_lists]

    # Quantize chords onto beat-warped 8th-note grid bar-by-bar
    chord_grid: list[str] = ["N"] * chord_grid_len
    for c in chords:
        # Ignore leading-silence N chord before Bar 1's real downbeat
        if mapper.use_grid and c.end <= mapper.leading_offset_sec + 1e-3:
            continue
        s_slot = mapper.time_to_8th_slot(c.start, chord_grid_len)
        e_slot = mapper.time_to_8th_end_slot(s_slot, c.end, chord_grid_len)
        for t in range(s_slot, e_slot):
            chord_grid[t] = c.symbol

    timing_rep = verify_timing_alignment(
        mapper=mapper,
        rendered_bars=total_bars,
        chord_starts=[(c.start, c.symbol) for c in chords],
        strict=False,
    )
    song["_timing_report"] = timing_rep
    song["_grid_subdivision"] = grid_subdivision
    song["_downbeat_source"] = downbeat_source
    song["_vocal_notes_count"] = len(rendered_note_indices)
    song["_max_chars_per_note"] = max(
        (len(tok) for tok in emitted_lyrics if tok != "—"),
        default=0,
    )
    if vocal2midi_stats is not None:
        prev_stats = song.get("_vocal2midi_stats")
        if isinstance(prev_stats, dict) and vocal2midi_stats.get("mode") == "already_reconciled":
            song["_vocal2midi_stats"] = prev_stats
        else:
            if isinstance(prev_stats, dict) and prev_stats.get("ignored_slices_from_log"):
                vocal2midi_stats["ignored_slices_from_log"] = prev_stats["ignored_slices_from_log"]
            song["_vocal2midi_stats"] = vocal2midi_stats

    chord_lines: list[str] = []
    for b in range(total_bars):
        b_start = b * bar_8ths
        b_end = b_start + bar_8ths
        b_chords: list[str] = []
        t = b_start
        while t < b_end:
            sym = chord_grid[t]
            run_end = t + 1
            while run_end < b_end and chord_grid[run_end] == sym:
                run_end += 1
            dur_beats = (run_end - t) * 0.5
            b_chords.extend(format_chord_with_beats(sym, dur_beats))
            t = run_end
        chord_lines.append(" ".join(b_chords))

    # Assemble .jly document
    lines = [
        f"title={song_title}",
    ]
    if effective_subtitle:
        lines.append(f"subtitle={effective_subtitle}")
    lines.extend([
        "NoIndent",
        f"1={jly_key}",
        time_sig,
        f"4={tempo}",
        "",
        "chords=",
    ])
    for i in range(0, len(chord_lines), 4):
        lines.append(" ".join(chord_lines[i:i + 4]))
    lines.append("")

    for i in range(0, len(bar_strings), 4):
        lines.append(" | ".join(bar_strings[i:i + 4]) + " |")

    if emitted_lyrics:
        lines.append("")
        lines.append("H:")
        # Group into readable lines of ~16 chars
        for i in range(0, len(emitted_lyrics), 16):
            lines.append(" ".join(emitted_lyrics[i:i + 16]))

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build .jly (and optional PDF) from events.json + lyrics_chars.json")
    parser.add_argument("--events", type=Path, required=True, help="Path to SheetSage2 events.json")
    parser.add_argument("--lyrics", type=Path, default=None, help="Optional path to WhisperX lyrics_chars.json (used for timing)")
    parser.add_argument(
        "--official-lyrics",
        type=Path,
        default=None,
        help="User-provided official lyrics (.txt or .pdf). ASR is used ONLY for timing; 100%% of emitted lyrics are verified against this file.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output .jly path")
    parser.add_argument("--title", default=None, help="Override song title")
    parser.add_argument("--subtitle", default=None, help="Optional subtitle")
    parser.add_argument(
        "--capo",
        default="none",
        help="Guitar capo fret: 'none' (default), 'auto' (optimize open chords), or integer 0..11",
    )
    parser.add_argument(
        "--difficulty",
        choices=["original", "standard", "easy"],
        default="original",
        help="Guitar chord simplification level",
    )
    parser.add_argument(
        "--grid-subdivision",
        type=int,
        choices=[8, 16],
        default=8,
        help="Melody quantization grid subdivision: 8 (8th-note, default) or 16 (16th-note beat-boundary)",
    )
    parser.add_argument(
        "--vocal-csv",
        type=Path,
        default=None,
        help="Optional Vocal2Midi CSV (onset,offset,pitch,lyric) replacing SheetSage2 vocal notes",
    )
    parser.add_argument(
        "--asr-match-log",
        type=Path,
        default=None,
        help="Optional Vocal2Midi asr_match_log path for reconciliation diagnostics",
    )
    parser.add_argument(
        "--beat-this-json",
        type=Path,
        default=None,
        help="Optional CPJKU/beat_this JSON providing unified real downbeats/beats",
    )
    parser.add_argument("--render-pdf", action="store_true", help="Also compile .jly into PDF via LilyPond")
    parser.add_argument("--png", action="store_true", help="Also render PNG preview (with --render-pdf)")
    args = parser.parse_args()

    song = load_song_events(args.events)
    lyrics = load_lyrics_chars(args.lyrics)

    official_raw_text: str | None = None
    if args.official_lyrics is not None:
        official_raw_text = read_official_lyrics_raw(args.official_lyrics)

    vocal_notes_aligned: list[AlignedVocalNote] | None = None
    if args.vocal_csv is not None:
        raw_vocal = load_vocal2midi_csv(args.vocal_csv)
        if official_raw_text is not None:
            vocal_notes_aligned, v_stats = reconcile_official_traditional_lyrics(
                raw_vocal,
                official_raw_text,
                asr_match_log_path=args.asr_match_log,
            )
            song["_vocal2midi_stats"] = v_stats
        else:
            vocal_notes_aligned = raw_vocal

    beat_this_downbeats: list[float] | None = None
    if args.beat_this_json is not None:
        bt = load_beat_this_json(args.beat_this_json)
        beat_this_downbeats = bt.get("downbeats") or None
        if bt.get("estimated_bpm"):
            song["tempo"] = float(bt["estimated_bpm"])

    jly_text = build_jly_text(
        song,
        lyrics,
        title=args.title,
        subtitle=args.subtitle,
        capo=args.capo,
        difficulty=args.difficulty,
        official_lyrics_text=official_raw_text,
        grid_subdivision=args.grid_subdivision,
        vocal_notes_aligned=vocal_notes_aligned,
        beat_this_downbeats=beat_this_downbeats,
    )

    if official_raw_text is not None:
        report = verify_jly_lyrics_against_official(jly_text, official_raw_text, strict=True)
        print(f"lyrics_verify: {report.message}")

    timing_rep = song.get("_timing_report")
    if timing_rep is not None:
        print(f"timing_verify: {timing_rep.message}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(jly_text, encoding="utf-8", newline="\n")
    print(f"jly: {args.out}")

    if args.render_pdf:
        outputs = render_jly(args.out, output_dir=args.out.parent, also_png=args.png)
        for k, v in outputs.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
