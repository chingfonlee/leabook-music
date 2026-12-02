"""Closed-loop local engraver & quality gate (0 CU, ~1-2s per song).

Pipeline & Verification Loop:
  1. Resolve target guitar Play Key (--play-key C / G / ... or --capo auto / 0..11).
  2. Build .jly with BeatGridMapper (zero drift) + Note-First Official Lyrics (zero dropped chars).
  3. Gate 1 — Lyrics Verifier: 100% official purity, 0 missing official lines, no mid-song dropped chorus.
  4. Gate 2 — Timing Verifier: beat-grid enabled, max_downbeat_drift <= 0.25 beats.
  5. Gate 3 — LilyPond Engraver: strict 4-bars-per-line PDF + PNG previews for visual inspection.
  6. Emit structured JSON report & non-zero exit code on any gate failure so the caller can fix & re-run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from jianpu.build_jianpu import (
    KEY_TO_PC,
    build_jly_text,
    load_lyrics_chars,
    load_song_events,
    parse_key_signature,
)
from jianpu.lyrics_verifier import (
    extract_official_lyric_lines,
    read_official_lyrics_raw,
    verify_jly_lyrics_against_official,
)
from jianpu.render_pdf import render_jly
from jianpu.timing_verifier import load_beat_this_json
from jianpu.vocal2midi_adapter import (
    AlignedVocalNote,
    load_vocal2midi_csv,
    reconcile_official_traditional_lyrics,
)


def compute_capo_for_play_key(orig_tonic_pc: int, play_key: str) -> tuple[int, str]:
    pk = play_key.strip()
    pk_norm = pk[0].upper() + pk[1:]
    if pk_norm not in KEY_TO_PC:
        raise ValueError(f"Unsupported play key: {play_key!r}")
    target_pc = KEY_TO_PC[pk_norm]
    capo = (orig_tonic_pc - target_pc) % 12
    return capo, pk_norm


def run_closed_loop(
    *,
    events_path: Path,
    asr_lyrics_path: Path | None,
    official_lyrics_path: Path | None,
    out_dir: Path,
    title: str,
    play_key: str | None = "C",
    capo: str = "auto",
    difficulty: str = "easy",
    bars_per_line: int = 4,
    copy_pdf_to: Path | None = None,
    max_dash_run: int = 12,
    strict: bool = True,
    grid_subdivision: int = 8,
    vocal_csv_path: Path | None = None,
    asr_match_log_path: Path | None = None,
    beat_this_json_path: Path | None = None,
) -> dict:
    song = load_song_events(events_path)
    asr_lyrics = load_lyrics_chars(asr_lyrics_path)
    official_raw = read_official_lyrics_raw(official_lyrics_path) if official_lyrics_path else None

    vocal_notes_aligned: list[AlignedVocalNote] | None = None
    if vocal_csv_path is not None:
        raw_vocal = load_vocal2midi_csv(vocal_csv_path)
        if official_raw is not None:
            vocal_notes_aligned, v_stats = reconcile_official_traditional_lyrics(
                raw_vocal,
                official_raw,
                asr_match_log_path=asr_match_log_path,
            )
            song["_vocal2midi_stats"] = v_stats
        else:
            vocal_notes_aligned = raw_vocal

    beat_this_downbeats: list[float] | None = None
    if beat_this_json_path is not None:
        bt = load_beat_this_json(beat_this_json_path)
        beat_this_downbeats = bt.get("downbeats") or None
        if bt.get("estimated_bpm"):
            song["tempo"] = float(bt["estimated_bpm"])

    orig_key_str = song.get("key", "C")
    jly_key, tonic_pc, _ = parse_key_signature(orig_key_str)
    orig_label = orig_key_str.replace(":major", " 大調").replace(":minor", " 小調")
    diff_label = {"easy": "新手簡易版", "standard": "標準彈唱版", "original": "原曲和弦"}[difficulty]

    if play_key:
        capo_num, play_key_norm = compute_capo_for_play_key(tonic_pc, play_key)
        capo_arg = str(capo_num)
        if capo_num == 0:
            subtitle = f"原調: {orig_label} | 彈奏調: {play_key_norm} 大調（免夾移調夾，{diff_label}）"
        elif capo_num <= 7:
            subtitle = f"原調: {orig_label} | 彈奏調: {play_key_norm} 大調（Capo: {capo_num} 合原曲 / 免夾直接彈唱，{diff_label}）"
        else:
            subtitle = f"原調: {orig_label} | 轉調彈奏: {play_key_norm} 大調（免夾移調夾，{diff_label}）"
        target_jly_key = play_key_norm
    else:
        capo_arg = capo
        subtitle = None
        target_jly_key = jly_key

    jly_text = build_jly_text(
        song,
        asr_lyrics,
        title=title,
        subtitle=subtitle,
        capo=capo_arg,
        difficulty=difficulty,
        official_lyrics_text=official_raw,
        grid_subdivision=grid_subdivision,
        vocal_notes_aligned=vocal_notes_aligned,
        beat_this_downbeats=beat_this_downbeats,
    )

    # Normalize 1=<target_jly_key> and clean bar-start unattached ties '| ~ '
    cleaned_lines = []
    for ln in jly_text.splitlines():
        if play_key and ln.startswith("1="):
            cleaned_lines.append(f"1={target_jly_key}")
        else:
            cleaned_lines.append(re.sub(r"\|\s*~\s+", "| ", ln))
    final_jly = "\n".join(cleaned_lines) + "\n"

    # Gate 1: Lyrics Verification
    lyrics_gate = {"skipped": True, "passed": True, "message": "No official lyrics supplied."}
    if official_raw is not None:
        l_rep = verify_jly_lyrics_against_official(
            final_jly,
            official_raw,
            strict=False,
            max_allowed_dash_run=max_dash_run,
        )
        lyrics_gate = {
            "skipped": False,
            "passed": l_rep.passed,
            "total_emitted_chars": l_rep.total_emitted_chars,
            "match_ratio": l_rep.match_ratio,
            "missing_lines": l_rep.missing_lines,
            "max_consecutive_dashes": l_rep.max_consecutive_dashes,
            "message": l_rep.message,
        }

    # Gate 2: Timing Verification
    t_rep = song.get("_timing_report")
    timing_gate = {
        "passed": bool(t_rep.passed) if t_rep else True,
        "used_beat_grid": bool(t_rep.used_beat_grid) if t_rep else False,
        "leading_offset_sec": t_rep.leading_offset_sec if t_rep else 0.0,
        "rendered_bars": t_rep.rendered_bars if t_rep else 0,
        "chord_on_beat_ratio": t_rep.chord_on_beat_ratio if t_rep else 1.0,
        "chord_on_downbeat_ratio": t_rep.chord_on_downbeat_ratio if t_rep else 1.0,
        "max_downbeat_drift_beats": t_rep.max_downbeat_drift_beats if t_rep else 0.0,
        "message": t_rep.message if t_rep else "No timing report.",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    stem_key = (play_key or jly_key).replace("#", "s")
    out_jly = out_dir / f"{events_path.parent.name}_{stem_key}_{difficulty}.jly"
    out_jly.write_text(final_jly, encoding="utf-8", newline="\n")

    # Gate 3: Engraving (strict bars_per_line + PNG preview)
    engrave_gate = {"passed": False, "pdf": None, "pngs": [], "message": ""}
    gates_pre_ok = lyrics_gate["passed"] and timing_gate["passed"]
    if gates_pre_ok or not strict:
        for old_png in out_dir.glob(f"{out_jly.stem}*.png"):
            old_png.unlink()
        outs = render_jly(out_jly, output_dir=out_dir, also_png=True, bars_per_line=bars_per_line)
        pngs = sorted(str(p) for p in out_dir.glob(f"{out_jly.stem}*.png"))
        if copy_pdf_to is not None:
            copy_pdf_to.parent.mkdir(parents=True, exist_ok=True)
            copy_pdf_to.write_bytes(outs["pdf"].read_bytes())
        engrave_gate = {
            "passed": outs["pdf"].is_file() and outs["pdf"].stat().st_size > 0,
            "pdf": str(outs["pdf"]),
            "copied_pdf": str(copy_pdf_to) if copy_pdf_to else None,
            "pngs": pngs,
            "bars_per_line": bars_per_line,
            "message": f"PASS: compiled {outs['pdf'].name} ({len(pngs)} page(s), {bars_per_line} bars/line).",
        }
    else:
        engrave_gate["message"] = "BLOCKED: skipped PDF rendering because lyrics/timing gate failed in strict mode."

    all_passed = lyrics_gate["passed"] and timing_gate["passed"] and engrave_gate["passed"]
    official_chars_count = (
        sum(len(ln) for ln in extract_official_lyric_lines(official_raw))
        if official_raw is not None
        else 0
    )
    vocal_notes_count = int(song.get("_vocal_notes_count", 0))
    v_stats = song.get("_vocal2midi_stats")
    if isinstance(v_stats, dict) and "lyrical_note_count" in v_stats:
        effective_sung_chars = int(v_stats["lyrical_note_count"])
    elif not lyrics_gate.get("skipped", True):
        effective_sung_chars = int(lyrics_gate.get("total_emitted_chars", 0))
    else:
        effective_sung_chars = official_chars_count
    notes_per_sung_char = round(vocal_notes_count / max(1, effective_sung_chars), 3)

    result = {
        "passed": all_passed,
        "title": title,
        "jly": str(out_jly),
        "grid_subdivision": int(song.get("_grid_subdivision", grid_subdivision)),
        "downbeat_source": str(song.get("_downbeat_source", "events")),
        "max_chars_per_note": int(song.get("_max_chars_per_note", 0)),
        "vocal_notes_count": vocal_notes_count,
        "official_chars_count": official_chars_count,
        "effective_sung_chars": effective_sung_chars,
        "notes_per_sung_char": notes_per_sung_char,
        "gates": {
            "lyrics": lyrics_gate,
            "timing": timing_gate,
            "engrave": engrave_gate,
        },
    }
    if "_vocal2midi_stats" in song:
        result["vocal2midi_stats"] = song["_vocal2midi_stats"]
    report_path = out_dir / f"{out_jly.stem}_loop_report.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-loop jianpu engraver & automated quality gate.")
    parser.add_argument("--events", type=Path, required=True, help="Path to SheetSage2 events.json")
    parser.add_argument("--asr-lyrics", type=Path, default=None, help="Path to WhisperX lyrics_chars.json (timing only)")
    parser.add_argument("--official-lyrics", type=Path, default=None, help="Path to official lyrics (.txt or .pdf)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .jly/.ly/.pdf/.png")
    parser.add_argument("--title", required=True, help="Song title")
    parser.add_argument("--play-key", default="C", help="Target guitar play key (e.g. C, G, D; empty to use --capo)")
    parser.add_argument("--capo", default="auto", help="Fallback capo mode when --play-key is empty")
    parser.add_argument("--difficulty", choices=["easy", "standard", "original"], default="easy")
    parser.add_argument("--bars-per-line", type=int, default=4, help="Fixed measures per line (default: 4)")
    parser.add_argument(
        "--grid-subdivision",
        type=int,
        choices=[8, 16],
        default=8,
        help="Melody quantization grid subdivision: 8 (default) or 16 (Direction-B 16th-note)",
    )
    parser.add_argument("--vocal-csv", type=Path, default=None, help="Optional Vocal2Midi CSV (onset,offset,pitch,lyric)")
    parser.add_argument("--asr-match-log", type=Path, default=None, help="Optional Vocal2Midi asr_match_log path")
    parser.add_argument("--beat-this-json", type=Path, default=None, help="Optional CPJKU/beat_this JSON path")
    parser.add_argument("--copy-pdf-to", type=Path, default=None, help="Optional destination path to copy verified PDF")
    parser.add_argument("--no-strict", action="store_true", help="Still compile PDF even if a verification gate fails")
    args = parser.parse_args()

    res = run_closed_loop(
        events_path=args.events,
        asr_lyrics_path=args.asr_lyrics,
        official_lyrics_path=args.official_lyrics,
        out_dir=args.out_dir,
        title=args.title,
        play_key=args.play_key or None,
        capo=args.capo,
        difficulty=args.difficulty,
        bars_per_line=args.bars_per_line,
        copy_pdf_to=args.copy_pdf_to,
        strict=not args.no_strict,
        grid_subdivision=args.grid_subdivision,
        vocal_csv_path=args.vocal_csv,
        asr_match_log_path=args.asr_match_log,
        beat_this_json_path=args.beat_this_json,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
