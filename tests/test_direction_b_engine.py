"""Comprehensive unit tests for the Direction-B 16th-note Jianpu & Vocal2Midi engine.

Covers:
  1. load_vocal2midi_csv: 4-col CSV parsing, -/+ melisma markers, float pitch rounding, <0.04s noise filtering.
  2. reconcile_official_traditional_lyrics: Hanzi & Pinyin modes (+ asr_match_log.txt), S2T 1-to-1 restoration,
     heteronym pinyin resolution, repeated chorus/verse support, max_chars_per_note <= 1, idempotency guard.
  3. load_beat_this_json & BeatGridMapper: 16th-note precision mapping (bar_subdivs=16, max_drift == 0.000).
  4. build_jly_text(..., grid_subdivision=16): beat-boundary 16th decomposition, legato micro-rest closing,
     slur `( ... )` melisma syntax, no `_` in H:, strict 16-sixteenths bar sum, and clean jianpu-ly translation.
  5. Backward compatibility: default grid_subdivision=8 behavior unchanged.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jianpu.build_jianpu import (
    ChordEvent,
    LyricChar,
    NoteEvent,
    _apply_legato_merge_16th,
    _emit_bar_tokens_16th,
    _emit_span_tokens_16th,
    build_jly_text,
)
from jianpu.timing_verifier import (
    BeatGridMapper,
    load_beat_this_json,
    regularize_downbeats,
    verify_timing_alignment,
)
from jianpu.verify_and_engrave_loop import run_closed_loop
from jianpu.vocal2midi_adapter import (
    AlignedVocalNote,
    load_vocal2midi_csv,
    reconcile_official_traditional_lyrics,
)


def _measure_bar_sixteenths(bar_str: str) -> int:
    """Independently compute the total duration (in 16th-note units) of a jianpu-ly bar string."""
    total = 0
    for tok in bar_str.split():
        # Strip non-duration symbols (ties, slurs, barlines)
        if tok in {"~", "(", ")", "|"}:
            continue
        t = tok.strip("()~")
        if not t:
            continue
        if t == "-":
            total += 4
            continue
        dotted = t.endswith(".")
        if dotted:
            t = t[:-1]
        if t.startswith("s"):
            base = 1
        elif t.startswith("q"):
            base = 2
        else:
            base = 4
        total += (base * 3 // 2) if dotted else base
    return total


def _extract_jly_bars(jly_text: str) -> list[str]:
    """Extract all bar strings from the melody section of a .jly document."""
    lines = jly_text.splitlines()
    in_chords = False
    bars: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s == "chords=":
            in_chords = True
            continue
        if in_chords:
            if not s:
                in_chords = False
            continue
        if s == "H:":
            break
        if "|" in s and not s.startswith(("title=", "subtitle=", "1=", "4=")):
            parts = [p.strip() for p in s.split("|") if p.strip()]
            bars.extend(parts)
    return bars


def _extract_h_section(jly_text: str) -> str:
    """Extract the raw text after `H:` in a .jly document."""
    marker = "\nH:\n"
    idx = jly_text.find(marker)
    if idx == -1:
        return ""
    return jly_text[idx + len(marker) :]


class TestLoadVocal2MidiCsv(unittest.TestCase):
    def test_standard_csv_melisma_rounding_and_noise_filter(self) -> None:
        csv_content = "\n".join([
            "onset,offset,pitch,lyric",
            "1.000,1.400,60.4,如",
            "1.400,1.430,62.0,雜",     # 0.03s < 0.04s -> filtered
            "1.450,1.450,62.0,零",     # 0.00s -> filtered
            "1.500,1.900,62.6,-",      # melisma '-', rounds to 63
            "1.900,2.300,63.5,+",      # melisma '+', rounds to 64
            "2.300,2.700,0.0,錯",      # invalid MIDI 0 -> filtered
            "2.700,3.100,128.0,超",    # invalid MIDI 128 -> filtered
            "0.500,0.900,59.7,早",     # out-of-order onset -> should be sorted first, rounds to 60
        ])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vocal.csv"
            p.write_text(csv_content, encoding="utf-8")
            notes = load_vocal2midi_csv(p)

        self.assertEqual(len(notes), 4)
        # Sorted by onset
        self.assertAlmostEqual(notes[0].start, 0.5)
        self.assertEqual(notes[0].midi, 60)
        self.assertEqual(notes[0].lyric, "早")
        self.assertFalse(notes[0].is_melisma)

        self.assertAlmostEqual(notes[1].start, 1.0)
        self.assertEqual(notes[1].midi, 60)
        self.assertEqual(notes[1].lyric, "如")
        self.assertFalse(notes[1].is_melisma)

        self.assertEqual(notes[2].midi, 63)
        self.assertEqual(notes[2].lyric, "")
        self.assertTrue(notes[2].is_melisma)

        self.assertEqual(notes[3].midi, 64)
        self.assertEqual(notes[3].lyric, "")
        self.assertTrue(notes[3].is_melisma)

    def test_headerless_csv_fallback(self) -> None:
        csv_content = "\n".join([
            "0.20,0.60,64.2,ru",
            "0.60,1.00,62.8,-",
        ])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "headerless.csv"
            p.write_text(csv_content, encoding="utf-8")
            notes = load_vocal2midi_csv(p)

        self.assertEqual(len(notes), 2)
        self.assertEqual(notes[0].midi, 64)
        self.assertEqual(notes[0].lyric, "ru")
        self.assertFalse(notes[0].is_melisma)
        self.assertEqual(notes[1].midi, 63)
        self.assertEqual(notes[1].lyric, "")
        self.assertTrue(notes[1].is_melisma)


class TestReconcileOfficialTraditionalLyrics(unittest.TestCase):
    def test_hanzi_s2t_1to1_and_never_stuffs_double_chars(self) -> None:
        official = "如果時間倒轉\n人生可以重來\n"
        # Simplified Chinese input with 1 melisma note and fewer lyrical notes than official chars
        notes = [
            AlignedVocalNote(0.0, 0.5, 60, "如"),
            AlignedVocalNote(0.5, 1.0, 62, "果"),
            AlignedVocalNote(1.0, 1.5, 64, "时"),
            AlignedVocalNote(1.5, 2.0, 65, "间"),
            AlignedVocalNote(2.0, 2.5, 64, "倒"),
            AlignedVocalNote(2.5, 3.0, 62, "转"),
            AlignedVocalNote(3.0, 3.3, 60, "", is_melisma=True),
            # Only 3 notes for "人生可以重來" (6 chars) -> must NOT stuff 2 chars into 1 note!
            AlignedVocalNote(3.5, 4.0, 64, "人"),
            AlignedVocalNote(4.0, 4.5, 65, "生"),
            AlignedVocalNote(4.5, 5.0, 67, "来"),
        ]
        reconciled, stats = reconcile_official_traditional_lyrics(notes, official)

        self.assertEqual(stats["mode"], "hanzi_dp")
        self.assertLessEqual(stats["max_chars_per_note"], 1)
        self.assertTrue(all(len(n.lyric) <= 1 for n in reconciled))
        # First 6 chars restored to Traditional Chinese 1-to-1
        self.assertEqual([n.lyric for n in reconciled[:6]], ["如", "果", "時", "間", "倒", "轉"])
        # Original input list must not be mutated
        self.assertEqual(notes[2].lyric, "时")

    def test_pinyin_heteronym_repeated_chorus_with_asr_match_log(self) -> None:
        official = "如果時間倒轉\n人生可以重來\n摸著我還愛著你\n"
        # Song repeats "如果時間倒轉" twice + heteronyms 重(chong), 著(zhu/zhe), 還(hai)
        pinyins = [
            "ru", "guo", "shi", "jian", "dao", "zhuan",
            "ren", "sheng", "ke", "yi", "chong", "lai",
            "mo", "zhu", "wo", "hai", "ai", "zhe", "ni",
            "ru", "guo", "shi", "jian", "dao", "zhuan",
        ]
        notes: list[AlignedVocalNote] = []
        t = 1.0
        for idx, py in enumerate(pinyins):
            notes.append(AlignedVocalNote(t, t + 0.35, 60 + (idx % 5), py, is_melisma=False))
            t += 0.35
            if idx == 5:
                # Insert a melisma note after "轉"
                notes.append(AlignedVocalNote(t, t + 0.25, 62, "", is_melisma=True))
                t += 0.25

        asr_log = "\n".join([
            "[chunk_0]",
            "Matched Lyric Segment: 如 果 時 間 倒 轉 人 生 可 以 重 來",
            "FA Pinyin (.lab): ru guo shi jian dao zhuan ren sheng ke yi chong lai",
            "",
            "[chunk_1]",
            "Matched Lyric Segment: 摸 著 我 還 愛 著 你",
            "FA Pinyin (.lab): mo zhu wo hai ai zhe ni",
            "",
            "[chunk_2]",
            "Matched Lyric Segment: 如 果 時 間 倒 轉",
            "FA Pinyin (.lab): ru guo shi jian dao zhuan",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "asr_match_log.txt"
            log_path.write_text(asr_log, encoding="utf-8")
            reconciled, stats = reconcile_official_traditional_lyrics(
                notes, official, asr_match_log_path=log_path
            )

        self.assertEqual(stats["mode"], "pinyin_chunk_guided")
        self.assertEqual(stats["max_chars_per_note"], 1)
        self.assertEqual(stats["missing_official_lines"], [])

        emitted = "".join(n.lyric for n in reconciled if not n.is_melisma)
        self.assertEqual(emitted, "如果時間倒轉人生可以重來摸著我還愛著你如果時間倒轉")
        # Melisma preserved at index 6
        self.assertTrue(reconciled[6].is_melisma)
        self.assertEqual(reconciled[6].lyric, "")

        # Idempotency guard: running a second pass preserves repeated sections identically
        reconciled_2, stats_2 = reconcile_official_traditional_lyrics(reconciled, official)
        self.assertEqual(stats_2["mode"], "already_reconciled")
        self.assertEqual(stats_2["max_chars_per_note"], 1)
        self.assertEqual(
            [(n.lyric, n.is_melisma) for n in reconciled_2],
            [(n.lyric, n.is_melisma) for n in reconciled],
        )

    def test_pinyin_mode_without_asr_match_log_heteronyms(self) -> None:
        official = "人生可以重來\n還原快樂音樂\n"
        pinyins = ["ren", "sheng", "ke", "yi", "chong", "lai", "huan", "yuan", "kuai", "le", "yin", "yue"]
        notes = []
        t = 0.0
        for i, py in enumerate(pinyins):
            if i == 6:
                t += 1.0  # phrase break > 0.45s
            notes.append(AlignedVocalNote(t, t + 0.3, 60, py))
            t += 0.3

        reconciled, stats = reconcile_official_traditional_lyrics(notes, official)
        self.assertEqual(stats["mode"], "pinyin_phonetic_dp")
        self.assertEqual(stats["max_chars_per_note"], 1)
        emitted = "".join(n.lyric for n in reconciled if not n.is_melisma)
        self.assertEqual(emitted, "人生可以重來還原快樂音樂")

    def test_outro_adlib_standalone_short_chunk_does_not_jump_to_song_start(self) -> None:
        official = "如果時間倒轉\n人生可以重來\n我的愛散了卻還在等著再回來\n"
        # Last short chunk (3 tokens) is an outro ad-lib "xiang hui lai" that Vocal2Midi
        # mis-matched to the song start "如果人" (index 0 < 10).
        pinyins = [
            "ru", "guo", "shi", "jian", "dao", "zhuan",
            "ren", "sheng", "ke", "yi", "chong", "lai",
            "wo", "de", "ai", "san", "le", "que", "hai", "zai", "deng", "zhu", "zai", "hui", "lai",
            "ru", "guo", "ren",
        ]
        notes = [AlignedVocalNote(i * 0.3, (i + 1) * 0.3, 60, py) for i, py in enumerate(pinyins)]
        asr_log = "\n".join([
            "[chunk_0]",
            "ASR Output: ru guo shi jian dao zhuan ren sheng ke yi chong lai",
            "Matched Lyric Segment: 如 果 時 間 倒 轉 人 生 可 以 重 來",
            "FA Pinyin (.lab): ru guo shi jian dao zhuan ren sheng ke yi chong lai",
            "",
            "[chunk_1]",
            "ASR Output: wo de ai san le que hai zai deng zhe zai hui lai",
            "Matched Lyric Segment: 我 的 愛 散 了 卻 還 在 等 著 再 回 來",
            "FA Pinyin (.lab): wo de ai san le que hai zai deng zhu zai hui lai",
            "",
            "[chunk_2]",
            "ASR Output: xiang hui lai",
            "Matched Lyric Segment: 如 果 人",
            "FA Pinyin (.lab): ru guo ren",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "asr_match_log.txt"
            log_path.write_text(asr_log, encoding="utf-8")
            reconciled, stats = reconcile_official_traditional_lyrics(
                notes, official, asr_match_log_path=log_path
            )

        emitted = "".join(n.lyric for n in reconciled if not n.is_melisma)
        self.assertTrue(emitted.endswith("等著再回來再回來"), f"Unexpected outro: {emitted[-10:]!r}")
        self.assertFalse(emitted.endswith("如果人"))
        self.assertEqual(stats["max_chars_per_note"], 1)
        self.assertEqual(stats["effective_sung_chars"], len(pinyins))
        self.assertEqual(stats["notes_per_sung_char"], 1.0)

    def test_outro_adlib_appended_inside_last_chunk_resolves_to_tail(self) -> None:
        official = "如果\n人生可以重來\n我的愛散了卻還在等著再回來\n"
        pinyins = [
            "ru", "guo", "ren", "sheng", "ke", "yi", "chong", "lai",
            "wo", "de", "ai", "san", "le", "que", "hai", "zai", "deng", "zhu", "zai", "hui", "lai",
            "ru", "guo", "ren",
        ]
        notes: list[AlignedVocalNote] = []
        t = 0.0
        for idx, py in enumerate(pinyins):
            notes.append(AlignedVocalNote(t, t + 0.3, 60, py, is_melisma=False))
            t += 0.3
            if idx in {7, 20}:
                notes.append(AlignedVocalNote(t, t + 0.2, 62, "", is_melisma=True))
                t += 0.2

        asr_log = "\n".join([
            "[chunk_0]",
            "ASR Output: ru guo ren sheng ke yi chong lai",
            "Matched Lyric Segment: 如 果 人 生 可 以 重 來",
            "FA Pinyin (.lab): ru guo ren sheng ke yi chong lai",
            "",
            "[chunk_1]",
            "ASR Output: wo de ai san le que hai zai deng zhe zai hui lai xiang hui lai",
            "Matched Lyric Segment: 我 的 愛 散 了 卻 還 在 等 著 再 回 來 如 果 人",
            "FA Pinyin (.lab): wo de ai san le que hai zai deng zhu zai hui lai ru guo ren",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "asr_match_log.txt"
            log_path.write_text(asr_log, encoding="utf-8")
            reconciled, stats = reconcile_official_traditional_lyrics(
                notes, official, asr_match_log_path=log_path
            )

        emitted = "".join(n.lyric for n in reconciled if not n.is_melisma)
        self.assertTrue(emitted.endswith("我的愛散了卻還在等著再回來再回來"), f"Unexpected outro: {emitted[-16:]!r}")
        self.assertFalse(emitted.endswith("如果人"))
        self.assertEqual(stats["max_chars_per_note"], 1)
        self.assertEqual(stats["effective_sung_chars"], 24)
        self.assertEqual(stats["notes_per_sung_char"], round(26 / 24, 3))

    def test_loop_report_includes_effective_sung_chars_and_notes_per_sung_char(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            events_path = root / "events.json"
            events_path.write_text(
                json.dumps(
                    {
                        "title": "報表口徑測試",
                        "key": "C:major",
                        "time_signature": "4/4",
                        "tempo": 120.0,
                        "downbeats": [0.0, 2.0, 4.0],
                        "chords": [
                            {"start": 0.0, "end": 2.0, "label": "C"},
                            {"start": 2.0, "end": 4.0, "label": "G"},
                        ],
                        "notes": [],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            official_path = root / "official.txt"
            official_path.write_text("如果時間\n", encoding="utf-8")
            # Repeated chorus: 8 sung chars + 2 melismas = 10 vocal notes vs 4 official chars
            vocal_csv = root / "vocal.csv"
            vocal_csv.write_text(
                "\n".join([
                    "onset,offset,pitch,lyric",
                    "0.00,0.35,60,ru",
                    "0.35,0.70,62,guo",
                    "0.70,1.05,64,shi",
                    "1.05,1.40,65,jian",
                    "1.40,1.70,64,-",
                    "2.00,2.35,60,ru",
                    "2.35,2.70,62,guo",
                    "2.70,3.05,64,shi",
                    "3.05,3.40,65,jian",
                    "3.40,3.70,64,-",
                ]),
                encoding="utf-8",
            )
            asr_log_path = root / "asr_match_log.txt"
            asr_log_path.write_text(
                "\n".join([
                    "[chunk_0]",
                    "ASR Output: ru guo shi jian",
                    "Matched Lyric Segment: 如 果 時 間",
                    "FA Pinyin (.lab): ru guo shi jian",
                    "",
                    "[chunk_1]",
                    "ASR Output: ru guo shi jian",
                    "Matched Lyric Segment: 如 果 時 間",
                    "FA Pinyin (.lab): ru guo shi jian",
                ]),
                encoding="utf-8",
            )
            beat_this_path = root / "beat_this.json"
            beat_this_path.write_text(
                json.dumps({"beats": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], "downbeats": [0.0, 2.0, 4.0]}),
                encoding="utf-8",
            )
            out_dir = root / "out"

            def _fake_render_jly(jly_path: Path, *, output_dir: Path, also_png: bool = True, bars_per_line: int = 4):
                pdf_path = output_dir / f"{jly_path.stem}.pdf"
                pdf_path.write_bytes(b"%PDF-1.4 dummy\n")
                return {"pdf": pdf_path}

            with mock.patch("jianpu.verify_and_engrave_loop.render_jly", side_effect=_fake_render_jly):
                res = run_closed_loop(
                    events_path=events_path,
                    asr_lyrics_path=None,
                    official_lyrics_path=official_path,
                    out_dir=out_dir,
                    title="報表口徑測試",
                    play_key="C",
                    difficulty="easy",
                    grid_subdivision=16,
                    vocal_csv_path=vocal_csv,
                    asr_match_log_path=asr_log_path,
                    beat_this_json_path=beat_this_path,
                )

            self.assertTrue(res["passed"])
            self.assertEqual(res["official_chars_count"], 4)
            self.assertEqual(res["vocal_notes_count"], 10)
            self.assertEqual(res["effective_sung_chars"], 8)
            self.assertEqual(res["notes_per_sung_char"], round(10 / 8, 3))
            report_files = list(out_dir.glob("*_loop_report.json"))
            self.assertEqual(len(report_files), 1)
            report_data = json.loads(report_files[0].read_text(encoding="utf-8"))
            self.assertEqual(report_data["effective_sung_chars"], 8)
            self.assertEqual(report_data["notes_per_sung_char"], 1.25)

    def test_idempotency_guard_preserves_repeated_sections_even_with_missing_line(self) -> None:
        official = "如果時間倒轉\n人生可以重來\n"
        # Already-reconciled Traditional Chinese notes repeating line 1 twice, but missing 1 char in line 2
        chars = list("如果時間倒轉人生可以重如果時間倒轉")
        notes = [AlignedVocalNote(i * 0.3, (i + 1) * 0.3, 60, ch) for i, ch in enumerate(chars)]

        rec, stats = reconcile_official_traditional_lyrics(notes, official)
        self.assertEqual(stats["mode"], "already_reconciled")
        # Must NOT fall back to hanzi_dp and truncate the repeated chorus!
        self.assertEqual(len(rec), len(chars))
        self.assertEqual("".join(n.lyric for n in rec), "".join(chars))
        self.assertEqual(stats["missing_official_lines"], ["人生可以重來"])
        self.assertEqual(stats["max_chars_per_note"], 1)

    def test_pinyin_deficit_promotes_melisma_and_splits_longest_note_1to1(self) -> None:
        official = "如果時間倒轉\n"
        # 6 official chars, but only 4 lyrical notes + 1 melisma note (deficit of 2:
        # 1 satisfied by melisma promotion + 1 satisfied by splitting longest note at midpoint!)
        notes = [
            AlignedVocalNote(0.0, 0.4, 60, "ru", is_melisma=False),
            AlignedVocalNote(0.4, 0.8, 62, "guo", is_melisma=False),
            AlignedVocalNote(0.8, 1.2, 64, "", is_melisma=True),       # melisma -> promoted!
            AlignedVocalNote(1.2, 2.2, 65, "jian", is_melisma=False),  # 1.0s longest -> split at 1.7s!
            AlignedVocalNote(2.2, 2.6, 67, "zhuan", is_melisma=False),
        ]
        asr_log = "\n".join([
            "[chunk_0]",
            "ASR Output: ru guo shi jian dao zhuan",
            "Matched Lyric Segment: 如 果 時 間 倒 轉",
            "FA Pinyin (.lab): ru guo shi jian dao zhuan",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "asr_match_log.txt"
            log_path.write_text(asr_log, encoding="utf-8")
            rec, stats = reconcile_official_traditional_lyrics(
                notes, official, asr_match_log_path=log_path
            )

        self.assertEqual(stats["missing_official_lines"], [])
        self.assertEqual(stats["max_chars_per_note"], 1)
        emitted = "".join(n.lyric for n in rec if not n.is_melisma and n.lyric)
        self.assertEqual(emitted, "如果時間倒轉")
        self.assertEqual(len(rec), 6)
        # Verify strictly monotonic, positive durations after midpoint split
        for prev_n, cur_n in zip(rec, rec[1:]):
            self.assertLess(prev_n.start, prev_n.end)
            self.assertLessEqual(prev_n.end, cur_n.start + 1e-6)


class TestBeatThisAndGrid16(unittest.TestCase):
    def test_load_beat_this_json_and_16th_mapper_zero_drift(self) -> None:
        # 8 bars with leading 0.24s silence and slight natural rubato (3.12s -> 3.04s)
        downbeats = [0.24]
        beats = []
        for b in range(8):
            bar_dur = 3.12 - 0.01 * b
            for beat_i in range(4):
                beats.append(round(downbeats[-1] + beat_i * (bar_dur / 4.0), 4))
            downbeats.append(round(downbeats[-1] + bar_dur, 4))

        payload = {"source": "CPJKU/beat_this", "beats": beats, "downbeats": downbeats}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "beat_this.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            bt = load_beat_this_json(p)

        self.assertEqual(len(bt["downbeats"]), 9)
        self.assertGreater(bt["estimated_bpm"], 70.0)
        self.assertLess(bt["estimated_bpm"], 85.0)

        mapper = BeatGridMapper(
            downbeats=bt["downbeats"],
            bar_8ths=8,
            fallback_sec_per_8th=0.38,
            max_sec=bt["downbeats"][-1],
            bar_subdivs=16,
        )
        self.assertTrue(mapper.use_grid)
        self.assertEqual(mapper.bar_subdivs, 16)
        self.assertAlmostEqual(mapper.leading_offset_sec, 0.24, places=3)

        # Every downbeat maps to exact b * 16.0 (0.000 drift)
        for b_idx, db_t in enumerate(bt["downbeats"]):
            self.assertAlmostEqual(mapper.time_to_slot_float(db_t), b_idx * 16.0, delta=1e-4)

        # Verify 16th-note subdivisions inside bar 0
        bar0_dur = bt["downbeats"][1] - bt["downbeats"][0]
        for sub in range(16):
            t_sub = bt["downbeats"][0] + (sub / 16.0) * bar0_dur
            self.assertEqual(mapper.time_to_slot(t_sub, 8 * 16), sub)

        rep = verify_timing_alignment(
            mapper,
            rendered_bars=8,
            chord_starts=[(db, "C") for db in bt["downbeats"][:8]],
            strict=True,
        )
        self.assertTrue(rep.passed)
        self.assertEqual(rep.max_downbeat_drift_beats, 0.0)

    def test_regularize_downbeats_fixes_half_bar_doubling(self) -> None:
        # Simulate 75 BPM 4/4 (expected bar = 3.20s) where beat_this doubled downbeats every 1.60s (113 half-bars)
        half_bars = [round(0.40 + 1.60 * i, 3) for i in range(113)]
        beats = [round(0.40 + 0.80 * i, 3) for i in range(225)]

        reg = regularize_downbeats(half_bars, expected_bar_sec=3.20)
        self.assertEqual(len(reg), 57)
        diffs = [reg[i + 1] - reg[i] for i in range(len(reg) - 1)]
        med = sorted(diffs)[len(diffs) // 2]
        self.assertAlmostEqual(med, 3.20, places=2)

        # Also verify load_beat_this_json regularizes automatically
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "beat_this_halfbar.json"
            p.write_text(
                json.dumps({"beats": beats, "downbeats": half_bars, "estimated_bpm": 75.0}),
                encoding="utf-8",
            )
            bt = load_beat_this_json(p)

        self.assertEqual(len(bt["downbeats"]), 57)
        mapper = BeatGridMapper(
            downbeats=bt["downbeats"],
            bar_8ths=8,
            fallback_sec_per_8th=0.40,
            max_sec=bt["downbeats"][-1],
            bar_subdivs=16,
        )
        rep = verify_timing_alignment(
            mapper,
            rendered_bars=len(bt["downbeats"]) - 1,
            chord_starts=[(db, "C") for db in bt["downbeats"][:-1]],
            strict=True,
        )
        self.assertTrue(rep.passed)
        self.assertEqual(rep.max_downbeat_drift_beats, 0.0)


class TestBuildJly16thAndCompatibility(unittest.TestCase):
    def test_emit_span_tokens_16th_beat_boundaries(self) -> None:
        # Cross-beat 16th syncopation: [3, 6) -> s1 (slot 3) ~ q1 (slots 4..5)
        toks = _emit_span_tokens_16th("1", 3, 6)
        self.assertEqual(toks, ["s1", "~", "q1"])
        self.assertEqual(_measure_bar_sixteenths(" ".join(toks)), 3)

        # Dotted quarter on beat 1: [0, 6) -> 1.
        toks_dq = _emit_span_tokens_16th("5", 0, 6)
        self.assertEqual(toks_dq, ["5."])
        self.assertEqual(_measure_bar_sixteenths(" ".join(toks_dq)), 6)

        # Full bar 16th pattern summing strictly to 16
        bar_slots: list[tuple[str | None, bool]] = [
            ("1", True), ("1", False), ("1", False), ("2", True),      # beat 1: q1. s2
            ("3", True), ("3", False), (None, False), ("4", True),     # beat 2: q3 s0 s4
            ("5", True), ("5", False), ("5", False), ("5", False),     # beat 3: 5
            ("5", False), ("5", False), ("6", True), ("6", False),     # beat 4: ~ q5 q6
        ]
        bar_toks = _emit_bar_tokens_16th(bar_slots)
        self.assertEqual(_measure_bar_sixteenths(" ".join(bar_toks)), 16)

    def test_legato_merge_16th_closes_micro_rest_but_keeps_phrase_pause(self) -> None:
        # 2 notes with a 1-slot gap and small audio gap (0.10s <= 0.35s) -> merged
        notes = [NoteEvent(0.0, 0.25, 60), NoteEvent(0.35, 0.60, 62)]
        grid_idx: list[int | None] = [0, 0, None, 1, 1]
        grid_on = [True, False, False, True, False]
        _apply_legato_merge_16th(grid_idx, grid_on, notes, [False, False])
        self.assertEqual(grid_idx[2], 0)
        self.assertFalse(grid_on[2])

        # 2 notes with a 1-slot gap but large phrase pause (0.60s > 0.35s) and non-melisma -> kept as rest
        notes_far = [NoteEvent(0.0, 0.25, 60), NoteEvent(0.85, 1.10, 62)]
        grid_idx_far: list[int | None] = [0, 0, None, 1, 1]
        grid_on_far = [True, False, False, True, False]
        _apply_legato_merge_16th(grid_idx_far, grid_on_far, notes_far, [False, False])
        self.assertIsNone(grid_idx_far[2])

    def test_build_jly_16th_slur_no_underscore_exact_bars_and_jianpu_ly_compiles(self) -> None:
        # 2-bar song at 120 BPM (0.5s/beat, 0.125s/16th, 2.0s/bar) in C major
        downbeats = [0.0, 2.0, 4.0]
        song = {
            "title": "方向B十六分測試",
            "key": "C:major",
            "time_signature": "4/4",
            "tempo": 120.0,
            "downbeats": downbeats,
            "chords": [
                ChordEvent(0.0, 2.0, "C"),
                ChordEvent(2.0, 4.0, "G"),
            ],
            "notes": [],
        }
        # Include 16th notes, micro-rest (0.125s gap -> legato merged), melisma slur `( ... )`, and cross-bar tie
        vocal_notes = [
            AlignedVocalNote(0.000, 0.375, 60, "如", is_melisma=False),   # slots 0..2 (dotted 8th)
            AlignedVocalNote(0.375, 0.500, 62, "果", is_melisma=False),   # slot 3 (16th)
            AlignedVocalNote(0.500, 0.750, 64, "時", is_melisma=False),   # slots 4..5
            # 1-slot (0.125s) micro-rest at slot 6 -> should be closed by legato merge!
            AlignedVocalNote(0.875, 1.000, 65, "間", is_melisma=False),   # slot 7
            AlignedVocalNote(1.000, 1.375, 67, "倒", is_melisma=False),   # slots 8..10
            AlignedVocalNote(1.375, 1.625, 69, "", is_melisma=True),      # slots 11..12 -> melisma slur!
            AlignedVocalNote(1.625, 2.500, 67, "轉", is_melisma=False),   # slots 13..19 -> crosses barline!
        ]
        official = "如果時間倒轉\n"

        jly_text = build_jly_text(
            song,
            [],
            title="方向B十六分測試",
            capo="0",
            difficulty="easy",
            official_lyrics_text=official,
            grid_subdivision=16,
            vocal_notes_aligned=vocal_notes,
            beat_this_downbeats=downbeats,
        )

        self.assertEqual(song["_grid_subdivision"], 16)
        self.assertEqual(song["_downbeat_source"], "beat_this")
        self.assertEqual(song["_max_chars_per_note"], 1)

        # Verify every bar sums strictly to 16 sixteenths
        bars = _extract_jly_bars(jly_text)
        self.assertGreaterEqual(len(bars), 2)
        for b_idx, bar in enumerate(bars):
            self.assertEqual(
                _measure_bar_sixteenths(bar),
                16,
                f"Bar {b_idx + 1} did not sum to 16 sixteenths: {bar!r}",
            )

        # Verify slur `( ... )` syntax is emitted for the melisma note
        melody_body = " | ".join(bars)
        self.assertIn("(", melody_body)
        self.assertIn(")", melody_body)
        # Verify micro-rest `s0` was closed by legato merge in bar 1
        self.assertNotIn("s0", bars[0])

        # Verify H: section NEVER contains `_` and contains exact official chars
        h_sec = _extract_h_section(jly_text)
        self.assertTrue(h_sec.strip())
        self.assertNotIn("_", h_sec)
        self.assertEqual(re.sub(r"\s+", "", h_sec), "如果時間倒轉")

        # Verify jianpu-ly translates the generated .jly cleanly with zero errors
        proc = subprocess.run(
            [sys.executable, "-m", "jianpu_ly"],
            input=jly_text.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"jianpu-ly failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')}",
        )
        ly_out = proc.stdout.decode("utf-8", errors="replace")
        self.assertIn("\\version", ly_out)

    def test_backward_compatibility_default_grid_subdivision_8(self) -> None:
        song = {
            "title": "相容性測試",
            "key": "G:major",
            "time_signature": "4/4",
            "tempo": 120.0,
            "chords": [
                ChordEvent(0.0, 2.0, "G"),
                ChordEvent(2.0, 4.0, "D"),
            ],
            "notes": [
                NoteEvent(0.0, 0.5, 67),
                NoteEvent(0.5, 1.0, 69),
                NoteEvent(1.0, 2.0, 71),
                NoteEvent(2.0, 4.0, 67),
            ],
        }
        lyrics = [
            LyricChar("微", 0.02, 0.45),
            LyricChar("風", 0.52, 0.95),
            LyricChar("輕", 1.02, 1.95),
            LyricChar("吹", 2.02, 3.80),
        ]

        jly_default = build_jly_text(dict(song), lyrics, title="相容性測試")
        jly_explicit_8 = build_jly_text(dict(song), lyrics, title="相容性測試", grid_subdivision=8)

        self.assertEqual(jly_default, jly_explicit_8)
        # Legacy 8th-note mode never emits 16th-note `s` prefixes
        bars = _extract_jly_bars(jly_default)
        for bar in bars:
            self.assertNotRegex(bar, r"\bs[0-7#b]")
            self.assertEqual(_measure_bar_sixteenths(bar), 16)


if __name__ == "__main__":
    unittest.main()
