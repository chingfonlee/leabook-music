"""Unit tests for OpenUtau (.ustx) export and shared QuantizedScore parity."""

from __future__ import annotations

import re
import unittest

from jianpu.build_jianpu import ChordEvent, NoteEvent, build_quantized_score
from jianpu.export_ustx import (
    USTX_RESOLUTION,
    build_alignment_plan,
    convert_lyrics_1to1,
    render_ustx_yaml,
)
from jianpu.vocal2midi_adapter import AlignedVocalNote


def _simulate_ustx_time_sec(tempos: list[tuple[int, float]], target_tick: int) -> float:
    """Integrate wall-clock time (seconds) from tick 0 to target_tick using OpenUtau tempos."""
    elapsed = 0.0
    for i, (pos, bpm) in enumerate(tempos):
        if pos >= target_tick:
            break
        next_pos = tempos[i + 1][0] if i + 1 < len(tempos) else target_tick
        seg_end = min(next_pos, target_tick)
        if seg_end > pos:
            beats = (seg_end - pos) / float(USTX_RESOLUTION)
            elapsed += beats * (60.0 / bpm)
    return elapsed


class TestExportUstx(unittest.TestCase):
    def test_convert_lyrics_1to1_pinyin_and_simplified(self) -> None:
        chars = ["重", "來", "女", "兒", "親", "愛", "魚", "內"]
        py = convert_lyrics_1to1(chars, "pinyin")
        self.assertEqual(len(py), len(chars))
        self.assertEqual(py[0], "chong")  # contextual heteronym for 重來
        self.assertEqual(py[1], "lai")
        self.assertEqual(py[2], "nv")  # ü -> v for OpenUtau DiffSinger Mandarin
        self.assertEqual(py[3], "er")

        simp = convert_lyrics_1to1(chars, "simplified")
        self.assertEqual(simp, ["重", "来", "女", "儿", "亲", "爱", "鱼", "内"])

    def test_cross_bar_tie_merge_melisma_and_zero_drift_alignment(self) -> None:
        # 4/4 song in B major (orig MIDI pitch must NOT be transposed to C!)
        # Downbeats have slight tempo fluctuation + 0.24s leading silence offset
        downbeats = [0.24, 3.40, 6.46, 9.54, 12.62]
        vocal_notes = [
            # Bar 1 beat 4 -> crosses into Bar 2 beat 1 (cross-bar tie!)
            AlignedVocalNote(start=2.61, end=4.16, midi=71, lyric="如", is_melisma=False),
            # Melisma immediately following on Bar 2 beat 2
            AlignedVocalNote(start=4.16, end=4.93, midi=73, lyric="", is_melisma=True),
            # Next lyrical note on Bar 2 beat 3
            AlignedVocalNote(start=4.93, end=5.70, midi=75, lyric="果", is_melisma=False),
        ]
        song = {
            "title": "測試曲",
            "key": "B:major",
            "time_signature": "4/4",
            "tempo": 78.95,
            "downbeats": downbeats,
            "notes": [NoteEvent(n.start, n.end, n.midi) for n in vocal_notes],
            "chords": [ChordEvent(0.24, 12.62, "B")],
        }

        qscore = build_quantized_score(
            song,
            title="測試曲",
            grid_subdivision=16,
            vocal_notes_aligned=vocal_notes,
            beat_this_downbeats=downbeats,
        )
        # Cross-bar note must be merged into 1 contiguous QuantizedNote (total 3 notes)
        self.assertEqual(len(qscore.quantized_notes), 3)
        n0, n1, n2 = qscore.quantized_notes
        self.assertEqual(n0.midi, 71)  # Original B4 pitch preserved
        self.assertLess(n0.start_slot, 16)
        self.assertGreater(n0.end_slot, 16)  # Spans across bar 1 -> bar 2 boundary
        self.assertFalse(n0.is_melisma)
        self.assertTrue(n1.is_melisma)
        self.assertFalse(n2.is_melisma)

        plan = build_alignment_plan(qscore)
        self.assertEqual(plan.lead_in_bars, 1)
        self.assertEqual(plan.lead_in_ticks, 1920)
        self.assertAlmostEqual(plan.pad_sec, 3.16 - 0.24, places=3)

        # Verify every barline aligns to padded WAV (pad_sec + downbeats[b]) within 1 ms!
        for b in range(len(downbeats)):
            bar_tick = (b + plan.lead_in_bars) * plan.bar_ticks
            sim_sec = _simulate_ustx_time_sec(plan.tempos, bar_tick)
            expected_sec = plan.pad_sec + downbeats[b]
            self.assertAlmostEqual(sim_sec, expected_sec, delta=0.002)

        ustx = render_ustx_yaml(
            qscore,
            plan,
            lyric_format="pinyin",
            orig_wav_rel="test_orig_ref.wav",
            orig_wav_dur_ms=15540.0,
            vocals_wav_rel="test_vocals_ref.wav",
            vocals_wav_dur_ms=15540.0,
        )

        # No negative position anywhere in the .ustx
        positions = [int(m) for m in re.findall(r"position:\s*(-?\d+)", ustx)]
        self.assertTrue(all(p >= 0 for p in positions))

        # Check lyrics: "ru", "-", "guo" and original MIDI pitches 71, 73, 75
        lyrics = re.findall(r'lyric:\s*"([^"]+)"', ustx)
        self.assertEqual(lyrics, ["ru", "-", "guo"])
        tones = [int(m) for m in re.findall(r"tone:\s*(\d+)", ustx)]
        self.assertEqual(tones, [71, 73, 75])

        # Check wave_parts relative paths and Track 3 muted
        self.assertIn('relative_path: "test_orig_ref.wav"', ustx)
        self.assertIn('relative_path: "test_vocals_ref.wav"', ustx)
        self.assertIn("mute: true", ustx)


if __name__ == "__main__":
    unittest.main()
