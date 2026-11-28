"""Unit tests for BeatGridMapper & Timing/Barline Verification."""

from __future__ import annotations

import unittest
from pathlib import Path

from jianpu.build_jianpu import build_jly_text, load_song_events
from jianpu.timing_verifier import BeatGridMapper, verify_timing_alignment


class TestTimingVerifier(unittest.TestCase):
    def test_filters_leading_silence_and_eliminates_bpm_drift(self) -> None:
        # Simulate leading 0.31s silence + 60 bars with gradual tempo slowdown (3.00s -> 3.30s)
        dbs = [0.0, 0.31]
        for i in range(60):
            bar_dur = 3.00 + (0.30 * i / 60.0)
            dbs.append(dbs[-1] + bar_dur)

        mapper = BeatGridMapper(downbeats=dbs, bar_8ths=8, fallback_sec_per_8th=0.375, max_sec=dbs[-1])
        self.assertTrue(mapper.use_grid)
        self.assertAlmostEqual(mapper.leading_offset_sec, 0.31, places=3)

        # Every single real downbeat (Bar 1..Bar 60) must map to exact slot b*8 (0.000 beat drift!)
        for b_idx, db_t in enumerate(dbs[1:]):
            self.assertAlmostEqual(mapper.time_to_8th_float(db_t), b_idx * 8.0, delta=1e-4)

        chords = [(dbs[1 + i], "C") for i in range(16)]
        rep = verify_timing_alignment(mapper, rendered_bars=60, chord_starts=chords, strict=True)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.chord_on_downbeat_ratio, 1.0)
        self.assertEqual(rep.max_downbeat_drift_beats, 0.0)

    def test_real_ruguo_song_aligns_chords_cleanly_to_downbeats(self) -> None:
        root = Path(__file__).resolve().parent.parent
        ev_path = root / "outputs" / "run_batch5" / "results" / "if-normals-story" / "events.json"
        if not ev_path.is_file():
            self.skipTest("if-normals-story events.json not present")
        song = load_song_events(ev_path)
        build_jly_text(song, [], title="如果", capo="0", difficulty="easy")
        rep = song["_timing_report"]
        self.assertTrue(rep.passed)
        self.assertTrue(rep.used_beat_grid)
        self.assertAlmostEqual(rep.leading_offset_sec, 0.31, delta=0.05)
        self.assertGreaterEqual(rep.chord_on_beat_ratio, 0.90)
        self.assertEqual(rep.max_downbeat_drift_beats, 0.0)


if __name__ == "__main__":
    unittest.main()
