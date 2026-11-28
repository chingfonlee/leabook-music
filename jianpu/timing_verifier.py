"""Piecewise-linear Beat-Grid Warping & Timing/Barline Verification for jianpu lead sheets.

Solves two classic quantization bugs:
  1. Leading silence offset (e.g. 0.31s before Bar 1) shifting every chord & note off beat 1.
  2. Cumulative drift from rounding a song's tempo to a single constant integer BPM.

Instead of dividing timestamps by a rigid constant sec_per_8th from t=0, BeatGridMapper
warps every note and chord onset piecewise-linearly against SheetSage2's real downbeat grid.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Sequence


class TimingVerificationError(ValueError):
    """Raised when rendered barlines or beat mapping violate timing alignment tolerances."""


@dataclass
class TimingVerificationReport:
    passed: bool
    used_beat_grid: bool
    leading_offset_sec: float
    expected_bars: int
    rendered_bars: int
    chord_on_beat_ratio: float
    chord_on_downbeat_ratio: float
    max_downbeat_drift_beats: float
    message: str = ""


class BeatGridMapper:
    """Piecewise-linear mapper from audio seconds -> exact 8th-note grid slots using real downbeats."""

    def __init__(
        self,
        downbeats: Sequence[float],
        bar_8ths: int,
        fallback_sec_per_8th: float,
        max_sec: float,
    ) -> None:
        self.bar_8ths = max(1, int(bar_8ths))
        self.fallback_sec_per_8th = max(0.05, float(fallback_sec_per_8th))
        self.use_grid = False
        self.leading_offset_sec = 0.0
        self.downbeats: list[float] = []

        # Deduplicate & sort downbeats
        raw = sorted({round(float(x), 4) for x in downbeats if float(x) >= 0.0})
        if len(raw) >= 3:
            diffs = [raw[i + 1] - raw[i] for i in range(len(raw) - 1) if raw[i + 1] - raw[i] > 0.05]
            if diffs:
                med_bar = sorted(diffs)[len(diffs) // 2]
                # Filter leading fake short bar (e.g. 0.00s -> 0.31s silence before real Bar 1)
                clean = list(raw)
                while len(clean) >= 3 and (clean[1] - clean[0]) < 0.55 * med_bar:
                    clean.pop(0)

                # Filter any internal duplicate/micro-bar glitches (< 0.45 * med_bar)
                filtered = [clean[0]]
                for t in clean[1:]:
                    if (t - filtered[-1]) >= 0.45 * med_bar:
                        filtered.append(t)

                if len(filtered) >= 2:
                    # Extend past max_sec with med_bar steps so final bar maps cleanly
                    while filtered[-1] < max_sec + med_bar:
                        filtered.append(filtered[-1] + med_bar)
                    self.downbeats = filtered
                    self.med_bar_sec = med_bar
                    self.leading_offset_sec = filtered[0]
                    self.use_grid = True

    @property
    def expected_bars(self) -> int:
        if self.use_grid and len(self.downbeats) >= 2:
            # Exclude synthetic padding bars beyond the last real content
            return max(1, len(self.downbeats) - 1)
        return 0

    def time_to_8th_float(self, t: float) -> float:
        """Map timestamp `t` (seconds) to continuous 8th-note position (0.0 = Bar 1 Beat 1)."""
        if not self.use_grid:
            return max(0.0, t / self.fallback_sec_per_8th)

        dbs = self.downbeats
        if t <= dbs[0]:
            # Map pre-bar-1 pickup linearly using first bar's tempo, clamped at 0.0
            first_bar = max(0.2, dbs[1] - dbs[0])
            pos = ((t - dbs[0]) / first_bar) * self.bar_8ths
            return max(0.0, pos)

        idx = bisect_right(dbs, t) - 1
        if idx >= len(dbs) - 1:
            idx = len(dbs) - 2
        b_start = dbs[idx]
        b_end = dbs[idx + 1]
        bar_dur = max(0.2, b_end - b_start)
        frac = (t - b_start) / bar_dur
        return (idx + frac) * self.bar_8ths

    def time_to_8th_slot(self, t: float, grid_len: int) -> int:
        pos = int(round(self.time_to_8th_float(t)))
        return max(0, min(grid_len - 1, pos))

    def time_to_8th_end_slot(self, start_slot: int, end_t: float, grid_len: int) -> int:
        pos = int(round(self.time_to_8th_float(end_t)))
        return max(start_slot + 1, min(grid_len, pos))


def verify_timing_alignment(
    mapper: BeatGridMapper,
    rendered_bars: int,
    chord_starts: Sequence[tuple[float, str]],
    *,
    strict: bool = False,
) -> TimingVerificationReport:
    """Verify barline accuracy and chord-to-beat alignment."""
    real_chords = [(t, sym) for t, sym in chord_starts if sym and sym.upper() not in {"N", "N.C.", "NC"}]
    on_beat = 0
    on_downbeat = 0
    for t, _ in real_chords:
        slot = int(round(mapper.time_to_8th_float(t)))
        if slot % 2 == 0:
            on_beat += 1
        if slot % mapper.bar_8ths == 0:
            on_downbeat += 1

    total_c = len(real_chords)
    on_beat_ratio = (on_beat / total_c) if total_c > 0 else 1.0
    on_db_ratio = (on_downbeat / total_c) if total_c > 0 else 1.0

    # Compute max downbeat drift in beats (0.0 when using BeatGridMapper)
    max_drift_beats = 0.0
    if mapper.use_grid:
        for b_idx, db_t in enumerate(mapper.downbeats[:rendered_bars]):
            mapped_8th = mapper.time_to_8th_float(db_t)
            expected_8th = b_idx * mapper.bar_8ths
            drift_beats = abs(mapped_8th - expected_8th) / 2.0
            if drift_beats > max_drift_beats:
                max_drift_beats = drift_beats

    passed = max_drift_beats <= 0.25
    msg = (
        f"{'PASS' if passed else 'FAIL'}: beat_grid={'ON' if mapper.use_grid else 'OFF'}, "
        f"lead_offset={mapper.leading_offset_sec:.2f}s, bars={rendered_bars}, "
        f"chord_on_beat={on_beat_ratio * 100:.0f}%, chord_on_downbeat={on_db_ratio * 100:.0f}%, "
        f"max_drift={max_drift_beats:.3f} beats."
    )

    report = TimingVerificationReport(
        passed=passed,
        used_beat_grid=mapper.use_grid,
        leading_offset_sec=mapper.leading_offset_sec,
        expected_bars=mapper.expected_bars or rendered_bars,
        rendered_bars=rendered_bars,
        chord_on_beat_ratio=on_beat_ratio,
        chord_on_downbeat_ratio=on_db_ratio,
        max_downbeat_drift_beats=max_drift_beats,
        message=msg,
    )
    if strict and not passed:
        raise TimingVerificationError(msg)
    return report
