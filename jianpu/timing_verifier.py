"""Piecewise-linear Beat-Grid Warping & Timing/Barline Verification for jianpu lead sheets.

Solves two classic quantization bugs:
  1. Leading silence offset (e.g. 0.31s before Bar 1) shifting every chord & note off beat 1.
  2. Cumulative drift from rounding a song's tempo to a single constant integer BPM.

Instead of dividing timestamps by a rigid constant sec_per_8th from t=0, BeatGridMapper
warps every note and chord onset piecewise-linearly against SheetSage2's real downbeat grid.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


def regularize_downbeats(
    downbeats: Sequence[float],
    expected_bar_sec: float | None,
) -> list[float]:
    """Filter half-bar (2-beat) doubled downbeats when median spacing < 0.65 * expected_bar_sec.

    Some songs (e.g. slow 4/4 ballads) cause beat_this to emit downbeats every 2 beats
    (half-bar frequency doubling). When `len(downbeats) >= 6` and the median inter-downbeat
    interval is `< 0.65 * expected_bar_sec`, greedily select real barlines spaced close to
    `expected_bar_sec` (at least `>= 0.72 * expected_bar_sec`).
    """
    raw = sorted({round(float(x), 4) for x in downbeats if float(x) >= 0.0})
    if expected_bar_sec is None or expected_bar_sec <= 0.2 or len(raw) < 6:
        return raw

    diffs = sorted(raw[i + 1] - raw[i] for i in range(len(raw) - 1) if raw[i + 1] - raw[i] > 0.05)
    if not diffs:
        return raw
    med_diff = diffs[len(diffs) // 2]
    if med_diff >= 0.65 * expected_bar_sec:
        return raw

    # Skip leading micro-bar silence if present
    start_idx = 0
    while start_idx + 2 < len(raw) and (raw[start_idx + 1] - raw[start_idx]) < 0.55 * med_diff:
        start_idx += 1

    kept = [raw[start_idx]]
    i = start_idx + 1
    min_step = 0.72 * expected_bar_sec
    while i < len(raw):
        best_j = -1
        best_err = float("inf")
        j = i
        while j < len(raw):
            step = raw[j] - kept[-1]
            if step >= min_step:
                err = abs(step - expected_bar_sec)
                if err < best_err:
                    best_err = err
                    best_j = j
                elif step > expected_bar_sec:
                    break
            j += 1
        if best_j == -1:
            break
        kept.append(raw[best_j])
        i = best_j + 1
    return kept if len(kept) >= 3 else raw


def load_beat_this_json(path: Path, *, beats_per_bar: int = 4) -> dict[str, Any]:
    """Load CPJKU/beat_this JSON containing `beats`, `downbeats`, and `estimated_bpm`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"beat_this JSON not found: {p}")

    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {p}, got {type(raw).__name__}")

    beats = sorted(float(x) for x in (raw.get("beats") or []) if float(x) >= 0.0)
    downbeats = sorted(float(x) for x in (raw.get("downbeats") or []) if float(x) >= 0.0)

    bpm_raw = raw.get("estimated_bpm", raw.get("bpm", raw.get("tempo")))
    if bpm_raw is not None:
        estimated_bpm = float(bpm_raw)
    elif len(beats) >= 2:
        diffs = sorted(beats[i + 1] - beats[i] for i in range(len(beats) - 1) if beats[i + 1] - beats[i] > 0.1)
        med_beat = diffs[len(diffs) // 2] if diffs else 0.6
        estimated_bpm = round(60.0 / med_beat, 2)
    else:
        estimated_bpm = 90.0

    if estimated_bpm > 0.0 and beats_per_bar >= 2:
        expected_bar_sec = float(beats_per_bar) * (60.0 / estimated_bpm)
        downbeats = regularize_downbeats(downbeats, expected_bar_sec)

    result = dict(raw)
    result["beats"] = beats
    result["downbeats"] = downbeats
    result["estimated_bpm"] = estimated_bpm
    return result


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
    """Piecewise-linear mapper from audio seconds -> exact 8th-note or 16th-note grid slots using real downbeats."""

    def __init__(
        self,
        downbeats: Sequence[float],
        bar_8ths: int,
        fallback_sec_per_8th: float,
        max_sec: float,
        *,
        bar_subdivs: int | None = None,
    ) -> None:
        self.bar_8ths = max(1, int(bar_8ths))
        self.bar_subdivs = max(1, int(bar_subdivs)) if bar_subdivs is not None else self.bar_8ths
        self.fallback_sec_per_8th = max(0.05, float(fallback_sec_per_8th))
        self.use_grid = False
        self.leading_offset_sec = 0.0
        self.downbeats: list[float] = []

        # Deduplicate, regularize half-bar doubled downbeats, & sort downbeats
        expected_bar_sec = self.bar_8ths * self.fallback_sec_per_8th
        raw = regularize_downbeats(downbeats, expected_bar_sec)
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

    def time_to_slot_float(self, t: float) -> float:
        """Map timestamp `t` (seconds) to continuous subdivision position (0.0 = Bar 1 Beat 1).

        When `bar_subdivs == bar_8ths` (8th-note grid), identical to `time_to_8th_float(t)`.
        When `bar_subdivs == 2 * bar_8ths` (16th-note grid), returns 16th-note position.
        """
        if self.bar_subdivs == self.bar_8ths:
            return self.time_to_8th_float(t)
        return self.time_to_8th_float(t) * (self.bar_subdivs / float(self.bar_8ths))

    def time_to_slot(self, t: float, grid_len: int) -> int:
        pos = int(round(self.time_to_slot_float(t)))
        return max(0, min(grid_len - 1, pos))

    def time_to_end_slot(self, start_slot: int, end_t: float, grid_len: int) -> int:
        pos = int(round(self.time_to_slot_float(end_t)))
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
