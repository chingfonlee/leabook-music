"""Official-lyrics note-first alignment & strict verification for jianpu lead sheets.

Core Rule:
    ASR (WhisperX lyrics_chars.json) is used ONLY as a soft timing/anchor signal.
    Whenever the user supplies official lyrics (.txt or .pdf), 100% of the
    emitted lyric characters in the .jly / PDF MUST come from the supplied
    official lyrics — never from ASR homophone guesses, and never leaving blank
    '—' gaps when ASR VAD misses a sung chorus.
"""

from __future__ import annotations

import argparse
import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

_SECTION_HEADER_RE = re.compile(
    r"^\s*(\[.*\]|【.*】|（.*原創歌曲.*）|\(.*原創歌曲.*\)|"
    r"(Intro|Verse|Pre-Chorus|Chorus|Bridge|Outro|Final\s+Chorus)(\s*\d+)?|"
    r"(作詞|作曲|詞|曲|編曲|演唱|原唱)\s*[：:].*|"
    r"\d+\s+.*\d{6,8})\s*$",
    re.IGNORECASE,
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_PARENS_RE = re.compile(r"[（(][^）)]*[）)]")


class LyricsVerificationError(ValueError):
    """Raised when generated .jly lyrics violate the official-lyrics rules."""


@dataclass
class TimedChar:
    char: str
    start: float
    end: float


@dataclass
class LyricsVerificationReport:
    passed: bool
    total_emitted_chars: int
    official_matched_chars: int
    match_ratio: float
    max_consecutive_dashes: int = 0
    official_char_coverage: float = 1.0
    missing_lines: list[str] = field(default_factory=list)
    unauthorized_chars: list[str] = field(default_factory=list)
    forbidden_tokens: list[str] = field(default_factory=list)
    message: str = ""


def read_official_lyrics_raw(path: Path) -> str:
    """Read official lyrics from .txt (UTF-8) or .pdf (via pypdf if installed)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Official lyrics file not found: {path}")

    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Reading .pdf lyrics directly requires `pypdf` (`uv pip install pypdf`), "
                "or pass a plain-text .txt lyrics file."
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    return path.read_text(encoding="utf-8-sig")


def extract_official_lyric_lines(raw_text: str) -> list[str]:
    """Strip title/author/section metadata and return clean sung lyric lines."""
    lines: list[str] = []
    raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

    for idx, ln in enumerate(raw_lines):
        if _SECTION_HEADER_RE.match(ln):
            continue
        # Drop pure title line at index 0 if enclosed in 《...》 or immediately followed by a section/author header
        if idx == 0:
            if ln.startswith("《") and ln.endswith("》"):
                continue
            if len(raw_lines) > 1 and _SECTION_HEADER_RE.match(raw_lines[1]):
                continue
        # Split lines separated by bullet markers (e.g. '' or '•') into distinct phrases
        sub_parts = re.split(r"[\uf097•·●]+", ln)
        for part in sub_parts:
            # Remove parenthetical alternate words like '他(她)' -> '他'
            cleaned = _PARENS_RE.sub("", part)
            cjk_only = "".join(_CJK_CHAR_RE.findall(cleaned))
            if len(cjk_only) >= 2:
                lines.append(cjk_only)
    return lines


def extract_official_char_set(raw_text: str) -> set[str]:
    """Return the exact set of CJK characters present in the official lyrics."""
    return {ch for ln in extract_official_lyric_lines(raw_text) for ch in ln}


def _score_asr_vs_text(asr_str: str, cand: str) -> float:
    if not asr_str or not cand:
        return 0.0
    return difflib.SequenceMatcher(None, asr_str, cand).ratio()


def align_official_lyrics_to_note_spans(
    note_spans: Sequence[tuple[float, float]],
    asr_chars: Sequence[TimedChar],
    official_raw_text: str,
    phrase_gap_sec: float = 0.55,
) -> list[str]:
    """Assign 100% official lyric characters directly onto rendered vocal note onsets.

    Why note-first instead of ASR-first:
      1. WhisperX VAD can silently drop loud chorus lines (leaving 15+ blank '—' dashes).
      2. Tolerance-based timestamp snapping (0.30s) silently drops characters on syncopated notes.
      3. By grouping the actual rendered vocal notes into musical phrases and walking
         monotonically through the official lyric lines (using ASR only as a soft anchor to
         confirm or re-sync section boundaries like repeated choruses), every sung note gets
         its exact official character without missing chorus lines or ASR typos.
    """
    n_notes = len(note_spans)
    if n_notes == 0:
        return []

    official_lines = extract_official_lyric_lines(official_raw_text)
    if not official_lines:
        return [""] * n_notes

    # Group rendered vocal notes into musical phrases by rest gap
    phrase_groups: list[list[int]] = [[0]]
    for idx in range(1, n_notes):
        prev_end = note_spans[idx - 1][1]
        cur_start = note_spans[idx][0]
        if (cur_start - prev_end) > phrase_gap_sec:
            phrase_groups.append([idx])
        else:
            phrase_groups[-1].append(idx)

    assigned: list[str] = [""] * n_notes
    line_cursor = 0
    num_lines = len(official_lines)

    for p_indices in phrase_groups:
        p_len = len(p_indices)
        p_start = note_spans[p_indices[0]][0]
        p_end = note_spans[p_indices[-1]][1]

        # Collect any ASR chars falling within this musical phrase [p_start - 0.35, p_end + 0.35]
        asr_in_phrase = "".join(
            _CJK_CHAR_RE.findall(
                "".join(
                    c.char
                    for c in asr_chars
                    if (p_start - 0.35) <= c.start <= (p_end + 0.35)
                )
            )
        )

        # If we have a strong ASR match (e.g. a repeated chorus after finishing the written lyrics,
        # or a clear re-sync anchor), allow line_cursor to snap to that official line.
        if len(asr_in_phrase) >= 3:
            best_anchor_idx = None
            best_anchor_score = 0.0
            for cand_i in range(num_lines):
                # Test single line and 2-line combo starting at cand_i
                cand1 = official_lines[cand_i]
                sc = _score_asr_vs_text(asr_in_phrase[: len(cand1) + 2], cand1)
                if cand_i == line_cursor:
                    sc += 0.15
                elif cand_i == line_cursor + 1:
                    sc += 0.05
                if sc > best_anchor_score:
                    best_anchor_score = sc
                    best_anchor_idx = cand_i

            # Re-sync cursor ONLY to:
            # - loop back to a repeated chorus after finishing written lyrics (line_cursor >= num_lines), OR
            # - match an already-visited repeated chorus (cand_i <= line_cursor) without EVER skipping an unvisited line!
            if best_anchor_idx is not None and (
                line_cursor >= num_lines
                or (best_anchor_idx <= line_cursor and best_anchor_score >= 0.65)
            ):
                line_cursor = best_anchor_idx

        # Consume 1 or more consecutive official lines whose combined length best fits p_len
        if line_cursor >= num_lines:
            # Past end of written lyrics with no ASR anchor -> leave as instrumental/melisma
            continue

        chosen_chars: list[str] = []
        consumed_lines = 0
        while line_cursor + consumed_lines < num_lines:
            next_line = official_lines[line_cursor + consumed_lines]
            cur_len = len(chosen_chars)
            new_len = cur_len + len(next_line)
            if consumed_lines == 0:
                chosen_chars.extend(next_line)
                consumed_lines += 1
            else:
                # Add another consecutive line only if it brings total closer to p_len
                if abs(new_len - p_len) < abs(cur_len - p_len):
                    chosen_chars.extend(next_line)
                    consumed_lines += 1
                else:
                    break

        line_cursor += consumed_lines

        # Distribute chosen_chars across the p_len notes WITHOUT EVER DROPPING A CHARACTER.
        c_len = len(chosen_chars)
        if c_len == 0:
            continue
        if c_len <= p_len:
            for i, ch in enumerate(chosen_chars):
                assigned[p_indices[i]] = ch
        else:
            # More official chars than quantized 8th-note slots in this phrase:
            # group adjacent characters cleanly onto notes so ZERO characters are dropped.
            base = c_len // p_len
            extra = c_len % p_len
            pos = 0
            for i in range(p_len):
                # Put extra chars on the later notes of the phrase (natural pickup/cadence grouping)
                take = base + (1 if i >= p_len - extra else 0)
                assigned[p_indices[i]] = "".join(chosen_chars[pos : pos + take])
                pos += take

    # Guarantee 100% of official lines are placed: if any official lines remain unconsumed
    # (e.g., audio ended early or had fewer detected vocal phrases), append them cleanly
    # to the final vocal phrase's trailing notes so ZERO official lyrics are lost.
    if line_cursor < num_lines and phrase_groups:
        rem_chars = "".join(official_lines[line_cursor:])
        last_idx = phrase_groups[-1][-1]
        assigned[last_idx] = (assigned[last_idx] + rem_chars) if assigned[last_idx] else rem_chars

    return assigned


def project_official_lyrics_onto_asr_timestamps(
    asr_chars: Sequence[TimedChar],
    official_raw_text: str,
    gap_sec: float = 0.35,
) -> list[TimedChar]:
    """Legacy/utility helper: project official lyric lines onto ASR timestamps."""
    official_lines = extract_official_lyric_lines(official_raw_text)
    if not official_lines or not asr_chars:
        return list(asr_chars)

    avg_line_len = max(8, min(18, round(sum(len(ln) for ln in official_lines) / len(official_lines))))
    phrases: list[list[TimedChar]] = [[asr_chars[0]]]
    for prev, cur in zip(asr_chars, asr_chars[1:]):
        if (cur.start - prev.end) > gap_sec or len(phrases[-1]) >= avg_line_len:
            phrases.append([cur])
        else:
            phrases[-1].append(cur)

    projected: list[TimedChar] = []
    last_line_idx = -1
    for phrase in phrases:
        asr_str = "".join(_CJK_CHAR_RE.findall("".join(c.char for c in phrase)))
        if not asr_str:
            continue
        best_idx = 0
        best_score = -1.0
        for idx, cand in enumerate(official_lines):
            score = _score_asr_vs_text(asr_str, cand)
            if idx == last_line_idx + 1:
                score += 0.08
            elif last_line_idx >= 0 and idx == last_line_idx:
                score -= 0.12
            if score > best_score:
                best_score = score
                best_idx = idx
        best_line = official_lines[best_idx]
        last_line_idx = best_idx
        p_start = phrase[0].start
        p_end = max(phrase[-1].end, p_start + 0.05)
        span = p_end - p_start
        n = len(best_line)
        for idx, ch in enumerate(best_line):
            projected.append(
                TimedChar(
                    char=ch,
                    start=round(p_start + (span * idx) / n, 3),
                    end=round(p_start + (span * (idx + 1)) / n, 3),
                )
            )
    return projected


def extract_jly_lyric_tokens(jly_text: str) -> list[str]:
    """Extract all lyric tokens from the H: section of a .jly file."""
    lines = jly_text.splitlines()
    in_h = False
    tokens: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        if stripped == "H:":
            in_h = True
            continue
        if in_h:
            if not stripped:
                continue
            tokens.extend(stripped.split())
    return tokens


def verify_jly_lyrics_against_official(
    jly_text: str,
    official_raw_text: str,
    *,
    strict: bool = False,
    max_allowed_dash_run: int = 12,
) -> LyricsVerificationReport:
    """Verify .jly H: lyrics against official lyrics (100% purity + no dropped chorus gaps)."""
    official_lines = extract_official_lyric_lines(official_raw_text)
    official_chars = {ch for ln in official_lines for ch in ln}
    official_total_chars = sum(len(ln) for ln in official_lines)
    tokens = extract_jly_lyric_tokens(jly_text)

    emitted_chars: list[str] = []
    unauthorized: list[str] = []
    forbidden: list[str] = []

    # Ignore trailing instrumental-outro dashes when measuring internal dropped-chorus dash runs
    core_tokens = list(tokens)
    while core_tokens and core_tokens[-1] in {"—", "-", "_"}:
        core_tokens.pop()

    cur_dashes = 0
    max_dashes = 0

    for tok in core_tokens:
        if tok in {"—", "-", "_"}:
            cur_dashes += 1
            if cur_dashes > max_dashes:
                max_dashes = cur_dashes
            continue
        cur_dashes = 0
        if re.search(r"[0-9\[\]()]", tok):
            forbidden.append(tok)
            continue
        for ch in tok:
            emitted_chars.append(ch)
            if ch not in official_chars:
                unauthorized.append(ch)

    total = len(emitted_chars)
    matched = total - len(unauthorized)
    ratio = (matched / total) if total > 0 else 1.0
    coverage = min(1.0, total / max(1, official_total_chars))

    # Strict line-completeness check: EVERY official lyric line must appear intact (no dropped chars)
    emitted_stream = "".join(emitted_chars)
    missing_lines = [ln for ln in official_lines if ln not in emitted_stream]

    dash_ok = max_dashes <= max_allowed_dash_run
    lines_ok = len(missing_lines) == 0
    passed = (len(unauthorized) == 0) and (len(forbidden) == 0) and dash_ok and lines_ok

    if passed:
        msg = (
            f"PASS: {matched}/{total} emitted lyric chars (100.0% purity, "
            f"{len(official_lines)}/{len(official_lines)} official lines intact, "
            f"max_dash_run={max_dashes})."
        )
    else:
        uniq_bad = "".join(dict.fromkeys(unauthorized))
        msg = (
            f"FAIL: unauthorized={len(unauthorized)} ('{uniq_bad}'), "
            f"forbidden={forbidden[:6]}, missing_lines={len(missing_lines)} ({missing_lines[:5]}), "
            f"max_dash_run={max_dashes} (limit {max_allowed_dash_run})."
        )

    report = LyricsVerificationReport(
        passed=passed,
        total_emitted_chars=total,
        official_matched_chars=matched,
        match_ratio=ratio,
        max_consecutive_dashes=max_dashes,
        official_char_coverage=coverage,
        missing_lines=missing_lines,
        unauthorized_chars=unauthorized,
        forbidden_tokens=forbidden,
        message=msg,
    )

    if strict and not passed:
        raise LyricsVerificationError(msg)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify that a .jly file's H: lyrics strictly use the user-provided official lyrics."
    )
    parser.add_argument("--jly", type=Path, required=True, help="Path to generated .jly file")
    parser.add_argument(
        "--official-lyrics",
        type=Path,
        required=True,
        help="Path to official lyrics (.txt or .pdf)",
    )
    args = parser.parse_args()

    jly_text = args.jly.read_text(encoding="utf-8")
    official_text = read_official_lyrics_raw(args.official_lyrics)
    report = verify_jly_lyrics_against_official(jly_text, official_text, strict=False)
    print(report.message)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
