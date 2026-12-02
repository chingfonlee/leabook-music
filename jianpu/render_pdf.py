"""Compile a jianpu-ly (.jly) file into a LilyPond (.ly) file and PDF/PNG.

Usage:
    python jianpu/render_pdf.py examples/sample_tw.jly --output-dir outputs/sample_tw --png
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def find_lilypond() -> str:
    """Locate the lilypond executable on PATH or common Windows install locations."""
    found = shutil.which("lilypond")
    if found:
        return found

    candidates: list[str] = []
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        patterns = [
            os.path.join(local_app_data, "Microsoft", "WinGet", "Packages", "LilyPond*", "**", "lilypond.exe"),
            os.path.join(local_app_data, "Microsoft", "WinGet", "Links", "lilypond.exe"),
        ]
        for pat in patterns:
            candidates.extend(glob.glob(pat, recursive=True))

    for root in ("C:\\Program Files", "C:\\Program Files (x86)"):
        candidates.extend(glob.glob(os.path.join(root, "LilyPond*", "**", "lilypond.exe"), recursive=True))

    for path in candidates:
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Could not find lilypond.exe. Install it with: winget install --id LilyPond.LilyPond"
    )


def inject_cjk_font_paper_block(ly_text: str, font_name: str = "Microsoft JhengHei") -> str:
    """Ensure LilyPond uses a Traditional Chinese-capable font for sans/serif text."""
    if "make-pango-font-tree" in ly_text:
        return ly_text

    font_block = (
        "\n\\paper {\n"
        "  left-margin = 10\\mm\n"
        "  right-margin = 10\\mm\n"
        "  #(define fonts\n"
        "    (make-pango-font-tree\n"
        f'      "{font_name}"\n'
        f'      "{font_name}"\n'
        '      "Consolas"\n'
        "      (/ staff-height pt 20)))\n"
        "}\n"
    )
    # Insert right after \version "..." if present, otherwise prepend.
    lines = ly_text.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("\\version"):
            lines.insert(idx + 1, font_block)
            return "".join(lines)
    return font_block + ly_text


def inject_bars_per_line(
    ly_text: str,
    bars_per_line: int = 4,
    max_visual_weight_per_line: float = 34.0,
) -> str:
    """Enforce a fixed number of measures per system (default: 4 bars per line) in the visual score.

    To prevent horizontal right-margin overflow on dense 16th-note / rap phrases (where 4 bars can
    hold 45-64 full-width CJK lyrics), any 4-bar group whose estimated visual width exceeds
    `max_visual_weight_per_line` is symmetrically split into 2 + 2 bars so every line stays readable
    and cleanly within A4 margins.
    """
    if not bars_per_line or bars_per_line <= 0:
        return ly_text

    # Only modify the visual layout score (stop before the MIDI score block if present)
    midi_marker = ly_text.find("\\midi")
    if midi_marker != -1:
        # Walk back to the \score that contains \midi
        score_start = ly_text.rfind("\\score", 0, midi_marker)
        head = ly_text[:score_start] if score_start != -1 else ly_text
        tail = ly_text[score_start:] if score_start != -1 else ""
    else:
        head, tail = ly_text, ""

    bar_re = re.compile(r"(%\{\s*bar\s+(\d+):\s*%\})")
    matches = list(bar_re.finditer(head))
    if not matches:
        return ly_text

    # Measure visual weight of each bar (sung notes carry wide CJK lyrics = 1.0; rests = 0.45)
    sung_re = re.compile(r'\\note-mod\s+"[1-7]')
    rest_re = re.compile(r'\\note-mod\s+"0"')

    bar_weights: dict[int, float] = {}
    # Bar 1 spans from the start of Voice="Yb" (or head start) up to the first `%{ bar 2: %}` marker
    voice_start = head.find('Voice="Yb"')
    seg_start = voice_start if voice_start != -1 else 0
    first_bar_num = int(matches[0].group(2))
    if first_bar_num == 2:
        bar1_seg = head[seg_start : matches[0].start()]
        bar_weights[1] = len(sung_re.findall(bar1_seg)) * 1.0 + len(rest_re.findall(bar1_seg)) * 0.45

    for idx, m in enumerate(matches):
        b_num = int(m.group(2))
        next_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(head)
        seg = head[m.end() : next_pos]
        bar_weights[b_num] = len(sung_re.findall(seg)) * 1.0 + len(rest_re.findall(seg)) * 0.45

    # Decide which bar numbers get a `\break` (always at group boundaries; symmetrically split
    # dense 4-bar groups into 2 + 2 bars to guarantee zero right-margin overflow)
    break_bars: set[int] = set()
    max_bar = max(bar_weights.keys(), default=1)
    for group_start in range(1, max_bar + 1, bars_per_line):
        if group_start > 1:
            break_bars.add(group_start)
        if bars_per_line >= 4 and max_visual_weight_per_line > 0:
            group_end = min(max_bar, group_start + bars_per_line - 1)
            group_weight = sum(bar_weights.get(b, 0.0) for b in range(group_start, group_end + 1))
            if group_weight > max_visual_weight_per_line:
                mid_bar = group_start + (bars_per_line // 2)
                if mid_bar <= max_bar:
                    break_bars.add(mid_bar)

    def _repl(match: re.Match[str]) -> str:
        bar_num = int(match.group(2))
        if bar_num <= 1:
            return match.group(1)
        if bar_num in break_bars:
            return f"\\break {match.group(1)}"
        return f"\\noBreak {match.group(1)}"

    return bar_re.sub(_repl, head) + tail


def render_jly(
    jly_path: Path,
    output_dir: Path,
    font_name: str = "Microsoft JhengHei",
    also_png: bool = False,
    png_dpi: int = 180,
    bars_per_line: int = 4,
) -> dict[str, Path]:
    jly_path = jly_path.resolve()
    if not jly_path.is_file():
        raise FileNotFoundError(f"Input .jly file not found: {jly_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = jly_path.stem
    ly_path = output_dir / f"{stem}.ly"
    pdf_path = output_dir / f"{stem}.pdf"

    # Step 1: Run jianpu-ly via current Python interpreter (strip UTF-8 BOM + normalize CRLF -> LF for Windows safety)
    jly_bytes = jly_path.read_bytes().lstrip(b"\xef\xbb\xbf").replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    proc = subprocess.run(
        [sys.executable, "-m", "jianpu_ly"],
        input=jly_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"jianpu-ly failed (exit {proc.returncode}):\n{err}")

    ly_text = proc.stdout.decode("utf-8")
    ly_text = inject_cjk_font_paper_block(ly_text, font_name=font_name)
    ly_text = inject_bars_per_line(ly_text, bars_per_line=bars_per_line)
    ly_path.write_text(ly_text, encoding="utf-8")

    # Step 2: Run LilyPond to produce PDF
    lilypond_exe = find_lilypond()
    out_prefix = str(output_dir / stem)
    lp_cmd = [lilypond_exe, "-dno-point-and-click", "-o", out_prefix, str(ly_path)]
    lp_proc = subprocess.run(lp_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if lp_proc.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(
            f"LilyPond PDF compilation failed (exit {lp_proc.returncode}):\n{lp_proc.stderr}\n{lp_proc.stdout}"
        )

    outputs: dict[str, Path] = {"ly": ly_path, "pdf": pdf_path}

    # Step 3 (optional): Render PNG preview pages for visual inspection
    if also_png:
        png_cmd = [
            lilypond_exe,
            "-dno-point-and-click",
            "--png",
            f"-dresolution={png_dpi}",
            "-o",
            out_prefix,
            str(ly_path),
        ]
        png_proc = subprocess.run(png_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if png_proc.returncode != 0:
            raise RuntimeError(f"LilyPond PNG rendering failed:\n{png_proc.stderr}")
        png_files = sorted(output_dir.glob(f"{stem}*.png"))
        if png_files:
            outputs["png"] = png_files[0]

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile .jly to LilyPond PDF (+ optional PNG).")
    parser.add_argument("jly_file", type=Path, help="Path to input .jly file")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--font", default="Microsoft JhengHei", help="CJK font family for LilyPond")
    parser.add_argument("--bars-per-line", type=int, default=4, help="Fixed measures per line (0 = auto, default: 4)")
    parser.add_argument("--png", action="store_true", help="Also render PNG preview")
    args = parser.parse_args()

    outputs = render_jly(
        jly_path=args.jly_file,
        output_dir=args.output_dir,
        font_name=args.font,
        also_png=args.png,
        bars_per_line=args.bars_per_line,
    )
    for k, v in outputs.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
